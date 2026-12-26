"""Build distributions from variable and estimate lists using the flow maxent sampler.

The sample-native counterpart of ``maxent_smm.distribution_builder``: this module
converts high-level ``Variable`` + ``EstimateUnion`` objects (LLM-elicited
probability / expectation estimates) into the flow sampler's constraint grammar,
fits a :class:`~calibrated_response.maxent_sampler.flow_model.FlowSamplerModel`
by soft-constrained maximum entropy (exact joint entropy, fresh latents every
step), and reads marginal ``HistogramDistribution`` / ``BinaryDistribution``
objects off fresh samples.

Compared to the HMC/SMM builder there is no normaliser, no chain, and no
feature-vector compilation per shape: variables live in their original domains,
each estimate becomes one ``("expect", ...)`` / ``("cond_expect", ...)``
constraint (conditionals condition on the *conjunction* of their condition
events), and every readout is a Monte-Carlo estimate on the actual sampler.

    builder = DistributionBuilder(variables, estimates)
    dist, info = builder.build(target_variable="podium_sweep_occurrence")
    dist.probability                      # P(target = True)
    builder.get_all_marginals()           # {name: Distribution}
    builder.constraint_report()           # per-estimate target vs fitted
"""

from __future__ import annotations

from typing import Optional, Sequence

import jax
import numpy as np

from calibrated_response.models.distribution import (
    BinaryDistribution,
    Distribution,
    HistogramDistribution,
)
from calibrated_response.models.query import (
    EqualityProposition,
    EstimateUnion,
    InequalityProposition,
)
from calibrated_response.models.variable import (
    BinaryVariable,
    ContinuousVariable,
    Variable,
)
from calibrated_response.tn.discretize import ContinuousVar
from calibrated_response.maxent_sampler.equations import compile_expression
from calibrated_response.maxent_sampler.flow_model import FlowSamplerModel
from calibrated_response.maxent_sampler.model import (soft_gt, soft_lt,
                                                      straight_through)
from calibrated_response.maxent_sampler.sample_losses import (
    SAMPLE_LOSSES,
    _hard_event,
)


def evaluate_report_rows(report_rows, x, creds=None):
    """Per-estimate fit check on a sample matrix -- backend-agnostic.

    ``report_rows`` is the builder's ``_report_rows`` (built during constraint
    compilation, independent of how the joint was subsequently fitted), and
    ``x`` is any ``(N, D)`` matrix of draws in ORIGINAL variable units.  The
    flow's :meth:`DistributionBuilder.constraint_report` and the energy
    backend's ``term_solver.constraint_report`` both delegate here, so a
    report means the same thing whichever solver produced the samples.

    ``error`` is the raw signed ``fitted - target``.  ``error_rel`` is the
    span-normalised **violation**: a satisfied one-sided bound reports 0.0, so
    sorting by ``|error_rel|`` surfaces genuine misfits rather than
    large-slack satisfied bounds.
    """
    rows = []
    for eid, desc, target, ev, hard_cond, gate, scale, direction in report_rows:
        fitted = ev(x)
        signed = fitted - target
        if direction == "le":
            violation = max(0.0, signed)
        elif direction == "ge":
            violation = min(0.0, signed)
        else:
            violation = signed
        rows.append({
            "id": eid,
            "estimate": desc,
            "relation": direction,
            "target": target,
            "fitted": fitted,
            "error": signed,
            "error_rel": violation / scale,
            "p_cond": (float(np.mean(hard_cond(x))) if hard_cond is not None else None),
            "credence": (float(creds[gate])
                         if creds is not None and gate is not None else None),
        })
    return rows


class DistributionBuilder:
    """Build probability distributions from variables and estimates using the
    flow-sampler soft-constrained MaxEnt solver.

    The public interface matches ``maxent_smm.DistributionBuilder``:

    * ``build(target_variable)`` → ``(Distribution, info)``
    * ``get_all_marginals()`` → ``dict[str, Distribution]``

    plus sampler-native extras: ``sample`` / ``sample_dict``, exact ``entropy()``,
    and ``constraint_report()`` (per-estimate target vs fitted, with the
    conditioning budget for conditional estimates).

    Parameters
    ----------
    variables : sequence of Variable
        ``ContinuousVariable`` (needs finite ``lower_bound < upper_bound``) and
        ``BinaryVariable`` (embedded as a continuous site on ``[0, 1]``, read
        out as ``P(x > 0.5)``).  Others are recorded in ``self.skipped``.
    estimates : sequence of EstimateUnion
        Probability / expectation / conditional estimates over those variables.
        Estimates referencing unknown variables are recorded in ``self.skipped``.
    prob_sd : float
        Belief width for probability targets in ABSOLUTE probability units
        (only used when ``prob_penalty="abs"``): weight ``1 / (2 prob_sd²)``.
    prob_penalty : str
        ``"nll"`` (default): equality probability targets become binomial
        pseudo-count constraints (``prob_nll`` / ``cond_prob_nll``,
        ``k·KL(t ‖ p̂)``) with the pseudo-count Fisher-matched to
        ``prob_logit_sd``: ``k = 1 / (sd² · t(1-t))``, capped at 1e4 — the
        same multiplicative-odds slack as the logit penalty, but with the
        curvature of a real likelihood (conflicting targets resolve toward
        the max-variance point instead of a silent average) and support for
        likelihood-tempering annealing in :meth:`fit` (the validated defence
        against strong constraints crushing structure at init).  Inequality
        relations and robust (``onoff``) gating fall back to the logit
        machinery.  ``"logit"``: probability residuals penalised in
        log-odds, so belief slack is multiplicative and uniform across the
        scale — an absolute penalty gives tail targets (p=0.02, sd=0.05)
        several-x odds of nearly-free slack that the entropy term spends
        inflating rare events. ``"abs"``: legacy absolute-scale penalty.
    prob_logit_sd : float
        Belief width for probability targets in log-odds units (used by
        ``prob_penalty="nll"`` and ``"logit"``); 0.3 ≈ a x1.35 odds
        tolerance.
    value_penalty : str
        Penalty family for expectation targets. ``"nll"`` (default): each
        equality estimate becomes a synthetic-likelihood constraint
        ``expect_nll(k=1, tau=sd)`` — *one noisy observation of the
        quantity*, ``target ~ N(E[f], Var[f] + sd²)``.  This carries
        variance information the squared penalty cannot: a lone estimate
        leaves the marginal maxent-wide, while n agreeing estimates
        concentrate it to ``~ sd/sqrt(n)`` — repeated elicitations compound
        into precision instead of just re-pinning the mean.  ``"square"``:
        the legacy weighted squared residual (mean-only; marginals stay as
        wide as entropy allows).  Inequalities and robust gates use the
        legacy machinery in both settings.
    value_rel_sd : float
        Belief width for expectation targets, as a *fraction of the variable's
        span* (keeps the squared residuals unit-free across mixed domains).
    corr_sd : float
        Belief width for correlation targets (weight ``1 / (2 corr_sd²)``);
        correlations are scale-free so no span normalisation is needed.
    eqn_rel_sd : float
        Tolerance for a *deterministic* ``EquationEstimate`` (``lhs = rhs``), as a
        fraction of the lhs variable's span: the residual is believed zero to
        within ``eqn_rel_sd·span``, giving weight ``1 / (2 (eqn_rel_sd·span)²)``.
        Smaller = a stiffer identity. Also the default boundary softness of an
        *inequality* (``lhs > rhs`` with no ``~ N(0, σ)`` tail), where the same
        weight hinges the residual instead of squaring it.
    eqn_conf : float
        Strength of a *noisy* ``EquationEstimate`` (``lhs = rhs ~ N(0, σ)``).
        Under ``eqn_penalty="nll"`` it is ``k``, the effective observation
        count behind the belief ("an informant saw the identity hold on k
        points with scatter ≤ σ") — set 1.0 when each equation encodes a
        single measurement.  Under ``"dist"`` it is the legacy confidence
        multiplier on the moment-match terms.
    eqn_penalty : str
        Penalty family for noisy equations.  ``"nll"`` (default): the
        synthetic-likelihood ``eqn_nll`` kind — mean term is the Gaussian
        NLL, variance is one-sided (a residual *tighter* than σ is free —
        no reward for the "inflate everyone's noise" escape), the
        ``v_eff ≥ σ²`` floor bounds curvature, and the kind participates in
        ``fit()``'s β-anneal (emitted with baked β=0, tempered 1→0 by the
        staircase like the prob kinds).  ``"dist"``: the legacy un-annealed
        ``eqn_dist`` moment match.  Deterministic identities and
        inequalities are unaffected.
    sharpness : float, optional
        Soft-indicator sharpness in span-normalised units — the effective
        sigmoid slope at a threshold on variable ``i`` is ``sharpness / span_i``.
        Default: 80 under ``prob_penalty="nll"``/``"logit"`` (log-odds
        precision needs the soft mean to track the hard probability into the
        tails), 20 under ``"abs"``.  With ``st_indicators`` this is the
        *backward* bandwidth only — the measured probability is exact.
    st_indicators : bool
        If True (default), proposition indicators used in the loss are
        straight-through: forward = the exact hard event, backward = the
        sigmoid at ``sharpness``.  Removes the soft-leakage floor that made
        near-impossibility targets (elicited ``P < eps``) prefer vacuous
        joints, at any backward sharpness; conjunctions inherit hard gating.
        Set False to restore pure-soft indicators.
    robust : bool
        If True, every estimate becomes an ``onoff`` constraint: a learnable
        Bernoulli credence can convict a contradicted estimate at a KL price of
        ``-log(p_broken)`` instead of dragging the whole joint.  Read the
        per-estimate credences with ``self.model.credences(self.params)``.
    p_broken : float
        Prior break probability for robust constraints.
    anchor_variable : str, optional
        Name of a variable whose *direct* (unconditional) probability
        estimate is the anchor of the fit.  In robust mode that estimate
        stays ungated — otherwise the solver can discard the anchor at a
        cost of ``-log(p_broken)`` nats and follow an overconfident
        coupling estimate instead.
    domain_prior : str
        Reference measure for the entropy term. ``"uniform"`` (default):
        plain maxent — implicitly KL to Uniform(box), so unpinned variables
        default to uniform over their (now deliberately conservative)
        elicited bounds. ``"gaussian"``: KL to a per-variable
        ``Normal(mid, span / (2 * prior_bound_sds))`` — bounds are read as
        ±k·sd of a default belief, so unpinned mass concentrates mid-range
        instead of flooding the box.  Binary variables keep the uniform
        reference in both modes.
    prior_bound_sds : float
        ``k`` in the bounds contract above (gaussian mode only); 2.0 puts
        the elicited bounds at ±2 sd (~95% central mass).
    n_layers, hidden, s_max :
        Flow architecture (see :class:`FlowSampler`).
    flow_type : str
        ``"affine"`` (default, RealNVP), ``"spline"`` (rational-quadratic
        neural spline — more expressive per parameter, better tails),
        ``"dsf"`` (deep sigmoidal flow, Huang et al. 2018: autoregressive
        conditioners emit per-dimension sigmoidal transformer stacks —
        input-conditioned marginal shape; ``n_sigmoids`` applies), or
        ``"sigmix"`` (cheaper unconditioned hybrid: affine couplings
        interleaved with free-parameter elementwise sigmoidal transforms;
        ``n_sigmoids`` applies).  All keep exact entropy.
    num_bins, tail_bound :
        Spline knobs (``flow_type="spline"``): bins per transformed dim and the
        ``[-B, B]`` interval outside which the spline is the identity.
    n_sigmoids : int
        Dsf/sigmix knob: sigmoid components per dimension in each sigmoidal
        layer.
    n_components : int
        Gaussian-mixture base size (see :class:`FlowSamplerModel`).  K > 1
        is the multimodality mechanism: base components can occupy separate
        posterior basins and reallocate *weight* between them, which a
        K=1 flow can only do by transporting mass through a low-density
        desert (it never does).  Use for problems with competing discrete
        hypotheses — e.g. "reviewer is reliable" vs "reviewer inverts".
    n_dummy : int
        Extra flow dimensions carrying no variable (see
        :class:`FlowSamplerModel`): a pure expressiveness knob — no
        constraint or reference touches them, and in expectation they leave
        the entropy regularization unchanged.  Readouts (``sample``,
        marginals, reports) are unaffected; ``info["entropy"]`` becomes the
        extended-joint entropy including dummies.
    n_bins : int
        Bin count for histogram marginal readouts (fitting itself is bin-free).
    """

    def __init__(
        self,
        variables: Sequence[Variable],
        estimates: Sequence[EstimateUnion],
        prob_sd: float = 0.05,
        prob_penalty: str = "nll",
        prob_logit_sd: float = 0.3,
        value_penalty: str = "nll",
        value_rel_sd: float = 0.05,
        corr_sd: float = 0.15,
        eqn_rel_sd: float = 0.03,
        eqn_conf: float = 10.0,
        eqn_penalty: str = "nll",
        sharpness: Optional[float] = None,
        st_indicators: bool = True,
        robust: bool = False,
        p_broken: float = 0.05,
        anchor_variable: Optional[str] = None,
        domain_prior: str = "uniform",
        prior_bound_sds: float = 2.0,
        n_layers: int = 8,
        hidden: int = 64,
        s_max: float = 3.0,
        n_components: int = 1,
        n_dummy: int = 0,
        flow_type: str = "affine",
        num_bins: int = 8,
        tail_bound: float = 4.0,
        n_sigmoids: int = 8,
        n_bins: int = 32,
    ):
        self.variables = list(variables)
        self.estimates = list(estimates)
        if prob_penalty not in ("nll", "logit", "abs"):
            raise ValueError(f"prob_penalty must be 'nll', 'logit' or 'abs', "
                             f"got {prob_penalty!r}")
        self.prob_sd = float(prob_sd)
        self.prob_penalty = prob_penalty
        self.prob_logit_sd = float(prob_logit_sd)
        if value_penalty not in ("nll", "square"):
            raise ValueError(f"value_penalty must be 'nll' or 'square', "
                             f"got {value_penalty!r}")
        self.value_penalty = value_penalty
        self.value_rel_sd = float(value_rel_sd)
        self.corr_sd = float(corr_sd)
        self.eqn_rel_sd = float(eqn_rel_sd)
        self.eqn_conf = float(eqn_conf)
        if eqn_penalty not in ("nll", "dist"):
            raise ValueError(f"eqn_penalty must be 'nll' or 'dist', "
                             f"got {eqn_penalty!r}")
        self.eqn_penalty = eqn_penalty
        # log-odds penalties need soft indicators that track the hard event
        # to tail precision: at sharpness 20 the soft mean picks up ~0.02 of
        # sub-threshold leakage — invisible to an absolute penalty, a ~10x
        # odds error to a logit one (validated: 80 lands p=0.02 within 10%
        # in odds; 20 lands at 0.002)
        if sharpness is None:
            sharpness = 20.0 if prob_penalty == "abs" else 80.0
        self.sharpness = float(sharpness)
        self.st_indicators = bool(st_indicators)
        self.robust = bool(robust)
        self.p_broken = float(p_broken)
        self.anchor_variable = anchor_variable
        if domain_prior not in ("uniform", "gaussian"):
            raise ValueError(f"domain_prior must be 'uniform' or 'gaussian', "
                             f"got {domain_prior!r}")
        self.domain_prior = domain_prior
        self.prior_bound_sds = float(prior_bound_sds)
        self.n_bins = int(n_bins)

        self.skipped: list[str] = []
        self.warnings: list[str] = []

        # ---- variables → ContinuousVar sites --------------------------------
        self.cvars: list[ContinuousVar] = []
        self.is_binary: list[bool] = []
        self.var_name_to_idx: dict[str, int] = {}
        for var in self.variables:
            if isinstance(var, BinaryVariable):
                cv = ContinuousVar(var.name, 0.0, 1.0, 2)
                binary = True
            elif isinstance(var, ContinuousVariable):
                lo, hi = float(var.lower_bound), float(var.upper_bound)
                if not (np.isfinite(lo) and np.isfinite(hi) and hi > lo):
                    self.skipped.append(f"{var.name}: invalid domain [{lo}, {hi}]")
                    continue
                cv = ContinuousVar(var.name, lo, hi, self.n_bins)
                binary = False
            else:
                self.skipped.append(
                    f"{getattr(var, 'name', '?')}: unsupported variable type")
                continue
            self.var_name_to_idx[var.name] = len(self.cvars)
            self.cvars.append(cv)
            self.is_binary.append(binary)
        if not self.cvars:
            raise ValueError("no usable variables")

        self.model = FlowSamplerModel(self.cvars, n_layers=n_layers,
                                      hidden=hidden, s_max=s_max,
                                      n_dummy=n_dummy, flow_type=flow_type,
                                      num_bins=num_bins, tail_bound=tail_bound,
                                      n_sigmoids=n_sigmoids,
                                      n_components=n_components)

        # ---- estimates → constraints + evaluation rows -----------------------
        self.constraints: list = []
        # report rows: (est_id, description, target, eval_fn,
        #               hard_cond_or_None, gate_idx_or_None)
        self._report_rows: list = []
        self._n_gates = 0            # onoff gates appended so far (robust mode)
        self._build_constraints()

        self.params = None
        self.history: list[float] = []

    # ======================================================================
    # estimate → constraint conversion
    # ======================================================================
    def _span(self, idx: int) -> float:
        cv = self.cvars[idx]
        return float(cv.upper - cv.lower)

    def _proposition_events(self, prop):
        """One proposition → (soft indicator for the loss, hard for readouts).

        Raises ``ValueError`` with a reason when the proposition is unusable —
        the caller skips the whole estimate.
        """
        name = prop.variable
        if name not in self.var_name_to_idx:
            # expression fallback: an inequality whose subject is any
            # grammar expression over the variables — P(x * y > 0),
            # P(x - y > 1), ...  compile_expression raises (-> skipped)
            # on genuinely unknown names / bad syntax.
            if not isinstance(prop, InequalityProposition):
                raise ValueError(f"unknown variable {name!r}")
            soft_e, hard_e, scale = self._expr_quantity(name)
            thr, sign = float(prop.threshold), \
                (1.0 if prop.is_lower_bound else -1.0)
            k = self.sharpness / scale

            def soft(x, f=soft_e, k=k, s=sign, t=thr):
                return jax.nn.sigmoid(k * s * (f(x) - t))

            # exact step written with operators only, so it is safe both on
            # numpy batches (readout) and inside a jax trace (ST forward)
            def hard(x, f=hard_e, s=sign, t=thr):
                return (s * (f(x) - t) > 0.0).astype(np.float32)

            def hard_soft(x, f=soft_e, s=sign, t=thr):
                return (s * (f(x) - t) > 0.0).astype(np.float32)

            if self.st_indicators:
                return straight_through(soft, hard_soft), hard
            return soft, hard
        idx = self.var_name_to_idx[name]

        if isinstance(prop, InequalityProposition):
            thr, greater = float(prop.threshold), bool(prop.is_lower_bound)
        elif isinstance(prop, EqualityProposition):
            if not isinstance(prop.value, bool):
                raise ValueError("non-boolean equality proposition")
            if not self.is_binary[idx]:
                raise ValueError(f"boolean equality on non-binary variable {name!r}")
            thr, greater = 0.5, bool(prop.value)
        else:
            raise ValueError(f"unsupported proposition type {type(prop).__name__}")

        k = self.sharpness / self._span(idx)
        soft = soft_gt(idx, thr, k) if greater else soft_lt(idx, thr, k)
        hard = _hard_event(idx, thr, greater)
        if self.st_indicators:
            return straight_through(soft, hard), hard
        return soft, hard

    def _moment_events(self, var_name: str):
        """Variable name → (value feature, its site index)."""
        if var_name not in self.var_name_to_idx:
            raise ValueError(f"unknown variable {var_name!r}")
        idx = self.var_name_to_idx[var_name]
        return (lambda x: x[:, idx]), idx

    def _expr_quantity(self, expr: str):
        """Grammar expression → ``(soft_f, hard_f, scale)``.

        ``scale`` is the expression's range over a fixed uniform sweep of the
        variable box — the substitute for a declared span, used for the
        default-sd fallback, report normalisation, and indicator sharpness.
        Raises ``ValueError`` (→ skipped) on unknown names / bad syntax."""
        span = {n: self._span(i) for n, i in self.var_name_to_idx.items()}
        soft, hard = compile_expression(expr, self.var_name_to_idx, span,
                                        self.sharpness)
        rng = np.random.default_rng(0)
        u = np.stack([rng.uniform(cv.lower, cv.upper, 512)
                      for cv in self.cvars], axis=1).astype(np.float32)
        z = np.asarray(hard(u), dtype=np.float64)
        if not np.all(np.isfinite(z)):
            raise ValueError(f"expression {expr!r} not finite on the domain")
        scale = float(max(z.max() - z.min(), 1e-9))
        return soft, hard, scale

    def _moment_quantity(self, quantity: str):
        """Expectation subject → ``(soft_f, hard_f, idx_or_None, scale)``.

        A bare variable name keeps its site index (target clipping and span
        semantics unchanged); anything else compiles as a grammar expression
        over the variables (``x * y``, ``x ** 2``, ...) — the front door to
        ``expect_nll``'s arbitrary-callable support.  Expressions have no
        declared domain, so ``idx`` is None (no target clipping)."""
        if quantity in self.var_name_to_idx:
            idx = self.var_name_to_idx[quantity]
            f = lambda x: x[:, idx]                        # noqa: E731
            return f, f, idx, self._span(idx)
        soft, hard, scale = self._expr_quantity(quantity)
        return soft, hard, None, scale

    def _clip_target(self, est_id: str, idx: int, value: float) -> float:
        cv = self.cvars[idx]
        clipped = float(np.clip(value, cv.lower, cv.upper))
        if clipped != value:
            self.warnings.append(
                f"{est_id}: target {value} outside domain "
                f"[{cv.lower}, {cv.upper}] of {cv.name!r}; clipped to {clipped}")
        return clipped

    def _clip_prob_target(self, est_id: str, p: float) -> float:
        """Soften certainty claims for the logit penalty.

        ``_logit`` clips at 1e-4, so an elicited p = 1.0 becomes a target of
        ~+9.2 log-odds — a near-infinite pull that lets one overconfident
        estimate outvote every other constraint (and, in robust mode, makes
        gating off the *anchor* cheaper than gating off the bad estimate).
        Elicited certainty means "very likely", not literal odds of 10^4:1.
        """
        if self.prob_penalty != "logit":
            return p
        clipped = float(np.clip(p, 0.01, 0.99))
        if clipped != p:
            self.warnings.append(
                f"{est_id}: probability {p} softened to {clipped} for the "
                f"logit penalty")
        return clipped

    def _add(self, f, cond, target, sd, est_id, desc, eval_fn, hard_cond,
             scale: float = 1.0, space: str = "abs", gated: bool = True,
             direction: str = "eq", n=None, sd_is_default: bool = False):
        """Append one constraint (plain or robust) plus its report row.

        ``scale`` is the natural unit of the residual (the variable span for
        expectation targets, 1 for probabilities/correlations) so report
        errors are comparable across mixed-unit constraints. ``space="logit"``
        penalises the residual in log-odds (``sd`` is then a log-odds width) —
        used for probability targets so tail beliefs keep multiplicative,
        not absolute, slack. ``gated=False`` keeps the constraint hard even
        in robust mode (used for the anchor estimate).

        ``direction`` (``"eq"`` default, else ``"le"``/``"ge"``) turns the
        two-sided squared residual into a one-sided hinge — a soft ceiling
        (``le``) or floor (``ge``) on the fitted quantity — routing to the
        ``*_ineq`` constraint kinds (or a directional ``onoff`` gate).

        ``space="nll"`` (equality, non-gated only) emits the binomial
        pseudo-count kinds instead: ``k`` is Fisher-matched to the log-odds
        belief width (``var[logit p̂] ≈ 1/(k·t(1-t))`` ⇒
        ``k = 1/(sd²·t(1-t))``, capped at 1e4 so a 1e-4-tail target cannot
        demand a million pseudo-counts).  Robust gates fall back to the
        logit machinery — same belief width, one-sided/gated semantics
        preserved.  Inequalities do too, UNLESS a pseudo-count was stated
        explicitly (`@ n` in the DSL): those route to the censored-
        likelihood hinge kinds (``*_ineq_nll`` — softplus tails with
        bounded pull, kink smoothed at the statistic's noise scale)
        instead of the quadratic hinge.  Never the default: no ``@ n``,
        no nll hinge.

        ``space="value"`` (expectation targets) routes by ``value_penalty``:
        ``"nll"`` (default; equality, non-gated only) emits the synthetic-
        likelihood kinds with ``k=1, tau=sd, beta=0`` — the estimate is *one
        noisy observation of the quantity*, ``target ~ N(E[f], Var[f]+sd²)``.
        Unlike the squared penalty this carries variance information: a
        single estimate leaves the marginal maxent-wide (the ½log(Var+sd²)
        Occam term saturates and entropy wins), while n agreeing estimates
        concentrate it to ``Var ≈ sd²/(n-1)`` — repeated measurements
        compound into precision, which no number of moment pins can express.
        ``tau=sd`` floors the implied noise, so there is no variance death
        spiral and no β-tempering is needed (beta=0 = full strength; the
        mean-gradient curvature is bounded by 1/sd²).  ``"square"`` (or an
        inequality / a robust gate) falls through to the legacy machinery."""
        gate = None
        if space == "value":
            if self.value_penalty == "nll" and direction == "eq" \
                    and not (self.robust and gated):
                # n = effective sample size behind the estimate (the k
                # pseudo-count), orthogonal to sd (noise per observation).
                # n WITHOUT an explicit sd means "the mean of n clean
                # samples": tau=0, and the kind-default beta=0.5 tempers
                # the now-unfloored 1/var mean gradient (with tau=sd>0 the
                # curvature is bounded and beta=0 full strength is safe).
                k = float(n) if n else 1.0
                tau = 0.0 if (n and sd_is_default) else sd
                beta = 0.5 if tau == 0.0 else 0.0
                if cond is None:
                    self.constraints.append(
                        ("expect_nll", f, target, k, tau, beta))
                else:
                    self.constraints.append(
                        ("cond_expect_nll", f, cond, target, k, tau, beta))
                self._report_rows.append(
                    (est_id, desc, target, eval_fn, hard_cond, gate, scale,
                     direction))
                return
            if self.value_penalty == "nll" and direction != "eq" and n \
                    and not (self.robust and gated):
                # Censored-likelihood hinge — opt-in via a stated `@ n`
                # only: the bound is one censored observation of the
                # n-draw mean ("the mean of n draws came in <= target"),
                # softplus tail with pull bounded at 1/s.  Without `@ n`
                # the quadratic hinge below stays the default.
                k = float(n)
                tau = 0.0 if sd_is_default else sd
                if cond is None:
                    self.constraints.append(
                        ("expect_ineq_nll", f, target, k, tau, direction))
                else:
                    self.constraints.append(
                        ("cond_expect_ineq_nll", f, cond, target, k, tau,
                         direction))
                self._report_rows.append(
                    (est_id, desc, target, eval_fn, hard_cond, gate, scale,
                     direction))
                return
            space = "abs"                  # legacy: squared residual / hinge
        if space == "nll":
            ineq = direction != "eq"
            if ineq and n and not (self.robust and gated):
                # Censored binomial hinge — opt-in via a stated `@ n` only
                # ("the n-draw rate came in <= target"); the Fisher-matched
                # sd fallback stays with the quadratic logit hinge below.
                k = float(n)
                if cond is None:
                    self.constraints.append(
                        ("prob_ineq_nll", f, target, k, direction))
                else:
                    self.constraints.append(
                        ("cond_prob_ineq_nll", f, cond, target, k,
                         direction))
                self._report_rows.append(
                    (est_id, desc, target, eval_fn, hard_cond, gate, scale,
                     direction))
                return
            if not (ineq or (self.robust and gated)):
                tc = float(np.clip(target, 1e-4, 1.0 - 1e-4))
                # a stated sample size IS the binomial pseudo-count; it
                # takes precedence over the sd-derived Fisher match
                k = (float(n) if n
                     else min(1e4, 1.0 / (sd * sd * tc * (1.0 - tc))))
                if cond is None:
                    self.constraints.append(("prob_nll", f, target, k))
                else:
                    self.constraints.append(
                        ("cond_prob_nll", f, cond, target, k))
                self._report_rows.append(
                    (est_id, desc, target, eval_fn, hard_cond, gate, scale,
                     direction))
                return
            space = "logit"                # fallback: same sd, logit units
        w = 1.0 / (2.0 * sd * sd)
        ineq = direction != "eq"
        if self.robust and gated:
            self.constraints.append(
                ("onoff", f, cond, target, sd, self.p_broken, space, direction))
            gate = self._n_gates
            self._n_gates += 1
        elif cond is None:
            kind = "logit_expect" if space == "logit" else "expect"
            if ineq:
                self.constraints.append((kind + "_ineq", f, target, w, direction))
            else:
                self.constraints.append((kind, f, target, w))
        else:
            kind = "logit_cond_expect" if space == "logit" else "cond_expect"
            if ineq:
                self.constraints.append(
                    (kind + "_ineq", f, cond, target, w, direction))
            else:
                self.constraints.append((kind, f, cond, target, w))
        self._report_rows.append(
            (est_id, desc, target, eval_fn, hard_cond, gate, scale,
             direction))

    def _prob_belief(self) -> tuple[float, str]:
        """(sd, space) for probability targets under the configured penalty."""
        if self.prob_penalty == "nll":
            return self.prob_logit_sd, "nll"
        if self.prob_penalty == "logit":
            return self.prob_logit_sd, "logit"
        return self.prob_sd, "abs"

    def _prob_sd(self, est, default_sd: float) -> float:
        """Per-estimate probability belief width, else the global default.

        ``est.sd`` is honoured under the logit and nll penalties (both
        consume a log-odds width — the space ``collapse_repeats`` measures
        spread in; nll Fisher-matches its pseudo-count k from it); under the
        legacy abs penalty its units would be wrong, so fall back."""
        sd = getattr(est, "sd", None)
        if sd is not None and self.prob_penalty in ("logit", "nll"):
            return float(sd)
        return default_sd

    def _value_sd(self, est, scale: float) -> float:
        """Per-estimate expectation belief width (value units), else the
        scale-relative global default (``scale`` = the variable span, or an
        expression's range over the domain box)."""
        sd = getattr(est, "sd", None)
        if sd is not None:
            return float(sd)
        return self.value_rel_sd * scale

    def _build_constraints(self) -> None:
        """Dispatch each estimate to its :data:`SAMPLE_LOSSES` builder.

        The per-type conversion lives in
        :mod:`calibrated_response.maxent_sampler.sample_losses`; here we only
        route (first ``isinstance`` match wins, as the old ``if/elif`` chain did)
        and funnel unusable estimates into ``self.skipped``.
        """
        for est in self.estimates:
            try:
                loss = next(
                    (sl for sl in SAMPLE_LOSSES
                     if isinstance(est, sl.estimate_type)), None)
                if loss is None:
                    self.skipped.append(
                        f"{getattr(est, 'id', '?')}: unsupported estimate type")
                    continue
                loss.build(self, est)
            except Exception as exc:   # noqa: BLE001
                self.skipped.append(f"{getattr(est, 'id', '?')}: {exc}")

    # ======================================================================
    # fit
    # ======================================================================
    def fit(self, steps: int = 3000, lr: float = 1e-3, n_samples: int = 2048,
            entropy_reg: float = 1.0, seed: int = 0, anneal_phases: int = 8, verbose=False, 
            **kw):
        """Fit the flow by soft-constrained maxent (Adam, fresh latents per step).

        ``anneal_phases > 0`` (default 8) staircases the likelihood-tempering
        exponent of the ``prob_nll``-family and ``eqn_nll`` constraints
        from 1 down to 0
        across equal step blocks (β holds constant within a block; the last
        block runs the true untempered objective).  This is the validated
        defence against the init-slam attractor: a strong constraint whose
        init loss mass dwarfs the entropy term (e.g. an elicited
        near-impossibility at high pseudo-count) otherwise crushes structure
        in the first ~100 steps that later gradients cannot rebuild, and
        each constraint's ramp automatically scales with its own stiffness —
        no per-constraint schedule.  Within-block holds matter (a per-step
        ramp underperformed at high stiffness); unlike the benchmark's
        multi-phase refits this is ONE optimizer run — no Adam-moment resets,
        one jit compile.  No-op for constraint kinds without tempering
        support and under ``robust=True`` (gates use the logit machinery),
        so it is safe to leave on.  Set 0 to disable.

        ``**kw`` reaches the optimiser
        (:func:`~calibrated_response.maxent_sampler.fit.fit_adam_stochastic`)
        untouched: ``grad_clip``, ``log_every``, the Adam hyper-parameters
        ``b1``/``b2``/``eps``/``eps_root``/``weight_decay``, or a prebuilt
        ``optimizer=``.  ``lr`` may also be an optax schedule rather than a
        float.
        """
        beta_schedule = None
        if int(anneal_phases) >= 2 and any(
                getattr(c, "__len__", None) and c[0] in
                ("prob_nll", "cond_prob_nll", "eqn_nll")
                for c in self.constraints):
            import jax.numpy as jnp
            n = int(anneal_phases)
            per = max(1.0, steps / n)
            beta_schedule = (lambda step, n=n, per=per: jnp.maximum(
                0.0, 1.0 - jnp.floor(step / per) / (n - 1)))
        loss = self.model.constraint_loss(
            self.constraints, entropy_reg=entropy_reg, n_samples=n_samples,
            domain_prior=self.domain_prior,
            prior_bound_sds=self.prior_bound_sds,
            # binary sites keep their Uniform(0,1) reference in gaussian mode
            ref_mask=[0.0 if b else 1.0 for b in self.is_binary],
            beta_schedule=beta_schedule)
        self.params, self.history = self.model.optimize(
            loss, steps=steps, lr=lr, seed=seed, verbose=verbose, **kw)
        return self.params, self.history

    def _require_fit(self):
        if self.params is None:
            raise RuntimeError("call fit() (or build()) first")

    # ======================================================================
    # readouts
    # ======================================================================
    def sample(self, n_samples: int = 20000, seed: int = 0) -> np.ndarray:
        """``(n_samples, n_vars)`` samples in original units; binary sites in [0,1]."""
        self._require_fit()
        return self.model.sample(self.params, n_samples, seed=seed)

    def sample_dict(self, n_samples: int = 20000, seed: int = 0) -> dict[str, np.ndarray]:
        """Samples as ``{variable_name: column}``; binary variables thresholded to {0,1}."""
        x = self.sample(n_samples, seed=seed)
        out = {}
        for name, i in self.var_name_to_idx.items():
            col = x[:, i]
            out[name] = (col > 0.5).astype(float) if self.is_binary[i] else col
        return out

    def marginal(self, var_name: str, n_samples: int = 20000,
                 seed: int = 0) -> Distribution:
        """Marginal of one variable: ``BinaryDistribution`` for binary variables,
        ``HistogramDistribution`` (over the variable's domain) otherwise."""
        self._require_fit()
        if var_name not in self.var_name_to_idx:
            raise KeyError(f"unknown variable {var_name!r}")
        i = self.var_name_to_idx[var_name]
        x = self.sample(n_samples, seed=seed)
        if self.is_binary[i]:
            return BinaryDistribution(probability=float(np.mean(x[:, i] > 0.5)))
        cv = self.cvars[i]
        edges = np.linspace(cv.lower, cv.upper, self.n_bins + 1)
        counts, _ = np.histogram(x[:, i], bins=edges)
        probs = counts / max(counts.sum(), 1)
        return HistogramDistribution(bin_edges=edges.tolist(),
                                     bin_probabilities=probs.tolist())

    def get_all_marginals(self, n_samples: int = 20000,
                          seed: int = 0) -> dict[str, Distribution]:
        return {name: self.marginal(name, n_samples, seed)
                for name in self.var_name_to_idx}

    def entropy(self, n_samples: int = 20000, seed: int = 0) -> float:
        """Exact joint differential entropy of the fitted flow (nats)."""
        self._require_fit()
        return self.model.entropy(self.params, n_samples=n_samples, seed=seed)

    def kl_to_ref(self, n_samples: int = 20000, seed: int = 0) -> Optional[float]:
        """``KL(p ‖ q0)`` of the fit against the gaussian domain reference
        (nats, MC); ``None`` under the uniform prior (constant-shifted -H,
        not comparable)."""
        self._require_fit()
        if self.domain_prior != "gaussian":
            return None
        x = self.sample(n_samples, seed=seed)
        # real sites only: samples exclude dummies, whose reference is
        # uniform (log q0 = 0) so they drop out of the sum anyway
        lower = np.asarray(self.model.lower)[: self.model.n]
        span = np.asarray(self.model.span)[: self.model.n]
        mu = lower + 0.5 * span
        sd = span / (2.0 * self.prior_bound_sds)
        mask = np.array([0.0 if b else 1.0 for b in self.is_binary])
        logq0 = float(np.mean(np.sum(mask * (
            -0.5 * np.log(2.0 * np.pi * sd ** 2)
            - (x - mu) ** 2 / (2.0 * sd ** 2)), axis=1)))
        return -self.entropy(n_samples, seed) - logq0

    def constraint_report(self, n_samples: int = 50000, seed: int = 0):
        """Per-estimate fit check on fresh samples with **hard** indicators.

        Returns rows ``{id, estimate, relation, target, fitted, error,
        error_rel, p_cond, credence}`` — ``p_cond`` is the conditioning-event
        probability (the Monte-Carlo budget behind conditional estimates;
        treat fitted values with tiny ``p_cond`` as noisy), ``credence`` the
        robust gate's posterior ``P(active)`` when ``robust=True``.

        ``error`` is always the raw signed ``fitted - target``. ``error_rel``
        is the span-normalised **violation**: for one-sided constraints
        (``relation`` 'le'/'ge') a satisfied hinge reports 0.0 — only
        same-side deviations count — so sorting by ``|error_rel|`` surfaces
        genuine misfits instead of large-slack satisfied bounds. (Before
        this, a satisfied ``E[x] > 100`` with fitted 5000 topped every
        "worst constraints" list.)
        """
        self._require_fit()
        x = self.sample(n_samples, seed=seed)
        creds = self.model.credences(self.params) if self.robust else None
        return evaluate_report_rows(self._report_rows, x, creds)

    # ======================================================================
    # one-call interface (parity with maxent_smm.DistributionBuilder)
    # ======================================================================
    def build(self, target_variable: Optional[str] = None, **fit_kw):
        """Fit and return ``(target marginal or None, info)``.

        ``fit_kw`` is forwarded to :meth:`fit` (``steps``, ``lr``, ``n_samples``,
        ``entropy_reg``, ``seed``, ``log_every``, ``grad_clip``, the Adam
        hyper-parameters ``b1``/``b2``/``eps``/``eps_root``/``weight_decay``,
        or a prebuilt ``optimizer=``).
        """
        self.fit(**fit_kw)
        info = {
            "n_variables": len(self.cvars),
            "n_estimates": len(self.estimates),
            "n_constraints": len(self.constraints),
            "skipped_constraints": self.skipped,
            "warnings": self.warnings,
            "history": self.history,
            "entropy": self.entropy(),
            "kl_to_ref": self.kl_to_ref(),
            "report": self.constraint_report(),
            "params": self.params,
            "model": self.model,
        }
        dist = self.marginal(target_variable) if target_variable else None
        return dist, info
