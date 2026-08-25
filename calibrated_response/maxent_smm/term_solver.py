"""Fit an energy model against the flow sampler's constraint grammar.

``maxent_smm.DistributionBuilder`` compiles estimates into its own
``FeatureSpec`` list and fits them by plain moment matching. That surface is
much narrower than the flow's: no one-sided relations, no synthetic-likelihood
penalties, no per-estimate ``sd``/``n``, no correlations or equations, and
multi-condition conjunctions are silently decomposed.

This module routes the *flow builder's* output into an energy fit instead, so
the elicitation DSL, ``sample_losses.py``'s per-estimate dispatch, and
``_add``'s belief calibration (Fisher-matched pseudo-counts, log-odds slack,
one-sided hinges) all apply unchanged. The two pieces that make that possible:

**Units.** The flow's constraint closures read ``x`` in ORIGINAL variable
units; HMC chains live in normalised ``[0, 1]^D``. ``rescale_terms`` composes
the affine denormalisation into each term's ``h``, so everything downstream --
energy, gradient, moments, penalty -- speaks one coordinate system.

**The energy family.** ``E(theta, x) = theta . H(x)``, where ``H`` is the
stacked per-sample statistics of the constraint terms themselves. This is the
exponential family whose sufficient statistics are exactly the moments the
penalties depend on, which has two consequences worth stating:

* it is maxent subject to those moments *by construction* -- no entropy term
  exists or is needed, unlike the flow;
* every coordinate of ``dphi/dm`` has a matching ``theta`` coordinate to act
  on. The nll kinds request ``(v, v**2)``, so the second moment enters the
  family automatically -- the requirement that would otherwise have to be
  remembered separately for every nll constraint.

**The entropy term is not optional in general.** An energy that is linear in
``theta`` over fixed features is a minimal exponential family: exactly one
``theta`` realises a given moment vector, so equality constraints pin the fit
and it is maxent for free. Neither half of that is general.

* A **one-sided** constraint is identically flat inside its satisfied region --
  ``phi`` and ``dphi/dm`` are both zero -- so every ``theta`` there optimises
  ``phi`` and the fit stops wherever its trajectory lands.
* A **neural** energy (which ``MaxEntSolver.build`` accepts, and which is the
  point of a general EBM) has many parameter settings per moment vector, so
  even equality constraints leave the answer undetermined.

Both are the same failure: the objective stops selecting a distribution. The
fix is the one the flow already uses -- an explicit ``-entropy_reg * H`` -- and
it is available here despite ``log Z`` being intractable, because the entropy
*gradient* is a covariance:

    grad_theta H  =  -Cov( E_theta(x), grad_theta E_theta(x) )

See :func:`~calibrated_response.maxent_smm.term_gradient.build_entropy_grad`.
``entropy_reg=1.0`` (the default, matching the flow) is the true
soft-constrained maxent objective. Measured on ``E[a] <= 0.3`` over [0,1]:
0.2226 at ``entropy_reg=0`` versus 0.3047 at 1.0, against a maxent answer of
exactly 0.3; equality and slack constraints are unaffected, as expected.

The entropy VALUE remains unavailable (that really does need ``log Z``), so an
``entropy()`` readout still wants AIS or thermodynamic integration.

Sharp edge: the energy features must be differentiable in ``x`` for HMC, so
this path forces ``st_indicators=False``. The flow's straight-through
indicator has a hard step in its forward pass, which would make the
Hamiltonian discontinuous and wreck acceptance. Hard indicators remain usable
for the constrained *statistics* (the score-function estimator never
differentiates them w.r.t. ``x``), but that requires splitting the energy
features from the statistics -- not done here.
"""

from __future__ import annotations

import dataclasses
import time
from typing import Callable, Optional, Sequence

import jax
import jax.numpy as jnp
import numpy as np
import optax

from calibrated_response.maxent_sampler.constraint_terms import build_term
from calibrated_response.maxent_smm.mcmc import (
    HMCConfig, PersistentBuffer, advance_buffer, build_hmc_step_fn,
)
from calibrated_response.maxent_smm.term_gradient import (
    build_entropy_grad, build_term_grad, stack_terms,
)

# Kinds the flow can fit but an energy backend cannot; see constraint_terms.
_UNSUPPORTED = {"mmd", "onoff"}


# ---------------------------------------------------------------------------
def compile_estimates(variables, estimates, **builder_kw):
    """(variables, estimates) -> (flow builder, terms, skipped).

    Reuses ``maxent_sampler.DistributionBuilder`` purely as a *compiler*: it
    runs the estimate dispatch and belief calibration, and we take its
    ``constraints`` list without ever fitting the flow.

    ``**builder_kw`` are the flow builder's options (``prob_penalty``,
    ``value_penalty``, ``value_rel_sd``, ``corr_sd``, ``eqn_penalty``, ...)
    and mean exactly what they mean there.
    """
    from calibrated_response.maxent_sampler.distribution_builder import (
        DistributionBuilder as FlowBuilder,
    )
    builder_kw.setdefault("st_indicators", False)   # HMC needs smooth features
    if builder_kw.get("robust"):
        raise ValueError(
            "robust=True emits 'onoff' gate constraints, whose learnable "
            "credence lives outside the expectation and needs a hybrid "
            "(pathwise in the gate, score-function in theta) estimator that "
            "this driver does not implement")
    b = FlowBuilder(variables, estimates, **builder_kw)

    terms, skipped = [], list(b.skipped)
    for c in b.constraints:
        if c[0] in _UNSUPPORTED:
            skipped.append(f"{c[0]}: not expressible for an energy backend")
            continue
        terms.append(build_term(c))
    return b, terms, skipped


def rescale_terms(terms: Sequence, lower, span) -> list:
    """Compose normalised -> original denormalisation into each term's ``h``.

    After this, ``h`` accepts ``(N, D)`` states in ``[0, 1]^D``; ``phi`` is
    untouched (it scores moments, which are already in the target's units).
    """
    lower = jnp.asarray(lower, jnp.float32)
    span = jnp.asarray(span, jnp.float32)
    return [dataclasses.replace(t, h=(lambda u, _h=t.h: _h(lower + span * u)))
            for t in terms]


def feature_scales(terms: Sequence, n_vars: int, *, n: int = 4096,
                   seed: int = 0) -> jnp.ndarray:
    """Per-statistic scale under the uniform base measure, for conditioning.

    ``theta`` has units of 1/(statistic), so on a variable with span 100 the
    fitted coefficient is ~100x smaller than on [0,1] -- and Adam's ``lr``
    lives in theta units. Without standardisation a single ``lr`` cannot serve
    both, and a wide domain overshoots on its first step.

    Dividing each statistic by its spread under the uniform makes ``theta``
    dimensionless and O(1). This is a pure reparameterisation: the
    exponential family, and hence the fitted distribution, is unchanged.
    """
    H, _ = stack_terms(terms)
    u = jax.random.uniform(jax.random.PRNGKey(seed), (n, n_vars))
    h0 = H(u)
    sd = jnp.std(h0, axis=0)
    # a statistic that is constant under the uniform carries no information;
    # leave it at scale 1 rather than dividing by ~0
    return jnp.where(sd > 1e-6, sd, 1.0)


def build_energy_fn(terms: Sequence, scales=None) -> Callable:
    """``E(theta, u) -> scalar`` for one normalised state ``u`` of shape (D,).

    The exponential family generated by the constraints' own statistics,
    optionally standardised by ``scales`` (see :func:`feature_scales`).
    """
    H, _ = stack_terms(terms)
    if scales is None:
        def energy_fn(theta, u):
            return jnp.dot(theta, H(u[None, :])[0])
    else:
        def energy_fn(theta, u):
            return jnp.dot(theta, H(u[None, :])[0] / scales)
    return energy_fn


# ---------------------------------------------------------------------------
def fit_terms(
    variables,
    estimates,
    *,
    steps: int = 400,
    n_chains: int = 1024,
    mcmc_steps: int = 3,
    lr=0.05,
    lr_decay: bool = True,
    grad_clip: float = 5.0,
    hmc_step_size: float = 0.02,
    hmc_leapfrog: int = 8,
    warmup: int = 50,
    entropy_reg: float = 1.0,
    seed: int = 0,
    verbose: bool = False,
    **builder_kw,
):
    """Fit an energy model to elicited estimates via the flow's grammar.

    Returns ``(theta, info)``.  ``info`` carries the fitted ``terms``, the
    ``energy_fn``, the final chain ``states``, a ``sample`` callable returning
    ORIGINAL-unit draws, a per-iteration ``history``, and
    ``conditional_n_eff``.

    **Conditional constraints need chains, not steps.** A conditional ``phi``
    is a ratio, so its ``dphi/dm`` carries a finite-sample bias scaling like
    ``1 / (n_chains * P(cond))``. It is silent and it does not average out --
    more steps make it worse. Check ``info["conditional_n_eff"]`` and treat
    anything under a few hundred as untrustworthy. Measured on
    ``P(x>0.5 | rain AND hol) = 0.9`` against a flow reference of
    ``P(cond) = 0.207``::

        n_chains    256     1024    4096    16384
        P(cond)     0.014   0.103   0.175   0.184
    """
    b, terms, skipped = compile_estimates(variables, estimates, **builder_kw)
    if not terms:
        raise ValueError(f"no fittable constraints; skipped={skipped}")

    lower = np.asarray(b.model.lower, np.float32)
    span = np.asarray(b.model.span, np.float32)
    n_vars = len(lower)

    tn = rescale_terms(terms, lower, span)
    # standardise the energy features so `lr` means the same thing regardless
    # of variable span; the constraint statistics stay in their own units so
    # `phi` still scores the elicited targets
    scales = feature_scales(tn, n_vars, seed=seed)
    energy_fn = build_energy_fn(tn, scales)
    grad_energy_fn = jax.grad(energy_fn, argnums=1)
    _, Phi = stack_terms(tn)
    H, _ = stack_terms(tn)
    n_params = sum(t.n_stats for t in tn)

    step_fn = build_hmc_step_fn(energy_fn, grad_energy_fn, num_leapfrog=hmc_leapfrog)
    hmc_cfg = HMCConfig(step_size=hmc_step_size, num_leapfrog_steps=hmc_leapfrog,
                        adapt_step_size=True)
    buffer = PersistentBuffer.initialize(
        n_chains=n_chains, rng_key=jax.random.PRNGKey(seed),
        step_size=hmc_step_size, n_vars=n_vars)

    grad_fn = build_term_grad(energy_fn, tn)
    # loss = Phi - entropy_reg * H, so the gradient picks up -entropy_reg * dH.
    # Needed whenever the constraints stop pinning theta: a one-sided bound is
    # flat inside its satisfied region, and a neural energy has many parameter
    # settings per moment vector. Harmless (and unnecessary) for equality
    # constraints on a linear energy, where the family is already pinned.
    ent_grad_fn = build_entropy_grad(energy_fn) if entropy_reg else None
    penalty_fn = jax.jit(lambda states: Phi(jnp.mean(H(states), axis=0),
                                            states.shape[0]))

    theta = jnp.zeros(n_params, jnp.float32)
    # A constant lr leaves Adam oscillating around the optimum at this problem's
    # curvature; cosine decay lets the final iterate settle. `lr` may also be a
    # prebuilt optax schedule, in which case it is used as given.
    sched = (optax.cosine_decay_schedule(float(lr), max(steps, 1))
             if lr_decay and isinstance(lr, (int, float)) else lr)
    opt = optax.adam(sched)
    opt_state = opt.init(theta)

    # burn the chains in under the (flat) initial energy before the first update
    for _ in range(warmup):
        buffer = advance_buffer(buffer, theta, 1, hmc_cfg, step_fn)

    history = {"iteration": [], "penalty": [], "accept_rate": [],
               "step_size": [], "grad_norm": [], "runtime_sec": []}
    for it in range(1, steps + 1):
        t0 = time.time()
        buffer = advance_buffer(buffer, theta, mcmc_steps, hmc_cfg, step_fn)
        g = grad_fn(theta, buffer.states)
        if ent_grad_fn is not None:
            g = g - entropy_reg * ent_grad_fn(theta, buffer.states)
        g = jnp.clip(g, -grad_clip, grad_clip)
        updates, opt_state = opt.update(g, opt_state, theta)
        theta = optax.apply_updates(theta, updates)

        history["iteration"].append(it)
        history["penalty"].append(float(penalty_fn(buffer.states)))
        history["accept_rate"].append(float(buffer.accept_rate))
        history["step_size"].append(float(buffer.step_size))
        history["grad_norm"].append(float(jnp.linalg.norm(g)))
        history["runtime_sec"].append(time.time() - t0)
        if verbose and it % 50 == 0:
            print(f"[fit_terms] iter {it:4d}  penalty={history['penalty'][-1]:.6f}  "
                  f"accept={buffer.accept_rate:.3f}  |g|={history['grad_norm'][-1]:.4f}")

    def sample(n: int, *, n_warmup: int = 200, thin: int = 3, seed: int = seed + 1):
        """Draw ``n`` samples in ORIGINAL units from the fitted energy."""
        buf = PersistentBuffer.initialize(
            n_chains=n_chains, rng_key=jax.random.PRNGKey(seed),
            step_size=float(buffer.step_size), n_vars=n_vars)
        for _ in range(n_warmup):
            buf = advance_buffer(buf, theta, 1, hmc_cfg, step_fn)
        out = []
        while sum(len(o) for o in out) < n:
            buf = advance_buffer(buf, theta, thin, hmc_cfg, step_fn)
            out.append(np.asarray(buf.states))
        u = np.concatenate(out, axis=0)[:n]
        return lower + span * u

    # Effective sample size behind each conditional term. Every conditional
    # kind puts the condition statistic `c` at local index 1 (see
    # constraint_terms.build_term), so n_eff = n_chains * E[c]. The Jensen
    # bias of a ratio phi scales like 1/n_eff, and it is silent: measured on
    # P(x>.5 | rain AND hol)=0.9 with P(cond) ~ 0.2, at 256 chains the fit
    # collapses the slice to 0.014 (flow reference 0.207) and gets *worse*
    # with more steps. Chains, not steps, are the lever:
    #     256 -> 0.014   1024 -> 0.103   4096 -> 0.175   16384 -> 0.184
    # Treat n_eff below ~200 as untrustworthy rather than as a misfit.
    final_m = np.asarray(jnp.mean(H(buffer.states), axis=0))
    n_eff, off = [], 0
    for t in tn:
        if t.kind.startswith("cond_"):
            n_eff.append({"kind": t.kind,
                          "p_cond": float(final_m[off + 1]),
                          "n_eff": float(n_chains * final_m[off + 1])})
        off += t.n_stats

    info = {
        "terms": tn,
        "conditional_n_eff": n_eff,
        "energy_fn": energy_fn,
        "states": np.asarray(buffer.states),
        "sample": sample,
        "history": history,
        "skipped": skipped,
        "n_params": n_params,
        "builder": b,
        "kinds": [t.kind for t in tn],
        "feature_scales": np.asarray(scales),
        "entropy_reg": float(entropy_reg),
    }
    return theta, info


# ---------------------------------------------------------------------------
def constraint_report(info: dict, n_samples: int = 50_000, seed: int = 0):
    """Per-estimate fit check for a :func:`fit_terms` result.

    Shares its implementation with the flow builder's
    :meth:`~calibrated_response.maxent_sampler.distribution_builder.DistributionBuilder.constraint_report`
    -- both call ``evaluate_report_rows`` on an ``(N, D)`` matrix of
    original-unit draws -- so a row means the same thing whichever backend
    produced it, and the two are directly comparable on the same estimates.

    ``credence`` is always None here: robust gates are refused by
    :func:`compile_estimates`.
    """
    from calibrated_response.maxent_sampler.distribution_builder import (
        evaluate_report_rows,
    )
    x = info["sample"](n_samples, seed=seed)
    return evaluate_report_rows(info["builder"]._report_rows, x)
