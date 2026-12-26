"""``term_solver.fit_terms``: the flow's constraint grammar, fitted as an EBM.

Phase 2 of the port. ``maxent_smm.DistributionBuilder`` compiles estimates
into its own narrow ``FeatureSpec`` surface; ``term_solver`` routes the *flow*
builder's output -- the estimate dispatch in ``sample_losses.py`` and the
belief calibration in ``_add`` -- into an energy fit driven by the generalised
score-function estimator.

What these tests establish, in order of importance:

1. it reproduces closed-form maxent, including the exponential-family
   parameter itself (not just the moments);
2. **one-sided relations have the right semantics** -- a binding bound moves
   to the boundary, a slack bound leaves the distribution alone. The old
   builder never reads ``est.relation``, so it fits ``E[a] <= 0.7`` as
   ``E[a] = 0.7``: a silent semantic error, worse than skipping;
3. correlations and equations fit at all -- the old builder drops both;
4. original-unit variables are handled (chains are normalised to [0,1]^D, the
   constraint closures are not).
"""

from __future__ import annotations

import numpy as np
import pytest

from calibrated_response.maxent_smm.distribution_builder import (
    DistributionBuilder as OldEbm,
)
from calibrated_response.maxent_smm.term_solver import compile_estimates, fit_terms
from calibrated_response.models.query import (
    CorrelationEstimate, EquationEstimate, ExpectationEstimate,
    InequalityProposition, ProbabilityEstimate,
)
from calibrated_response.models.variable import ContinuousVariable

from _harness import maxent_given_mean, maxent_given_tail


def _v(name, lo=0.0, hi=1.0):
    return ContinuousVariable(name=name, description=name,
                              lower_bound=lo, upper_bound=hi, unit="u")


UNIT = [_v("a"), _v("b")]


# ---------------------------------------------------------------------------
# 1. closed-form maxent
# ---------------------------------------------------------------------------
def test_mean_constraint_recovers_the_maxent_family():
    """E[a] = 0.7 on [0,1].  The energy is theta*a, so the fitted theta must
    equal the analytic exponential-family parameter, not merely reproduce the
    moment: p(x) ∝ exp(lam*x) with lam = 2.672, and E = -log p gives
    theta = -lam."""
    ref = maxent_given_mean(0.7)
    theta, info = fit_terms([_v("a")],
                            [ExpectationEstimate(id="e", variable="a",
                                                 expected_value=0.7)],
                            value_penalty="square", steps=300)
    x = info["sample"](20_000)[:, 0]

    assert info["kinds"] == ["expect"]
    assert abs(float(x.mean()) - ref["mean"]) < 0.03
    assert 0.8 < float(x.var()) / ref["var"] < 1.25
    # theta is fitted in standardised units (see term_solver.feature_scales);
    # divide by the scale to compare against the analytic family parameter
    unscaled = float(np.asarray(theta)[0] / info["feature_scales"][0])
    assert abs(unscaled - (-2.6718)) < 0.45, \
        f"theta/scale = {unscaled:.4f} vs analytic -2.6718"


def test_tail_constraint_recovers_analytic_maxent():
    """P(a > 0.5) = 0.8 -> the two-level step density (mean 0.65)."""
    ref = maxent_given_tail(0.5, 0.8)
    _, info = fit_terms(
        [_v("a")],
        [ProbabilityEstimate(id="p", proposition=InequalityProposition(
            variable="a", variable_type="continuous",
            threshold=0.5, is_lower_bound=True), probability=0.8)],
        steps=400)
    x = info["sample"](20_000)[:, 0]
    assert abs(float((x > 0.5).mean()) - 0.8) < 0.07
    assert abs(float(x.mean()) - ref["mean"]) < 0.06


# ---------------------------------------------------------------------------
# 2. one-sided semantics -- the thing the old builder silently gets wrong
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("target,relation,expected,label", [
    (0.7, "le", 0.5, "slack ceiling -> stays uniform"),
    (0.3, "ge", 0.5, "slack floor -> stays uniform"),
])
def test_slack_one_sided_bounds_leave_the_joint_alone(target, relation, expected, label):
    """A bound the uniform already satisfies must not move anything.

    The unconstrained mean on [0,1] is 0.5, so ``E[a] <= 0.7`` is slack: the
    hinge contributes no gradient and the fit stays uniform. The old builder
    never reads ``relation`` and would pin the mean to 0.7 instead -- this is
    the case where the new path is unambiguously right.
    """
    _, info = fit_terms([_v("a")],
                        [ExpectationEstimate(id="e", variable="a",
                                             expected_value=target,
                                             relation=relation)],
                        value_penalty="square", steps=300)
    got = float(info["sample"](20_000)[:, 0].mean())
    assert abs(got - expected) < 0.06, f"{label}: mean {got:.4f}, expected ~{expected}"


@pytest.mark.parametrize("target,relation", [(0.3, "le"), (0.7, "ge")])
def test_binding_one_sided_bounds_sit_on_the_boundary(target, relation):
    """A bound the uniform violates: maxent sits exactly on it.

    This only works because of the entropy term. A hinge is identically flat
    inside its satisfied region (phi and dphi/dm both zero), so phi alone does
    not select a distribution and the fit drifts past the bound -- measured
    0.2226 for ``E[a] <= 0.3`` at ``entropy_reg=0``. ``-entropy_reg * H``
    breaks the tie; see ``test_entropy_reg_is_what_fixes_flat_hinges``.
    """
    _, info = fit_terms([_v("a")],
                        [ExpectationEstimate(id="e", variable="a",
                                             expected_value=target,
                                             relation=relation)],
                        value_penalty="square", steps=400)
    got = float(info["sample"](20_000)[:, 0].mean())
    assert abs(got - target) < 0.04, f"mean {got:.4f}, expected the bound {target}"


def test_old_builder_ignores_relation_entirely():
    """Regression guard on the parity claim: ``est.relation`` is never read by
    the old feature builder, so a one-sided estimate is compiled to the same
    feature as an equality.  When this starts failing, the old path has been
    fixed and the note in TESTING_NOTES can go."""
    import inspect
    from calibrated_response.maxent_smm import distribution_builder as db
    assert "relation" not in inspect.getsource(db), \
        "maxent_smm.distribution_builder now references `relation` -- recheck"


# ---------------------------------------------------------------------------
# 3. kinds the old builder cannot express
# ---------------------------------------------------------------------------
def test_correlation_fits_and_is_dropped_by_the_old_builder():
    est = [CorrelationEstimate(id="c", variable_a="a", variable_b="b",
                               correlation=0.6)]
    assert any("unsupported estimate type" in s
               for s in OldEbm(variables=UNIT, estimates=est).skipped)

    _, info = fit_terms(UNIT, est, steps=500)
    assert info["kinds"] == ["corr"]
    # corr needs (a, b, ab, a^2, b^2): five sufficient statistics
    assert info["n_params"] == 5
    x = info["sample"](20_000)
    got = float(np.corrcoef(x[:, 0], x[:, 1])[0, 1])
    assert abs(got - 0.6) < 0.10, f"fitted corr {got:.3f}"


def test_equation_fits_and_is_dropped_by_the_old_builder():
    """b = a + N(0, sigma).

    sigma is 0.20 rather than a tight value on purpose: the energy carries a
    theta*r^2 term, and Var(r) = 1/(2*theta) for that family, so a tight
    equation needs theta ~ 1/(2 sigma^2) -- 200 at sigma=0.05. Adam walks
    there monotonically but slowly, so tight equations are a step-count/lr
    question, not a correctness one.
    """
    est = [EquationEstimate(id="q", lhs="b", rhs="a", noise_sd=0.20)]
    assert any("unsupported estimate type" in s
               for s in OldEbm(variables=UNIT, estimates=est).skipped)

    theta, info = fit_terms(UNIT, est, steps=600)
    x = info["sample"](20_000)
    resid_sd = float((x[:, 1] - x[:, 0]).std())
    assert abs(resid_sd - 0.20) < 0.05, f"residual sd {resid_sd:.4f}"

    # the fitted curvature must match the realised spread: Var(r) = 1/(2 theta_1)
    t1 = float(np.asarray(theta)[1] / info["feature_scales"][1])
    assert t1 > 0, f"expected a positive r^2 coefficient, got {t1}"
    predicted = 1.0 / np.sqrt(2.0 * t1)
    assert abs(predicted - resid_sd) / resid_sd < 0.25, \
        f"theta_1={t1:.2f} predicts sd {predicted:.4f}, measured {resid_sd:.4f}"


# ---------------------------------------------------------------------------
# 4. units -- chains are normalised, constraint closures are not
# ---------------------------------------------------------------------------
def test_original_units_are_respected():
    """E[x] = 70 on [0, 100].

    HMC runs in [0,1]^D while the flow's constraint closures read original
    units; ``rescale_terms`` composes the denormalisation into ``h``. Without
    it this fits the mean to 70 *in normalised space*, which is off the domain
    entirely -- so a plain mean check is a sharp test of the adapter.
    """
    _, info = fit_terms([_v("x", 0.0, 100.0)],
                        [ExpectationEstimate(id="e", variable="x",
                                             expected_value=70.0)],
                        value_penalty="square", steps=300)
    got = float(info["sample"](20_000)[:, 0].mean())
    assert abs(got - 70.0) < 3.0, f"mean {got:.2f}, expected ~70"


# ---------------------------------------------------------------------------
# 5. refusals
# ---------------------------------------------------------------------------
def test_robust_mode_is_refused_not_silently_dropped():
    """robust=True emits 'onoff' gates, which need a hybrid estimator this
    driver does not implement.  Refusing beats fitting a different model."""
    with pytest.raises(ValueError, match="onoff"):
        compile_estimates(UNIT, [ExpectationEstimate(
            id="e", variable="a", expected_value=0.5)], robust=True)


def test_no_fittable_constraints_raises():
    with pytest.raises(ValueError, match="no fittable constraints"):
        fit_terms(UNIT, [], steps=1)


def test_smooth_indicators_are_forced():
    """Straight-through indicators have a hard step in the forward pass, which
    would make the HMC Hamiltonian discontinuous."""
    b, _, _ = compile_estimates(UNIT, [ExpectationEstimate(
        id="e", variable="a", expected_value=0.5)])
    assert b.st_indicators is False


# ---------------------------------------------------------------------------
# 6. the entropy term
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("target,relation", [(0.3, "le"), (0.7, "ge")])
def test_entropy_reg_is_what_fixes_flat_hinges(target, relation):
    """Without it the fit drifts past a binding bound; with it, it sits on it.

    Pins the causal claim rather than just the outcome: if someone defaults
    ``entropy_reg`` back to 0, the boundary test above fails and this one
    explains why.
    """
    def mean_at(er):
        _, info = fit_terms([_v("a")],
                            [ExpectationEstimate(id="e", variable="a",
                                                 expected_value=target,
                                                 relation=relation)],
                            value_penalty="square", steps=400, entropy_reg=er)
        return float(info["sample"](20_000)[:, 0].mean())

    off, on = mean_at(0.0), mean_at(1.0)
    assert abs(off - target) > 0.015, \
        f"expected drift past the bound without entropy, got {off:.4f}"
    assert abs(on - target) < 0.04, f"entropy_reg=1 should sit on the bound, got {on:.4f}"
    assert abs(on - target) < abs(off - target)


def test_entropy_reg_does_not_disturb_a_pinned_equality():
    """For an equality constraint on a linear energy the family is already
    pinned, so the entropy term should be close to a no-op -- it must not be
    buying the one-sided fix at the cost of the equality case."""
    def mean_at(er):
        _, info = fit_terms([_v("a")],
                            [ExpectationEstimate(id="e", variable="a",
                                                 expected_value=0.7)],
                            value_penalty="square", steps=400, entropy_reg=er)
        return float(info["sample"](20_000)[:, 0].mean())
    assert abs(mean_at(0.0) - mean_at(1.0)) < 0.03
