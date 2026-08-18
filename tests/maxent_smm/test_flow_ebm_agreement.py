"""Differential tests: flow sampler vs SMM energy model vs analytic maxent.

Both solvers claim to produce the maximum-entropy joint consistent with the
elicited constraints.  For small problems that joint is computable in closed
form, so these tests pin BOTH backends to the same known answer rather than
only to each other -- an agreement-only test passes when both are wrong the
same way.

The two solvers reach maxent by opposite routes, which is what makes the
comparison informative:

* the flow can represent any density, so its entropy term is an explicit
  ``-entropy_reg * H(x)`` in the loss;
* the energy model is an exponential family, so it is maxent *by
  construction* for whatever moments it realises -- no entropy term exists
  or is needed.

A regression in either shows up here as a divergence from the analytic
reference, not as an exception.
"""

from __future__ import annotations

import numpy as np
import pytest

from calibrated_response.models.query import ExpectationEstimate, ProbabilityEstimate
from calibrated_response.models.query import InequalityProposition
from calibrated_response.models.variable import ContinuousVariable

from _harness import fit_flow, fit_ebm, maxent_given_mean, maxent_given_tail


def _unit(name="x"):
    return ContinuousVariable(name=name, description=name,
                              lower_bound=0.0, upper_bound=1.0, unit="u")


def _stats(x: np.ndarray, col: int = 0) -> dict:
    v = x[:, col]
    return {"mean": float(v.mean()), "var": float(v.var()),
            "p_gt_half": float((v > 0.5).mean())}


# ---------------------------------------------------------------------------
# 1. mean constraint -> exponential maxent density
# ---------------------------------------------------------------------------
def test_mean_constraint_matches_analytic_maxent(backend):
    """E[x] = 0.7 on [0,1].  The maxent answer is p(x) ∝ exp(lam·x) with
    lam ≈ 2.672, giving var ≈ 0.0603 and P(x>0.5) ≈ 0.792.

    The variance is the part that matters: hitting the mean is easy, and a
    solver that over-concentrates still reports a perfect constraint fit.
    """
    fit, name = backend
    ref = maxent_given_mean(0.7)
    got = _stats(fit([_unit()], [ExpectationEstimate(
        id="e", variable="x", expected_value=0.7)]))

    assert abs(got["mean"] - ref["mean"]) < 0.03, f"{name}: {got} vs {ref}"
    # width within 35% of maxent -- loose enough for MC + fit error, tight
    # enough to catch collapse (a 2x-narrow fit fails)
    assert 0.65 < got["var"] / ref["var"] < 1.35, \
        f"{name}: var {got['var']:.4f} vs maxent {ref['var']:.4f}"
    assert abs(got["p_gt_half"] - ref["p_gt_half"]) < 0.06, f"{name}: {got} vs {ref}"


# ---------------------------------------------------------------------------
# 2. tail constraint -> two-level step density
# ---------------------------------------------------------------------------
def test_tail_constraint_matches_analytic_maxent(backend):
    """P(x > 0.5) = 0.8 on [0,1].  Maxent is uniform on each side of the
    threshold: mean 0.65, var ≈ 0.0658."""
    fit, name = backend
    ref = maxent_given_tail(0.5, 0.8)
    est = ProbabilityEstimate(
        id="p", proposition=InequalityProposition(
            variable="x", variable_type="continuous",
            threshold=0.5, is_lower_bound=True),
        probability=0.8)
    got = _stats(fit([_unit()], [est]))

    assert abs(got["p_gt_half"] - 0.8) < 0.07, f"{name}: {got} vs {ref}"
    assert abs(got["mean"] - ref["mean"]) < 0.05, f"{name}: {got} vs {ref}"


# ---------------------------------------------------------------------------
# 3. independence -- the structural property, not a moment
# ---------------------------------------------------------------------------
def test_marginal_constraints_induce_no_correlation(backend):
    """Two variables, one mean constraint each, nothing linking them.

    The maxent joint is the product of the marginals, so Corr(a, b) = 0.
    This is the check an entropy term exists to pass: any joint matching both
    means satisfies the constraints, and only the maxent one is independent.
    A collapsed fit (mass on a curve) hits both means with |corr| near 1.
    """
    fit, name = backend
    x = fit([_unit("a"), _unit("b")],
            [ExpectationEstimate(id="ea", variable="a", expected_value=0.3),
             ExpectationEstimate(id="eb", variable="b", expected_value=0.7)])

    assert abs(float(x[:, 0].mean()) - 0.3) < 0.05, f"{name}: mean a"
    assert abs(float(x[:, 1].mean()) - 0.7) < 0.05, f"{name}: mean b"
    corr = float(np.corrcoef(x[:, 0], x[:, 1])[0, 1])
    assert abs(corr) < 0.12, f"{name}: spurious correlation {corr:.3f}"


# ---------------------------------------------------------------------------
# 4. the two backends against each other
# ---------------------------------------------------------------------------
def test_backends_agree_on_the_same_problem():
    """Cross-check on the mean-constraint problem.  Both are fitted to the
    same estimate with the same (squared-residual) semantics, so their
    marginals should agree to within the looser of the two fits' error."""
    est = [ExpectationEstimate(id="e", variable="x", expected_value=0.35)]
    a = _stats(fit_flow([_unit()], est))
    b = _stats(fit_ebm([_unit()], est))

    assert abs(a["mean"] - b["mean"]) < 0.05, f"flow {a} vs ebm {b}"
    assert abs(a["p_gt_half"] - b["p_gt_half"]) < 0.10, f"flow {a} vs ebm {b}"
    assert 0.6 < a["var"] / b["var"] < 1.7, f"flow {a} vs ebm {b}"


# ---------------------------------------------------------------------------
# 5. the flow's DEFAULT penalty vs maxent  (documents a measured discrepancy)
# ---------------------------------------------------------------------------
@pytest.mark.xfail(
    reason="value_penalty='nll' (the builder default) fits a marginal ~3x "
           "narrower than maxent for a single expectation estimate: measured "
           "var 0.019 vs analytic 0.0603 for E[x]=0.7 on [0,1] "
           "(value_rel_sd=0.05 -> tau=0.05). _add's docstring states the "
           "opposite -- that one estimate 'leaves the marginal maxent-wide' "
           "because the 1/2·log(Var+sd^2) Occam term saturates and entropy "
           "wins. At Var~0.06, tau=0.05 that term's gradient is ~8, which "
           "entropy does not outweigh. value_penalty='square' matches maxent "
           "(var 0.062), so the shrink is the nll form, not the fit.",
    strict=True,
)
def test_flow_nll_default_is_maxent_wide():
    """The documented contract for a single expectation estimate under the
    default synthetic-likelihood penalty."""
    ref = maxent_given_mean(0.7)
    got = _stats(fit_flow([_unit()],
                          [ExpectationEstimate(id="e", variable="x",
                                               expected_value=0.7)],
                          value_penalty="nll"))
    assert 0.65 < got["var"] / ref["var"] < 1.35, \
        f"nll var {got['var']:.4f} vs maxent {ref['var']:.4f}"


# ---------------------------------------------------------------------------
# 6. the energy solver's DEFAULT indicator sharpness  (measured bias)
# ---------------------------------------------------------------------------
@pytest.mark.xfail(
    reason="JAXSolverConfig.indicator_sharpness defaults to 10.0, at which "
           "sigmoid(10(x-0.5)) leaks 0.007..0.993 across [0,1]: matching "
           "E[sigmoid] = 0.8 is then materially not P(x>0.5) = 0.8. Measured "
           "for P(x>0.5)=0.8 on [0,1]: sharpness 10 -> P=0.854, mean=0.717 "
           "(analytic 0.800 / 0.650); 20 -> 0.815; 40 -> 0.827; 80 -> 0.793, "
           "mean 0.652, var 0.0612 vs analytic 0.0608. The machinery is "
           "right, the default is too soft -- the flow builder uses 80. Note "
           "the energy backend needs f differentiable in x for HMC, so it "
           "cannot use the flow's straight-through trick on the ENERGY "
           "features; it can use exactly hard indicators for the constrained "
           "STATISTICS, since the score-function estimator never "
           "differentiates them w.r.t. x.",
    strict=True,
)
def test_default_indicator_sharpness_is_unbiased():
    """P(x>0.5)=0.8 should land at 0.8 under the shipped defaults."""
    est = [ProbabilityEstimate(
        id="p", proposition=InequalityProposition(
            variable="x", variable_type="continuous",
            threshold=0.5, is_lower_bound=True),
        probability=0.8)]
    got = _stats(fit_ebm([_unit()], est, indicator_sharpness=10.0))
    assert abs(got["p_gt_half"] - 0.8) < 0.02, f"{got}"
