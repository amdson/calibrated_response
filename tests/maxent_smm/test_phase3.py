"""Phase 3: shared constraint reporting, conjunctions, and conditional n_eff.

Three things land here:

1. ``constraint_report`` is now one implementation
   (``distribution_builder.evaluate_report_rows``) that both backends call, so
   a report row means the same thing whichever solver produced the samples.
2. Multi-condition conjunctions are handled correctly by the ported path.
   ``maxent_smm``'s own builder decomposes ``P(f | A AND B)`` into two
   single-condition features; routing through the flow builder's ``_and_all``
   gives one joint constraint.
3. A conditional ``phi`` is a ratio, so its ``dphi/dm`` carries a
   finite-sample bias scaling like ``1/(n_chains * P(cond))``. It is silent,
   it does not average out over steps, and it can be severe. ``fit_terms``
   now reports ``conditional_n_eff`` so it is visible.
"""

from __future__ import annotations

import numpy as np
import pytest

from calibrated_response.maxent_smm.distribution_builder import (
    DistributionBuilder as OldEbm,
)
from calibrated_response.maxent_smm.term_solver import (
    compile_estimates, constraint_report, fit_terms,
)
from calibrated_response.models.query import (
    ConditionalProbabilityEstimate, CorrelationEstimate, EqualityProposition,
    ExpectationEstimate, InequalityProposition, ProbabilityEstimate,
)
from calibrated_response.models.variable import BinaryVariable, ContinuousVariable


def _c(name, lo=0.0, hi=1.0):
    return ContinuousVariable(name=name, description=name,
                              lower_bound=lo, upper_bound=hi, unit="u")


CONJ_VARS = [_c("x"), BinaryVariable(name="rain", description="R"),
             BinaryVariable(name="hol", description="H")]
CONJ_EST = [ConditionalProbabilityEstimate(
    id="cp",
    proposition=InequalityProposition(variable="x", variable_type="continuous",
                                      threshold=0.5, is_lower_bound=True),
    conditions=[EqualityProposition(variable="rain", variable_type="binary", value=True),
                EqualityProposition(variable="hol", variable_type="binary", value=True)],
    probability=0.9)]


# ---------------------------------------------------------------------------
# 1. shared constraint report
# ---------------------------------------------------------------------------
@pytest.fixture(scope="module")
def mixed_report():
    est = [
        ExpectationEstimate(id="e1", variable="a", expected_value=0.7),
        ExpectationEstimate(id="e2", variable="b", expected_value=0.4, relation="le"),
        ProbabilityEstimate(id="p1", proposition=InequalityProposition(
            variable="a", variable_type="continuous",
            threshold=0.5, is_lower_bound=True), probability=0.8),
        CorrelationEstimate(id="c1", variable_a="a", variable_b="b", correlation=0.3),
    ]
    _, info = fit_terms([_c("a"), _c("b")], est, value_penalty="square", steps=500)
    return {r["id"]: r for r in constraint_report(info, 20_000)}


def test_report_covers_every_estimate(mixed_report):
    assert set(mixed_report) == {"e1", "e2", "p1", "c1"}
    for r in mixed_report.values():
        assert set(r) >= {"id", "estimate", "relation", "target", "fitted",
                          "error", "error_rel", "p_cond", "credence"}


def test_report_fits_are_close_to_target(mixed_report):
    for eid, tol in [("e1", 0.06), ("p1", 0.08), ("c1", 0.12)]:
        r = mixed_report[eid]
        assert abs(r["fitted"] - r["target"]) < tol, r


def test_satisfied_one_sided_bound_reports_zero_violation(mixed_report):
    """``error`` stays signed, ``error_rel`` is the one-sided violation -- so
    sorting by |error_rel| surfaces real misfits, not slack bounds."""
    r = mixed_report["e2"]
    assert r["relation"] == "le"
    assert r["fitted"] <= r["target"] + 1e-9, r
    assert r["error"] < 0.0
    assert r["error_rel"] == 0.0


def test_report_is_the_same_implementation_as_the_flow():
    import inspect
    from calibrated_response.maxent_sampler import distribution_builder as fdb
    assert "evaluate_report_rows" in inspect.getsource(fdb.DistributionBuilder.constraint_report)


# ---------------------------------------------------------------------------
# 2. multi-condition conjunctions
# ---------------------------------------------------------------------------
def test_conjunction_compiles_to_one_joint_constraint():
    """The old builder emits one feature per condition; the ported path emits
    one term over the conjunction."""
    old = OldEbm(variables=CONJ_VARS, estimates=CONJ_EST)
    assert len(old.feature_specs) == 2, "old builder no longer decomposes -- recheck"
    assert {getattr(f, "cond_var", None) for f in old.feature_specs} == {1, 2}

    _, terms, skipped = compile_estimates(CONJ_VARS, CONJ_EST)
    assert len(terms) == 1 and terms[0].kind == "cond_prob_nll"
    assert skipped == []


@pytest.mark.slow
def test_conjunction_does_not_pin_the_marginal_conditionals():
    """P(f | A AND B) = 0.9 must not become P(f | A) = P(f | B) = 0.9.

    Reference values come from the flow backend on the same estimate
    (P(both) ~ 0.207, P(x>.5 | both) ~ 0.897). Note the maxent P(both) is
    *below* the unconstrained 0.25: forcing the slice costs
    P(cond) * KL(Bern(0.9) || Bern(0.5)) nats, so entropy shrinks it.
    """
    _, info = fit_terms(CONJ_VARS, CONJ_EST, steps=800, n_chains=4096)
    x = info["sample"](40_000)
    rain, hol = x[:, 1] > 0.5, x[:, 2] > 0.5
    both = rain & hol

    assert float((x[both, 0] > 0.5).mean()) == pytest.approx(0.9, abs=0.06)

    # The sharp test is the COMPLEMENT slice. If the conjunction had been
    # decomposed into P(f|rain) = P(f|hol) = 0.9, then rain-and-not-hol would
    # also read ~0.9; under the joint constraint it is unconstrained and must
    # sit near 0.5.
    only_rain, only_hol = rain & ~hol, hol & ~rain
    assert abs(float((x[only_rain, 0] > 0.5).mean()) - 0.5) < 0.12
    assert abs(float((x[only_hol, 0] > 0.5).mean()) - 0.5) < 0.12

    # The marginal conditional is then the mixture, NOT ~0.5 -- checking it
    # against 0.5 was a wrong mental model:
    #   P(f|rain) = P(hol|rain)*0.9 + P(!hol|rain)*P(f|rain,!hol) ~ 0.66
    p_hol_given_rain = float(both.sum()) / float(rain.sum())
    expected = (p_hol_given_rain * float((x[both, 0] > 0.5).mean())
                + (1 - p_hol_given_rain) * float((x[only_rain, 0] > 0.5).mean()))
    assert float((x[rain, 0] > 0.5).mean()) == pytest.approx(expected, abs=0.02)
    # slice not collapsed (256 chains gives 0.014) nor left unconstrained (0.25)
    assert 0.12 < float(both.mean()) < 0.28, f"P(both) = {both.mean():.4f}"


# ---------------------------------------------------------------------------
# 3. the conditional bias is visible
# ---------------------------------------------------------------------------
def test_conditional_n_eff_is_reported_and_scales_with_chains():
    """n_eff = n_chains * P(cond) is what governs the ratio estimator's bias.

    It is reported because the failure is otherwise silent: the fit looks
    converged and the constraint looks satisfied while the joint is wrong.
    """
    small = fit_terms(CONJ_VARS, CONJ_EST, steps=400, n_chains=256)[1]
    large = fit_terms(CONJ_VARS, CONJ_EST, steps=400, n_chains=4096)[1]

    for info in (small, large):
        (row,) = info["conditional_n_eff"]
        assert row["kind"] == "cond_prob_nll"
        assert row["n_eff"] == pytest.approx(
            row["p_cond"] * (256 if info is small else 4096), rel=1e-3)

    assert small["conditional_n_eff"][0]["n_eff"] < 100, \
        "expected the 256-chain fit to be starved; it is the cautionary case"
    assert large["conditional_n_eff"][0]["n_eff"] > 300


def test_moment_ema_knob_is_gone():
    """A moment EMA was tried as variance reduction and is unsound: a stale
    ``m`` makes ``g`` refer to a different distribution than the covariance,
    which inverted the early gradient on a correlation fit. Guard against it
    being reintroduced as a default.
    """
    import inspect
    from calibrated_response.maxent_smm import term_gradient, term_solver
    assert "m_for_g" not in inspect.getsource(term_gradient.build_term_surrogate)
    assert "moment_ema" not in inspect.signature(term_solver.fit_terms).parameters
