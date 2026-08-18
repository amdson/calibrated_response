from __future__ import annotations

import numpy as np
import pytest

from calibrated_response.maxent_large.distribution_builder import DistributionBuilder
from calibrated_response.maxent_large.maxent_solver import JAXSolverConfig
from calibrated_response.models.query import (
    ConditionalProbabilityEstimate,
    EqualityProposition,
    InequalityProposition,
)
from calibrated_response.models.variable import BinaryVariable, ContinuousVariable


@pytest.mark.xfail(
    reason="multi-condition conjunctions are silently decomposed into one "
           "feature per condition; see assertion body",
    strict=True,
)
def test_two_condition_probability_is_supported() -> None:
    variables = [
        ContinuousVariable(
            name="x",
            description="Target",
            lower_bound=0.0,
            upper_bound=1.0,
            unit="u",
        ),
        BinaryVariable(name="rain", description="Rain"),
        BinaryVariable(name="holiday", description="Holiday"),
    ]

    estimates = [
        ConditionalProbabilityEstimate(
            id="cp_two",
            proposition=InequalityProposition(
                variable="x",
                variable_type="continuous",
                threshold=0.7,
                is_lower_bound=True,
            ),
            conditions=[
                EqualityProposition(variable="rain", variable_type="binary", value=True),
                EqualityProposition(variable="holiday", variable_type="binary", value=True),
            ],
            probability=0.8,
        )
    ]

    builder = DistributionBuilder(
        variables=variables,
        estimates=estimates,
        solver_config=JAXSolverConfig(
            num_iterations=8,
            num_chains=24,
            mcmc_steps_per_iteration=2,
            max_bins=10,
            seed=11,
        ),
    )

    distribution, info = builder.build(target_variable="x")

    assert len(distribution.bin_probabilities) == 10
    assert np.isclose(sum(distribution.bin_probabilities), 1.0, atol=1e-6)
    assert not any("only one-condition" in msg for msg in info["skipped_constraints"])

    # P(x>t | rain AND holiday) = 0.8 must become ONE feature over both
    # condition variables.  It currently becomes two independent features
    # (P(x>t|rain)=0.8 AND P(x>t|holiday)=0.8) -- a different constraint.
    # See _add_conditional_probability_features (distribution_builder.py:232).
    cond_vars = [getattr(f, "cond_var", None) for f in builder.feature_specs]
    assert len(builder.feature_specs) == 1, (
        f"expected one joint feature, got {len(builder.feature_specs)} "
        f"single-condition features over cond_vars={cond_vars}")

