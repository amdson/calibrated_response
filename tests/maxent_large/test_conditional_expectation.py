from __future__ import annotations

import numpy as np
import pytest

from calibrated_response.maxent_large.distribution_builder import DistributionBuilder
from calibrated_response.maxent_large.maxent_solver import JAXSolverConfig
from calibrated_response.models.query import (
    ConditionalExpectationEstimate,
    EqualityProposition,
)
from calibrated_response.models.variable import BinaryVariable, ContinuousVariable


@pytest.mark.xfail(
    reason="multi-condition conjunctions are silently decomposed into one "
           "feature per condition; see assertion body",
    strict=True,
)
def test_two_condition_expectation_is_supported() -> None:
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
        ConditionalExpectationEstimate(
            id="ce_two",
            variable="x",
            conditions=[
                EqualityProposition(variable="rain", variable_type="binary", value=True),
                EqualityProposition(variable="holiday", variable_type="binary", value=True),
            ],
            expected_value=0.8,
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
            seed=13,
        ),
    )

    distribution, info = builder.build(target_variable="x")

    assert len(distribution.bin_probabilities) == 10
    assert np.isclose(sum(distribution.bin_probabilities), 1.0, atol=1e-6)
    assert not any("conditional expectation unsupported" in msg for msg in info["skipped_constraints"])

    # The conjunction must become ONE feature over both condition variables.
    # It currently becomes two independent single-condition features
    # (E[x|rain]=0.8 AND E[x|holiday]=0.8), which is a strictly weaker --
    # and different -- constraint than E[x | rain AND holiday]=0.8.
    # _build_features loops `for cond in est.conditions` and emits one feature
    # per condition (distribution_builder.py:286).  Nothing lands in
    # `skipped`, so the weakening is silent.
    cond_vars = [getattr(f, "cond_var", None) for f in builder.feature_specs]
    assert len(builder.feature_specs) == 1, (
        f"expected one joint feature, got {len(builder.feature_specs)} "
        f"single-condition features over cond_vars={cond_vars}")

