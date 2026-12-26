"""Unit tests for OR elicitation grammar, complement->OR conversion, and multi-LLM combination."""
from __future__ import annotations

import math

import pytest

from calibrated_response.generation.protocol import (
    _EST_SCOPES,
    _GRAMMAR_SYSTEM,
    combine_estimates,
    complements_to_odds_ratios,
    quantity_key,
)
from calibrated_response.models.natural_response import (
    NaturalEstimate,
    NaturalEstimateList,
    parse_natural_syntax,
)


def test_natural_estimate_admits_odds_ratios():
    """EXPRESSION_PATTERN + Pydantic validation must accept OR forms for live LLM output."""
    items = [
        {"logic": "positive link", "expression": "OR(rate_cut = True, spy_up = True) = 3.5 ~ 0.5"},
        {"logic": "fraction link", "expression": "OR(a, b) = 1/4 ~ 0.6"},
        {"logic": "directional bound", "expression": "OR(a, oil > 90) > 2.0 ~ 0.5"},
        {"logic": "conditional OR", "expression": "OR(a, b | c = True) = 2.5"},
    ]
    parsed = NaturalEstimateList.model_validate({"estimates": items})
    ests = parsed.convert_all()
    assert len(ests) == 4
    assert ests[0].estimate_type == "odds_ratio"
    assert ests[0].odds_ratio == pytest.approx(3.5)
    assert ests[0].sd == pytest.approx(0.5)
    assert ests[1].odds_ratio == pytest.approx(0.25)
    assert ests[2].relation == "ge"
    assert len(ests[3].conditions) == 1


def test_protocol_prompts_include_or_and_new_scopes():
    assert "OR(" in _GRAMMAR_SYSTEM
    assert "odds_ratios" in _EST_SCOPES
    assert "both_arms" in _EST_SCOPES
    assert "OR(" in _EST_SCOPES["target_connections"]
    assert "OR(" in _EST_SCOPES["pairwise"]


def test_complements_to_odds_ratios_cancels_base_rate_and_preserves_context():
    # P(a | b) = 0.8 -> logit +1.3863; P(a | not b) = 0.2 -> logit -1.3863; OR = 16
    ests = [
        parse_natural_syntax("P(a = True) = 0.5 ~ 0.3"),
        parse_natural_syntax("P(a = True | b = True) = 0.8 ~ 0.4"),
        parse_natural_syntax("P(a = True | b = False) = 0.2 ~ 0.5"),
        # Conditional context preserved
        parse_natural_syntax("P(a = True | b = True, c = True) = 0.75 ~ 0.4"),
        parse_natural_syntax("P(a = True | b = False, c = True) = 0.5 ~ 0.4"),
        # Unpaired conditional passes through
        parse_natural_syntax("P(d = True | b = True) = 0.6 ~ 0.4"),
    ]
    out = complements_to_odds_ratios(ests, default_sd=0.4)
    assert len(out) == 4
    assert out[0].estimate_type == "probability"
    assert out[1].estimate_type == "odds_ratio"
    assert out[1].odds_ratio == pytest.approx(16.0, rel=1e-4)
    assert out[1].sd == pytest.approx(0.5)
    assert out[2].estimate_type == "odds_ratio"
    assert out[2].odds_ratio == pytest.approx(3.0, rel=1e-4)
    assert len(out[2].conditions) == 1
    assert out[3].estimate_type == "conditional_probability"


def test_combine_estimates_reliability_weights_and_disagreement():
    # Source 1 (accurate, prob_sd=0.3, link_sd=0.4) vs Source 2 (noisy, prob_sd=1.2, link_sd=1.0)
    # Note: Source 2 gives OR(b, a) in reverse order — symmetry must pool them together!
    src1 = [
        parse_natural_syntax("P(a = True) = 0.2"),
        parse_natural_syntax("P(a = True | b = True) = 0.6"),
        parse_natural_syntax("P(a = True | b = False) = 0.2"),
    ]
    src2 = [
        parse_natural_syntax("P(a = True) = 0.5"),
        parse_natural_syntax("OR(b = True, a = True) = 1.5"),  # disagrees with src1 OR=6.0
        parse_natural_syntax("OR(c = True, d = True) = 3.0"),  # unique link from src2
    ]
    combined = combine_estimates(
        [
            (src1, {"prob_sd": 0.3, "link_sd": 0.4}),
            (src2, {"prob_sd": 1.2, "link_sd": 1.0}),
        ],
        convert_complements=True,
    )
    by_key = {quantity_key(e): e for e in combined}
    assert len(combined) == 3

    # Base rate should stay close to src1 (16:1 precision ratio) and never sharpen below 0.3
    p_a = combined[0]
    assert p_a.estimate_type == "probability"
    assert 0.20 < p_a.probability < 0.24
    assert p_a.sd > 0.3

    # Overlapping OR(a, b): src1 log-OR = ln(6) ≈ 1.792 (w=6.25), src2 log-OR = ln(1.5) ≈ 0.405 (w=1.0)
    or_ab = combined[1]
    assert or_ab.estimate_type == "odds_ratio"
    expected_mu = (6.25 * math.log(6.0) + 1.0 * math.log(1.5)) / 7.25
    assert math.log(or_ab.odds_ratio) == pytest.approx(expected_mu, rel=1e-3)
    # Disagreement widens sd beyond pure inverse-variance 1/sqrt(7.25)=0.371
    assert or_ab.sd > 0.5

    # Unique link from src2 gets src2's calibrated link_sd = 1.0
    or_cd = combined[2]
    assert or_cd.estimate_type == "odds_ratio"
    assert or_cd.odds_ratio == pytest.approx(3.0)
    assert or_cd.sd == pytest.approx(1.0)
