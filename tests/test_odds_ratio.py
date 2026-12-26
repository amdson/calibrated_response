"""The OR(a, b) statement: grammar, bookkeeping, and the flow solver."""
import numpy as np
import pytest

from calibrated_response.generation.protocol import collapse_repeats, quantity_key
from calibrated_response.maxent_sampler.constraint_terms import build_term
from calibrated_response.maxent_sampler.distribution_builder import DistributionBuilder
from calibrated_response.models.natural_response import parse_natural_syntax as parse
from calibrated_response.models.variable import BinaryVariable, ContinuousVariable


@pytest.mark.parametrize("text,value,relation,sd", [
    ("OR(a, b) = 5 ~ 0.5", 5, "eq", .5), ("OR(a = True,b=False) = 1/5", .2, "eq", None), ("OR(a, oil > 90) > 1", 1, "ge", None),
    ("OR( a , b | c, x < 3 ) <= 2.5 ~ 1", 2.5, "le", 1.)])
def test_parse_and_round_trip(text, value, relation, sd):
    e = parse(text); assert e.estimate_type == "odds_ratio" and e.odds_ratio == pytest.approx(value) and e.relation == relation and e.sd == sd
    again = parse(e.to_query_estimate()); assert quantity_key(again) == quantity_key(e) and again.odds_ratio == pytest.approx(value)


@pytest.mark.parametrize("bad", ["OR(a, b) = 0", "OR(a, b) = -2", "OR(a) = 3", "OR(a, b) = 3 @ 5"])
def test_nonsense_is_rejected(bad):
    with pytest.raises(ValueError):
        parse(bad)


def test_order_does_not_matter_and_repeats_collapse():
    es = [parse("OR(a, b) = 2"), parse("OR(b, a) = 8"), parse("OR(a, b | c) = 3")]
    assert quantity_key(es[0]) == quantity_key(es[1]) != quantity_key(es[2])
    out = collapse_repeats(es); assert len(out) == 2 and out[0].odds_ratio == pytest.approx(4) and out[0].sd == pytest.approx(np.log(2))


def test_an_emptied_event_does_not_satisfy_a_link():
    """Small batches once drove P(b) to 0, because the penalty rewarded rare cells."""
    r = np.random.default_rng(0); t = np.log(6); term = build_term(("log_or", lambda x: x[:, 0], lambda x: x[:, 1], t, 1.))
    pts = np.array([[1, 1], [1, 0], [0, 1], [0, 0]], np.float32); score = lambda c: np.mean([float(term.score(pts[r.choice(4, 300, p=c)])) for _ in range(100)])
    assert score([.116, .184, .084, .616]) < .2 < .5 < score([0, .3, 0, .7])


def _fit(lines, extra=()):
    V = [BinaryVariable(name=c, description=c) for c in "abc"] + list(extra)
    b = DistributionBuilder(V, [parse(s) for s in lines]); assert not b.skipped, b.skipped
    b.fit(steps=1500, lr=3e-3, n_samples=2048, seed=0); return {r["estimate"]: r for r in b.constraint_report(n_samples=60_000)}


def test_flow_solver_fits_odds_ratios():
    X = ContinuousVariable(name="x", description="x", lower_bound=0., upper_bound=100., unit="u")
    rep = _fit(["P(a = True) = 0.3 ~ 0.1", "P(b = True) = 0.2 ~ 0.1", "P(c = True) = 0.5 ~ 0.1", "OR(a, b) = 6 ~ 0.15", "OR(b, c) = 1/4 ~ 0.15", "OR(a, x > 60) > 3 ~ 0.15"], [X])
    for k, r in rep.items():
        if k.startswith("log OR"):
            assert abs(r["error_rel"]) < .35, (k, r)
        elif k.startswith("P("):
            assert abs(r["error"]) < .03, (k, r)
