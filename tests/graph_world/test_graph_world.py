"""The benchmark's own arithmetic: does the truth match the rows, and does the exact solver solve?"""
import numpy as np
import pytest

from benchmarks.graph_world import engines, world as gw


@pytest.fixture(scope="module")
def small():
    old = gw.TRUTH_ROWS; gw.TRUTH_ROWS = 400_000
    try:
        yield gw.make_world("small", 3, n_questions=30)
    finally:
        gw.TRUTH_ROWS = old


@pytest.fixture(scope="module")
def mixed():
    old = gw.TRUTH_ROWS; gw.TRUTH_ROWS = 200_000
    try:
        yield gw.make_world("medium", 3, n_questions=20, topics=2, max_per_var=6)
    finally:
        gw.TRUTH_ROWS = old


def rows(w, n=300_000):
    return w.graph.columns(n, np.random.default_rng(99)).T


def test_fresh_rows_score_near_zero(small, mixed):
    for w in (small, mixed):
        s = w.score(w.answer(rows(w)))
        assert s["target"] < 1 and s["level"] < .1 and s["unstated"] < 2 and s["broken_logic"] == 0


def test_true_statements_are_true(mixed):
    """Every statement written with no noise holds in fresh rows."""
    est, _ = mixed.statements(per_var=6, noise=0.); x = rows(mixed); pos = {n: i for i, n in enumerate(mixed.names)}; checked = set()

    def holds(p):
        v = x[:, pos[p.variable]]
        return v == p.value if p.proposition_type == "equality" else (v > p.threshold) == p.is_lower_bound
    for e in est:
        if e.id.startswith("logic"):
            continue
        m = np.ones(len(x), bool)
        for c in getattr(e, "conditions", None) or []:
            m &= holds(c)
        if m.sum() < 3000:
            continue
        checked.add(e.estimate_type)
        if e.estimate_type == "conditional_expectation":
            v = x[m, pos[e.variable]]; assert abs(v.mean() - e.expected_value) < 6 * v.std() / m.sum() ** .5 + .1
        else:
            assert abs(holds(e.proposition)[m].mean() - e.probability) < 6 * .5 / m.sum() ** .5 + .002, e.id
    assert checked == {"probability", "conditional_probability", "conditional_expectation"}


def test_more_statements_only_adds(small):
    few, many = (small.statements(p, noise=.25)[0] for p in (1, 4)); key = lambda e: e.model_dump_json()
    assert set(map(key, few)) < set(map(key, many))


def test_noise_has_the_stated_size(small):
    a, b = (small.statements(16, noise=s, form="given")[0] for s in (0., .8)); d = [gw.logit(y.probability) - gw.logit(x.probability) for x, y in zip(a, b) if x.id.startswith("link") and .01 < y.probability < .99]
    assert .55 < np.std(d) < 1.05


@pytest.mark.parametrize("form", ["mix", "or"])
def test_exact_solver_reaches_the_optimum(small, form):
    est, _ = small.statements(per_var=2, noise=.25, form=form); r = engines.exact(small, est)
    assert abs(r["w"].sum() - 1) < 1e-9 and r["gap"] < .01                        # two different starts agree
    assert engines.exact(small, est, iters=15)["objective"] > r["objective"] - 1e-6


def test_true_statements_beat_ignoring_links(small):
    est, st = small.statements(per_var=6, noise=0.); f = engines.exact(small, est); n = engines.levels(small, est)
    assert small.score(small.answer(f["x"], f["w"]), st)["target"] < .3 * small.score(small.answer(n["x"]), st)["target"]
