"""maxent_gibbs against exact enumeration on problems small enough to enumerate."""
from __future__ import annotations

import itertools

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.optimize import minimize

from calibrated_response.maxent_gibbs import compile_problem, fit
from calibrated_response.maxent_gibbs.compile import PHI
from calibrated_response.maxent_gibbs.sampler import Gibbs
from calibrated_response.models.natural_response import parse_natural_syntax
from calibrated_response.models.variable import BinaryVariable, ContinuousVariable

PLAIN = dict(outliers=0, link_prior=False)               # the bare "penalty - entropy" objective


def yes_no(names):
    return [BinaryVariable(name=c, description=c) for c in names]


def number(name):
    return ContinuousVariable(name=name, description=name, lower_bound=0., upper_bound=100., unit="u")


def say(*lines):
    return [parse_natural_syntax(s) for s in lines]


def p(a, v, sd=.2):
    return f"P({a} = True) = {v} ~ {sd}"


def q(a, b, v, sd=.5):
    return f"P({a} = True | {b} = True) = {v} ~ {sd}"


def enumerate_moments(prob):
    """-> function theta -> exact moments, and the exact objective (float64)."""
    st = np.array(list(itertools.product(*[range(len(b)) for b in prob.log_base])))
    base = jnp.array(sum(b[st[:, i]] for i, b in enumerate(prob.log_base)))
    H = jnp.array(np.stack([np.prod([t[st[:, v]] for v, t in s], 0) for s in prob.stats]))

    def loss(th):
        e = base - th @ H; m = H @ jax.nn.softmax(e); x = jnp.append(m, 0.)
        return sum(PHI[k](x[jnp.array(i)], jnp.array(a)) for k, i, a in zip(prob.kinds, prob.idx, prob.par)) - th @ m - jax.nn.logsumexp(e)
    return (lambda th: np.asarray(H @ jax.nn.softmax(base - jnp.array(th) @ H))), jax.jit(jax.value_and_grad(loss))


CASES = {
    "rare": (yes_no("ab"), say(p("a", .05), p("b", .02), q("a", "b", .6))),
    "ladder": (yes_no("abc"), say(p("a", .1), p("b", .3), p("c", .6), q("b", "a", .998), q("c", "b", .998))),
    "race": (yes_no("abcd"), say(p("a", .5), p("b", .3), p("c", .15), p("d", .02), *[q(a, b, .002) for a, b in itertools.combinations("abcd", 2)])),
    "mean": (yes_no("a") + [number("x")], say(p("a", .1), "E[x | a = True] = 70 ~ 8", "P(x > 40) = 0.5 ~ 0.2")),
    "corr": (yes_no("a") + [number("x")], say(p("a", .3), "E[x] = 40 ~ 5", "Corr(a, x) = 0.4 ~ 0.1")),
}


CASES |= {
    "odds": (yes_no("ab"), say(p("a", .1), p("b", .3), "OR(a, b) = 10 ~ 0.3")),
    "odds, rare": (yes_no("ab"), say(p("a", .02), p("b", .05), "OR(a, b) = 20 ~ 0.3")),
    "odds, unpriced": (yes_no("ab"), say(p("a", .1), "OR(a, b) = 1/8 ~ 0.3")),
    "odds, loop": (yes_no("abc"), say(p("a", .2), p("b", .4), p("c", .6), "OR(a, b) = 6 ~ 0.3", "OR(b, c) = 5 ~ 0.3", "OR(a, c) < 0.5 ~ 0.3", "OR(a, b) > 1")),
    "odds, given": (yes_no("abc"), say(p("a", .4), p("b", .3), p("c", .25), "OR(a, b | c) = 9 ~ 0.3", q("a", "c", .6))),
    "odds, threshold": (yes_no("a") + [number("x")], say(p("a", .3), "E[x] = 40 ~ 5", "OR(a, x > 60) = 7 ~ 0.3")),
}


@pytest.mark.parametrize("name", CASES)
def test_matches_exact_optimum(name):
    V, E = CASES[name]; f = fit(V, E, **PLAIN, hold_rates=False)
    with jax.enable_x64(True):
        moments, vg = enumerate_moments(compile_problem(V, E))
        best = minimize(lambda t: tuple(np.asarray(v, float) for v in vg(jnp.array(t))), np.zeros(len(f.problem.stats)), jac=True,
                        method="L-BFGS-B", options=dict(maxiter=3000, maxfun=4000, ftol=1e-14, gtol=1e-8))
        want, got = moments(best.x), moments(f.theta)
    assert not f.problem.skipped
    # correlations converge more slowly than everything else: about .007 off at default settings
    np.testing.assert_allclose(got, want, atol=.012 if name == "corr" else .003)


def test_sampler_matches_enumeration_from_opposite_starts():
    V, E = CASES["ladder"]; prob = compile_problem(V, E); g = Gibbs(prob)
    theta = np.random.default_rng(0).normal(0, 1.5, len(prob.stats))
    with jax.enable_x64(True):
        want = enumerate_moments(prob)[0](theta)
    for start in (.001, .999):
        state = g.init(8192, jax.random.PRNGKey(1), np.full(prob.n, start)); state, _ = g.run(theta, state, 20); state, m = g.run(theta, state, 40)
        np.testing.assert_allclose(m, want, atol=.006); np.testing.assert_allclose(g.means(state), want, atol=.03)


def test_merged_blocks_and_single_variable_updates_agree():
    V, E = CASES["race"]; prob = compile_problem(V, E); theta = np.random.default_rng(2).normal(0, 1, len(prob.stats)); out = []
    for groups in (None, [[i] for i in range(prob.n)]):
        g = Gibbs(prob, groups); state = g.init(8192, jax.random.PRNGKey(0)); state, _ = g.run(theta, state, 40); out.append(g.run(theta, state, 60)[1])
    np.testing.assert_allclose(out[0], out[1], atol=.006)


def test_samples_are_in_original_units():
    V, E = CASES["mean"]; x = fit(V, E, **PLAIN).sample(40_000)
    assert x.shape == (40_000, 2) and set(np.unique(x[:, 0])) == {0., 1.} and 0 <= x[:, 1].min() and x[:, 1].max() <= 100
    assert abs((x[:, 1] > 40).mean() - .5) < .03
    assert abs(x[x[:, 0] == 1, 1].mean() - 70) < 6


def test_contradictory_duplicates_settle_between_the_two():
    f = fit(yes_no("ab"), say(p("a", .5), p("b", .4), q("a", "b", .9), q("a", "b", .2)), **PLAIN); x = f.sample(40_000)
    assert .4 < x[x[:, 1] == 1, 0].mean() < .75
    assert np.abs(f.theta).max() < 30


def test_wrong_statement_is_doubted_and_good_ones_are_not():
    good = [p("a", .6, .1), p("b", .5, .1), p("c", .5, .1), q("a", "b", .85, .3), q("b", "c", .85, .3)]
    E = say(*good, q("a", "b", .85, .3), "P(a = True | b = True) = 0.02 ~ 0.3"); f = fit(yes_no("abc"), E); cred = f.credence
    assert cred[-1] < .3 and min(cred[:-1]) > .6
    x = f.sample(40_000); assert x[x[:, 1] == 1, 0].mean() > .65


def test_unpriced_event_borrows_a_weak_price():
    V, E = yes_no("ab"), say(p("b", .12), "P(a = True | b = False) = 0.06 ~ 0.3"); x = fit(V, E).sample(40_000); y = fit(V, E, **PLAIN).sample(40_000)
    assert x[x[:, 1] == 1, 0].mean() < .3 < y[y[:, 1] == 1, 0].mean()      # without it, "a given b" stays at a coin flip


def test_unsupported_statements_are_reported_not_dropped_silently():
    V = yes_no("a") + [number("x")]; prob = compile_problem(V, say(p("a", .3), "P(zzz = True) = 0.4 ~ 0.2"))
    assert len(prob.skipped) == 1 and len(prob.kinds) == 1
    f = fit(V, say("P(zzz = True) = 0.4 ~ 0.2", p("a", .3)), rounds=5); assert np.isnan(f.credence[0]) and f.credence[1] == 1


def exact(f, names):
    """P(name) and the log odds ratio of each pair, by enumeration of a fitted yes/no model."""
    st = np.array(list(itertools.product([0, 1], repeat=len(names)))); H = np.stack([np.prod([t[st[:, v]] for v, t in s], 0) for s in f.problem.stats])
    e = -np.asarray(f.theta, float) @ H; w = np.exp(e - e.max()); w /= w.sum()

    def lor(i, j, given=None):
        m = w * (st[:, given] if given is not None else 1); c = [m[(st[:, i] == u) & (st[:, j] == v)].sum() for u, v in ((1, 1), (0, 0), (1, 0), (0, 1))]
        return np.log(c[0] * c[1] / c[2] / c[3])
    return w @ st, lor


def test_odds_ratios_leave_the_base_rates_alone():
    names = "abcd"; prices = [p("a", .1), p("b", .3), p("c", .03), p("d", .6)]
    links = ["OR(a, b) = 10 ~ 0.2", "OR(a, c) = 20 ~ 0.2", "OR(b, d) = 1/6 ~ 0.2", "OR(c, d) = 4 ~ 0.2"]
    alone, _ = exact(fit(yes_no(names), say(*prices), **PLAIN), names); rates, lor = exact(fit(yes_no(names), say(*prices, *links), **PLAIN), names)
    np.testing.assert_allclose(rates, alone, atol=.004)
    np.testing.assert_allclose([lor(0, 1), lor(0, 2), lor(1, 3), lor(2, 3)], np.log([10, 20, 1 / 6, 4]), atol=.3)      # pulled a little towards 0


def test_plain_objective_drags_weakly_known_rates_and_holding_them_does_not():
    prices = [p("a", .1, 1.5), p("b", .3, 1.5)]; got = {}
    for hold in (True, False):
        alone, _ = exact(fit(yes_no("ab"), say(*prices), **PLAIN), "ab"); got[hold] = np.abs(exact(fit(yes_no("ab"), say(*prices, "OR(a, b) = 30 ~ 0.2"), **PLAIN, hold_rates=hold), "ab")[0] - alone).max()
    assert got[True] < .006 < .015 < got[False]


def test_odds_ratio_reaches_a_firm_target_in_either_order():
    for s in ("OR(a, b) = 5 ~ 0.02", "OR(b, a) = 5 ~ 0.02", "OR(a = False, b) = 0.2 ~ 0.02"):
        rates, lor = exact(fit(yes_no("ab"), say(p("a", .3), p("b", .2), s), **PLAIN), "ab"); assert abs(np.exp(lor(0, 1)) - 5) < .15


def test_conditional_odds_ratio_applies_only_given_its_condition():
    _, lor = exact(fit(yes_no("abc"), say(p("a", .4), p("b", .3), p("c", .4), "OR(a, b | c) = 9 ~ 0.05"), **PLAIN), "abc")
    assert abs(lor(0, 1, given=2) - np.log(9)) < .1


def test_repeated_and_contradictory_odds_ratios_settle():
    _, lor = exact(fit(yes_no("ab"), say(p("a", .3), p("b", .4), *["OR(a, b) = 8 ~ 0.3"] * 5, "OR(a, b) = 0.5 ~ 0.3"), **PLAIN), "ab")
    assert np.log(3) < lor(0, 1) < np.log(6)                 # precision-weighted average of the logs is about 5
