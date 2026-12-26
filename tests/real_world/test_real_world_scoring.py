"""The scoring code behind benchmarks/real_world, against exact enumeration."""
import itertools

import numpy as np

from benchmarks.real_world.engines import estimates, impossible, pairwise, repair
from benchmarks.real_world.score import Counter, reveal, sig
from calibrated_response.maxent_gibbs import fit


def _exact(b, W):
    S = np.array(list(itertools.product([0, 1], repeat=len(b))), float); e = S @ b + .5 * np.einsum("si,ij,sj->s", S, W, S); p = np.exp(e - e.max()); return S, p / p.sum()


def _model(n=7, seed=0):
    r = np.random.default_rng(seed); W = np.triu(r.normal(0, 1, (n, n)) * (r.random((n, n)) < .6), 1); return r.normal(0, 1, n), W + W.T


def test_reveal_matches_exact_conditionals():
    b, W = _model(); S, p = _exact(b, W); r = np.random.default_rng(1); X = S[r.choice(len(S), 6, p=p)]; show = r.random(X.shape) < .5
    got = reveal(b, W, X, show, reps=600, burn=30, keep=100)
    for x, s, g in zip(X, show, got):
        m = (S[:, s] == x[s]).all(1); want = (p[m, None] * S[m]).sum(0) / p[m].sum()
        np.testing.assert_allclose(g[~s], want[~s], atol=.015)


def test_counter_matches_brute_force():
    x = np.random.default_rng(2).random((5003, 5)) < [.2, .5, .7, .4, .6]; c = Counter(x); m = x[:, 1] & ~x[:, 3] & x[:, 4]
    assert abs(c(0, [(1, 1), (3, 0), (4, 1)], prior=0) - x[m, 0].mean()) < 1e-12


def test_pairwise_energy_reproduces_the_fit():
    names = list("abcd"); prices = dict(a=.3, b=.5, c=.2, d=.6); links = [("a", "b", .5), ("c", "a", .5), ("d", "c", .2)]
    f = fit(*estimates(names, prices, links), chains=4096, rounds=60, outliers=0, link_prior=False); S, p = _exact(*pairwise(f, 4)); x = f.sample(200_000) > .5
    np.testing.assert_allclose(x.mean(0), p @ S, atol=.01); np.testing.assert_allclose((x.T.astype(float) @ x) / len(x), S.T @ (p[:, None] * S), atol=.01)


def test_impossible_links_are_read_the_other_way_round():
    prices = {"smoker": .17, "ever": .43, "rare": .02}
    assert impossible(prices, "smoker", "ever", .99) and not impossible(prices, "ever", "smoker", .99)
    assert repair(prices, [("smoker", "ever", .99), ("ever", "smoker", .9)]) == [("ever", "smoker", .99), ("ever", "smoker", .9)]
    assert repair({"a": .1, "b": .1}, [("a", "b", .5)]) == [("a", "b", .5)]
