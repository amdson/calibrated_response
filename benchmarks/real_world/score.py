"""Scores for real-world joints.  Everything is in millinats (1000 = one nat); lower is better.

``pairs`` / ``two`` / ``three``: KL from the true P(target | 1, 2, 3 known facts), truth counted in people the
    model never saw.  Conditions are copied from a random person, so they are combinations that happen.
``half``: reveal a random half of someone's facts, predict each of the others; mean log loss per fact.
"""
from __future__ import annotations

import numpy as np

from .elicit import questions, reveals, split


def sig(x):
    return 1 / (1 + np.exp(-np.clip(x, -30, 30)))


def logit(p, eps=1e-3):
    p = np.clip(p, eps, 1 - eps); return np.log(p / (1 - p))


def kl(t, p, eps=1e-3):
    t = np.clip(t, 1e-9, 1 - 1e-9); p = np.clip(p, eps, 1 - eps)
    return 1e3 * (t * np.log(t / p) + (1 - t) * np.log((1 - t) / (1 - p)))


def logloss(x, p, eps=1e-3):
    p = np.clip(p, eps, 1 - eps); return -1e3 * np.where(x == 1, np.log(p), np.log(1 - p))


def table(B, w):
    """(P(i), P(i | j)) from weighted rows with gaps."""
    V = (~np.isnan(B)).astype(float); X = np.nan_to_num(B); W = w[:, None]
    p1 = (X * W).sum(0) / np.maximum((V * W).sum(0), 1e-9); both, base = (X * W).T @ X, (V * W).T @ X
    return p1, both / np.maximum(base, 1e-9)


class Truth:
    """Held-out questions with counted answers, from the scoring half of a survey."""

    def __init__(self, d, per=1200):
        s = split(d); self.d, self.B, self.w = d, d.B[~s], d.w[~s]; self.oracle = table(d.B[s], d.w[s]); self.p1, self.p2 = table(self.B, self.w)
        self.sets = {k: v for k, v in zip(("pairs", "two", "three"), questions(d, per=per, seed=21).values())}
        self.answers = {k: np.array([self.count(*q) for q in v]) for k, v in self.sets.items()}

    def count(self, t, cs):
        m = ~np.isnan(self.B[:, t])
        for i, v in cs:
            m &= self.B[:, i] == v
        return np.average(self.B[m, t], weights=self.w[m])


class Counter:
    """Conditionals counted in a boolean sample matrix (packed bits, so 400k draws are cheap)."""

    def __init__(self, x):
        self.n, self.p = len(x), x.mean(0); self.on, self.off = np.packbits(x, axis=0).T, np.packbits(~x, axis=0).T

    def __call__(self, t, cs, prior=4.):
        m = None
        for i, v in cs:
            b = self.on[i] if v else self.off[i]; m = b if m is None else m & b
        return (np.bitwise_count(m & self.on[t]).sum() + prior * self.p[t]) / (np.bitwise_count(m).sum() + prior)


def reveal(b, W, X, show, reps=8, burn=25, keep=50, seed=0):
    """P(hidden fact | revealed facts) under logit P(x_i | rest) = b_i + W_i x, by Gibbs with the revealed facts held."""
    r = np.random.default_rng(seed); n = X.shape[1]; H = np.repeat(~show, reps, 0); Z = np.where(H, r.random(H.shape) < sig(b)[None], np.repeat(np.nan_to_num(X), reps, 0)).astype(np.float32)
    W = W.astype(np.float32); nb = [np.flatnonzero(W[i]) for i in range(n)]; acc = np.zeros(H.shape, np.float32)
    for s in range(burn + keep):
        for i in range(n):
            p = sig(b[i] + Z[:, nb[i]] @ W[i, nb[i]]); Z[:, i] = np.where(H[:, i], r.random(len(Z)) < p, Z[:, i])
            if s >= burn:
                acc[:, i] += p
    return (acc / keep).reshape(len(X), reps, n).mean(1)


def pairwise_from_people(B, w, C=.1):
    """Ceiling: the best pairwise model learned from thousands of real people (nodewise logistic regressions, averaged)."""
    from joblib import Parallel, delayed
    from sklearn.linear_model import LogisticRegression
    p, _ = table(B, w); X = np.where(np.isnan(B), p, B); n = X.shape[1]
    def one(i):
        o = np.arange(n) != i; m = ~np.isnan(B[:, i]); f = LogisticRegression(C=C, max_iter=300).fit(X[m][:, o], B[m, i], sample_weight=w[m]); return f.coef_[0], f.intercept_[0]
    W, b = np.zeros((n, n)), np.zeros(n)
    for i, (c, a) in enumerate(Parallel(4)(delayed(one)(i) for i in range(n))):
        W[i, np.arange(n) != i] = c; b[i] = a
    S = (W + W.T) / 2; return b + (W - S) @ p, S           # keep each fact's average after symmetrising


def boot(diff, seed=0):
    """Mean and its standard error over rows (people or days)."""
    diff = np.asarray(diff); return diff.mean(), diff.std(ddof=1) / np.sqrt(len(diff))
