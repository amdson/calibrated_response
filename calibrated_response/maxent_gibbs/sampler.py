"""Blocked Gibbs over product-form energies, vectorised by graph colouring."""
from __future__ import annotations

import itertools

import jax
import jax.numpy as jnp
import networkx as nx
import numpy as np


SWEEPS = 2                                   # sweeps per compiled call


def tight_groups(prob, max_states: int = 48, near: float = 0.03):
    """Variables that nearly determine each other are updated jointly.

    One-at-a-time updates crawl through "A implies B" or "only one of these can
    win"; merging such variables into one block removes the problem.
    """
    size = [len(b) for b in prob.log_base]; root = list(range(prob.n)); total = size[:]

    def find(i):
        while root[i] != i:
            i = root[i]
        return i
    links = []
    for kind, idx, par in zip(prob.kinds, prob.idx, prob.par):
        if kind in ("cond_prob", "cond_prob_ineq") and min(par[0], 1 - par[0]) <= near:
            vs = [i for i, _ in prob.stats[idx[0]]]
            links += [(min(par[0], 1 - par[0]), a, b) for a, b in itertools.combinations(vs, 2)]
        elif kind == "corr" and abs(par[0]) > 0.8:
            links.append((1 - abs(par[0]), prob.stats[idx[0]][0][0], prob.stats[idx[1]][0][0]))
        elif kind.startswith("odds") and abs(par[0]) > 3.5:                        # log of about 33
            links += [(np.exp(-abs(par[0])), a, b) for a, b in itertools.combinations([i for i, _ in prob.stats[idx[0]]], 2)]
    for _, a, b in sorted(links):
        a, b = find(a), find(b)
        if a != b and total[a] * total[b] <= max_states:
            root[b] = a; total[a] *= total[b]
    out = {}
    for i in range(prob.n):
        out.setdefault(find(i), []).append(i)
    return list(out.values())


class Gibbs:
    """Compiled sampler.  State is ``(X, F, key)``: block states and cached factor values."""

    def __init__(self, prob, groups=None):
        self.prob = prob; self.groups = groups or tight_groups(prob); K = self.K = len(prob.stats)
        self.block_of = {v: (c, j) for c, g in enumerate(self.groups) for j, v in enumerate(g)}
        self.states = [np.array(list(itertools.product(*[range(len(prob.log_base[v])) for v in g])), np.int32) for g in self.groups]
        base = [sum(prob.log_base[v][st[:, j]] for j, v in enumerate(g)) for g, st in zip(self.groups, self.states)]

        # incidences: one row per (statistic, block) with the statistic's factor tabulated over block states
        inc, of_stat = [], [[] for _ in range(K)]
        for k, fac in enumerate(prob.stats):
            by = {}
            for v, tab in fac:
                c, j = self.block_of[v]; t = tab[self.states[c][:, j]]; by[c] = by[c] * t if c in by else t
            for c, t in by.items():
                of_stat[k].append(len(inc)); inc.append((k, c, t))
        P = self.P = len(inc); self.arity = np.array([len(o) for o in of_stat]); A = max(self.arity)
        self.of_stat = jnp.array([o + [P + 1] * (A - len(o)) for o in of_stat])        # row P+1 is all ones

        G = nx.Graph(); G.add_nodes_from(range(len(self.groups)))
        for o in of_stat:
            G.add_edges_from(itertools.combinations([inc[e][1] for e in o], 2))
        self.graph = G; colour = nx.greedy_color(G, strategy="DSATUR")
        per = [[] for _ in self.groups]
        for e, (k, c, t) in enumerate(inc):
            per[c].append(e)
        up = lambda x, g: next(s for s in g if s >= x)
        classes = {}
        for c in range(len(self.groups)):
            S, D = len(base[c]), max(len(per[c]), 1)
            classes.setdefault((colour[c], 2 if S == 2 else up(S, (8, 16, 32, 64, 128, 1024)), up(D, (4, 12, 36, 108, 324, 4096))), []).append(c)
        self.blocks = []
        for (_, _, _), cs in sorted(classes.items()):
            S = max(len(base[c]) for c in cs); D = max(max(len(per[c]) for c in cs), 1); M = len(cs)
            tab = np.zeros((M, D, S), np.float32); rows = np.full((M, D), P); sib = np.full((M, D, max(A - 1, 1)), P + 1); st = np.full((M, D), K); b = np.full((M, S), -1e9, np.float32)
            for m, c in enumerate(cs):
                b[m, :len(base[c])] = base[c]
                for d, e in enumerate(per[c]):
                    k, _, t = inc[e]; tab[m, d, :len(t)] = t; rows[m, d] = e; st[m, d] = k
                    o = [x for x in of_stat[k] if x != e]; sib[m, d, :len(o)] = o
            self.blocks.append(dict(tab=jnp.array(tab), rows=jnp.array(rows), sib=jnp.array(sib), st=jnp.array(st), base=jnp.array(b), cs=jnp.array(cs)))
        self._means = jax.jit(lambda F: self.features(F).mean(1)); self._run, self._cov, self._decode = jax.jit(self._run_impl), jax.jit(self._cov_impl), jax.jit(self._decode_impl); self.inc = inc

        # tables for turning block states back into values
        n = prob.n; big = max(len(s) for s in self.states); cells = max(len(b) for b in prob.log_base)
        cell, left, width = np.zeros((n, big), np.int32), np.zeros((n, cells), np.float32), np.zeros((n, cells), np.float32)
        for v, (c, j) in self.block_of.items():
            cell[v, :len(self.states[c])] = self.states[c][:, j]; e = prob.edges[v]
            e, w = (np.array([0., 1.]), np.zeros(2)) if e is None else (e[:-1], np.diff(e))
            left[v, :len(e)] = prob.lower[v] + prob.span[v] * e; width[v, :len(e)] = prob.span[v] * w
        self.home = jnp.array([self.block_of[v][0] for v in range(n)]); self.cell, self.left, self.width = jnp.array(cell), jnp.array(left), jnp.array(width)

    # ----------------------------------------------------------------- state
    def init(self, chains, key, p_on=None):
        """Independent starting states, from ``p_on[var]`` for binaries (else the prior)."""
        rng = np.random.default_rng(int(jax.random.randint(key, (), 0, 2 ** 31 - 1))); X = np.zeros((len(self.groups), chains), np.int32)
        for c, (g, st) in enumerate(zip(self.groups, self.states)):
            lp = np.zeros(len(st))
            for j, v in enumerate(g):
                b = self.prob.log_base[v]
                if p_on is not None and len(b) == 2 and self.prob.is_binary[v]:
                    b = np.log([1 - p_on[v], p_on[v]])
                lp += b[st[:, j]]
            p = np.exp(lp - lp.max()); X[c] = rng.choice(len(st), chains, p=p / p.sum())
        F = np.ones((self.P + 2, chains), np.float32)
        for e, (_, c, t) in enumerate(self.inc):
            F[e] = t[X[c]]
        return jnp.array(X), jnp.array(F), key

    # ----------------------------------------------------------------- moves
    def _sweep(self, blocks, theta, X, F, key):
        rb = jnp.zeros(self.K + 1)
        for B, k in zip(blocks, jax.random.split(key, len(blocks))):
            rest = F[B["sib"][..., 0]]
            for a in range(1, B["sib"].shape[-1]):
                rest = rest * F[B["sib"][..., a]]
            w = rest * theta[B["st"]][..., None]; tab, S = B["tab"], B["tab"].shape[-1]; u = jax.random.uniform(k, (tab.shape[0], X.shape[1]))
            if S == 2:
                lo = (B["base"][:, 1] - B["base"][:, 0])[:, None] - jnp.einsum("md,mdn->mn", tab[..., 1] - tab[..., 0], w)
                p = jax.nn.sigmoid(lo); s = (u < p).astype(jnp.int32)
                m1 = (rest * p[:, None]).mean(-1); m0 = rest.mean(-1); r = tab[..., 0] * (m0 - m1) + tab[..., 1] * m1
                new = jnp.where(s[:, None] == 1, tab[..., 1:], tab[..., :1])
            else:
                p = jax.nn.softmax(B["base"][..., None] - jnp.einsum("mds,mdn->msn", tab, w), axis=1)
                s = jnp.minimum((jnp.cumsum(p, 1) < u[:, None]).sum(1), S - 1)
                r = jnp.einsum("mds,mds->md", tab, jnp.einsum("mdn,msn->mds", rest, p)) / X.shape[1]
                new = jnp.take_along_axis(tab, jnp.broadcast_to(s[:, None], (s.shape[0], tab.shape[1], s.shape[1])), axis=2)
            F = F.at[B["rows"]].set(new); X = X.at[B["cs"]].set(s); rb = rb.at[B["st"]].add(r)
        return X, F, rb[:-1]

    def features(self, F):
        """(K, chains) values of every statistic."""
        H = F[self.of_stat[:, 0]]
        for a in range(1, self.of_stat.shape[1]):
            H = H * F[self.of_stat[:, a]]
        return H

    def _run_impl(self, blocks, theta, state):
        X, F, key = state; key, k = jax.random.split(key); rb = jnp.zeros(self.K)
        for q in jax.random.split(k, SWEEPS):
            X, F, r = self._sweep(blocks, theta, X, F, q); rb = rb + r / SWEEPS
        return (X, F, key), rb / jnp.asarray(self.arity, jnp.float32)

    def run(self, theta, state, sweeps=SWEEPS):
        """Advance the chains.  -> state, moments of every statistic (averages of exact conditional expectations)."""
        th = jnp.append(jnp.asarray(theta, jnp.float32), 0.); n = max(sweeps // SWEEPS, 1); m = 0.
        for _ in range(n):
            state, r = self._run(self.blocks, th, state); m = m + r / n
        return state, np.asarray(m, float)

    def means(self, state):
        """Moments of every statistic over the current chains: noisier than ``run``'s, but mutually consistent."""
        return np.asarray(self._means(state[1]), float)

    def covariance(self, state):
        return np.asarray(self._cov(state[1]), float)

    def _cov_impl(self, F):
        H = self.features(F); H = H - H.mean(1, keepdims=True)                 # centre first: keeps it PSD in float32
        return H @ H.T / H.shape[1]

    def _decode_impl(self, X, key):
        s = self.cell[jnp.arange(self.prob.n)[:, None], X[self.home]]; pick = lambda a: jnp.take_along_axis(a, s, axis=1)
        return (pick(self.left) + pick(self.width) * jax.random.uniform(key, s.shape)).T

    def decode(self, state, key):
        """(chains, n) values in original units, uniform within a grid cell."""
        return np.asarray(self._decode(state[0], key))
