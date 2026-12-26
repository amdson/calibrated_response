"""Synthetic "every prediction market, joined" benchmark for energy models.

Imagine taking every open market on a prediction exchange, treating each as a
variable, and adding a pile of noisy joint statements ("P(A | B) = 0.4") from
an LLM or an analyst.  This module generates worlds of that shape with a known
truth, so a solver can be scored on what matters: how good are the beliefs it
hands back, including about pairs nobody made a statement about?

World
-----
``n`` variables in topics of ~12.  Truth is a Gaussian factor model (two weak
global factors, one factor per topic, idiosyncratic noise).  It is deliberately
NOT in the energy model's family, so no solver gets the answer for free.

* plain yes/no markets, base rates skewed towards NO, many rare;
* date ladders ("by March" / "by June" / "by December"): each rung implies the next;
* multi-candidate events: at most one of 3-5 markets resolves YES;
* numeric quantities seen through 2-4 threshold markets.

Statements
----------
* a price for (almost) every market: truth + logit noise, sd 0.1-0.35;
* structural facts for ladders and multi-candidate events;
* ``joint_per_var * n`` joint statements, 75% within topic: conditionals (one
  or two conditions), correlations and conditional means, logit noise sd 0.5.
  A fraction ``outliers`` are simply wrong, and are not labelled as such.

Scoring
-------
Mean KL(truth || model) in millinats per yes/no question, for: ``marginal``,
``stated`` pairs, ``unstated`` same-topic pairs, same-topic ``triple``
conditionals and ``cross``-topic pairs.  0 is perfect.
"""
from __future__ import annotations

import pickle
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy.special import expit, logit
from scipy.stats import beta as beta_dist, norm

from calibrated_response.models.query import (
    ConditionalExpectationEstimate, ConditionalProbabilityEstimate, CorrelationEstimate,
    EqualityProposition, InequalityProposition, ProbabilityEstimate,
)
from calibrated_response.models.variable import BinaryVariable, ContinuousVariable


@dataclass
class World:
    variables: list
    estimates: list
    topic: np.ndarray                      # topic of each variable
    events: list                           # (variable index, threshold or None)
    ev_topic: np.ndarray
    p1: np.ndarray                         # true P(event)
    p2: np.ndarray                         # true P(event_i and event_j)
    price: np.ndarray                      # noisy price of each event (nan if unpriced)
    queries: dict                          # name -> (target event, [condition events], truth)
    meta: dict = field(default_factory=dict)


_ZG = np.linspace(-5.5, 5.5, 2001)          # grid for the numeric quantities' quantile functions


# --------------------------------------------------------------------------- truth
class _Truth:
    """Factor-model sampler. ``draw`` returns original-unit values, (N, n)."""

    def __init__(self, n, rng, topic_size=12):
        self.kind, self.topic, self.par, self.group = [], [], [], []
        t = 0
        while len(self.kind) < n:
            left = min(topic_size, n - len(self.kind))
            while left > 0:
                u = rng.random()
                if u < 0.13 and left >= 3:
                    k, kd = 3, "ladder"
                elif u < 0.23 and left >= 3:
                    k, kd = int(rng.integers(3, min(5, left) + 1)), "multi"
                elif u < 0.38:
                    k, kd = 1, "number"
                else:
                    k, kd = 1, "plain"
                ids = list(range(len(self.kind), len(self.kind) + k))
                self.group.append((kd, ids))
                self.kind += [kd] * k
                self.topic += [t] * k
                left -= k
            t += 1
        self.n, self.T = n, t
        self.topic = np.array(self.topic)
        # one latent score per group, except candidates who each get their own
        self.A = np.zeros((n, 2)); self.b = np.zeros(n); self.c = np.zeros(n)
        self.num = {}
        for kd, ids in self.group:
            a = rng.normal(0, 0.2, 2); b = rng.choice([-1, 1]) * rng.uniform(0.3, 0.8)
            if kd == "plain":
                p = np.clip(expit(rng.normal(-1.1, 1.7)), 0.005, 0.99)
                self.c[ids] = -norm.ppf(p)
            elif kd == "ladder":
                p = np.sort(np.clip(expit(rng.normal(-1.0, 1.0) + np.cumsum(rng.uniform(0.3, 1.2, 3)) - 1), 0.005, 0.99))
                self.c[ids] = -norm.ppf(p)
            elif kd == "number":
                lo = float(rng.integers(0, 50)); hi = lo + float(rng.integers(10, 200))
                self.num[ids[0]] = (lo, hi, rng.uniform(1.5, 5), rng.uniform(1.5, 5))
            for i in ids:
                self.A[i] = a if kd != "multi" else rng.normal(0, 0.2, 2)
                self.b[i] = b if kd != "multi" else rng.choice([-1, 1]) * rng.uniform(0.2, 0.7)
            if kd == "multi":
                self.c[ids] = rng.normal(0, 0.9, len(ids))
        self.tab = {i: beta_dist.ppf(norm.cdf(_ZG), a, b) for i, (_, _, a, b) in self.num.items()}
        self.resid = np.sqrt(np.maximum(1 - (self.A ** 2).sum(1) - self.b ** 2, 0.05))

    def draw(self, N, rng):
        f = np.float32; g = rng.standard_normal((N, 2), dtype=f); t = rng.standard_normal((N, self.T), dtype=f)
        z = g @ self.A.T.astype(f) + t[:, self.topic] * self.b.astype(f)
        e = rng.standard_normal((N, self.n), dtype=np.float32)
        for kd, ids in self.group:
            if kd == "ladder":
                e[:, ids] = e[:, ids[:1]]          # one event time behind every rung
        z += e * self.resid.astype(np.float32)
        x = (z > self.c).astype(np.float32)
        for kd, ids in self.group:
            if kd == "multi":                      # winner takes all, with an unlisted "other"
                s = np.concatenate([z[:, ids] + self.c[ids].astype(f), rng.standard_normal((N, 1), dtype=f) - f(0.8)], 1)
                x[:, ids] = (s[:, :-1] == s.max(1, keepdims=True))
            elif kd == "number":
                lo, hi, a, b = self.num[ids[0]]
                x[:, ids[0]] = lo + (hi - lo) * np.interp(z[:, ids[0]], _ZG, self.tab[ids[0]])
        return x


def load_world(cache_dir, n=300, seed=0, **kw) -> World:
    """``make_world`` with an on-disk cache (building the truth takes a while)."""
    tag = "_".join(f"{k}{v}" for k, v in sorted(kw.items()))
    f = Path(cache_dir) / f"world_n{n}_s{seed}{'_' + tag if tag else ''}.pkl"
    if not f.exists():
        f.parent.mkdir(parents=True, exist_ok=True); f.write_bytes(pickle.dumps(make_world(n, seed, **kw)))
    return pickle.loads(f.read_bytes())


def event_matrix(x, events):
    return np.stack([x[:, i] > (0.5 if t is None else t) for i, t in events], 1)


# --------------------------------------------------------------------------- world
def make_world(n=300, seed=0, joint_per_var=1.2, outliers=0.07, noise=0.5,
               cross=0.25, n_truth=1_500_000) -> World:
    rng = np.random.default_rng(seed)
    tr = _Truth(n, rng)
    names = [f"{'q' if k == 'number' else 'm'}{i}" for i, k in enumerate(tr.kind)]
    pilot = tr.draw(100_000, rng)

    variables, events = [], []
    for i, k in enumerate(tr.kind):
        if k == "number":
            lo, hi, *_ = tr.num[i]
            variables.append(ContinuousVariable(name=names[i], description=names[i], lower_bound=lo, upper_bound=hi, unit="u"))
            qs = np.sort(rng.choice([0.1, 0.25, 0.4, 0.55, 0.7, 0.85, 0.95], int(rng.integers(2, 5)), replace=False))
            events += [(i, float(np.round(np.quantile(pilot[:, i], q), 1))) for q in qs]
        else:
            variables.append(BinaryVariable(name=names[i], description=names[i])); events.append((i, None))
    nE = len(events); ev_var = np.array([i for i, _ in events]); ev_topic = tr.topic[ev_var]
    ev_of = {v: [e for e in range(nE) if ev_var[e] == v] for v in range(n)}

    # ---- which triples we will ask about, fixed before the truth is computed
    trip = []
    while len(trip) < min(4 * n, 1500):
        a, b, c = rng.choice(np.flatnonzero(ev_topic == ev_topic[rng.integers(nE)]), 3)
        if len({ev_var[a], ev_var[b], ev_var[c]}) == 3:
            trip.append((a, b, c))
    trip = np.array(trip)

    # ---- truth by brute force
    p2 = np.zeros((nE, nE)); t3 = np.zeros(len(trip)); mom = np.zeros((n, n)); m1 = np.zeros(n)
    cm = np.zeros((nE, n)); done = 0
    off = np.array([tr.num[i][0] if i in tr.num else 0. for i in range(n)]); sc = np.array([tr.num[i][1] - tr.num[i][0] if i in tr.num else 1. for i in range(n)])
    while done < n_truth:
        x = tr.draw(100_000, rng); B = event_matrix(x, events).astype(np.float32); done += len(x)
        p2 += B.T @ B; t3 += (B[:, trip[:, 0]] * B[:, trip[:, 1]] * B[:, trip[:, 2]]).sum(0)
        u = ((x - off) / sc).astype(np.float32); mom += u.T @ u; m1 += u.sum(0); cm += B.T @ u
    p2 /= done; t3 /= done; mom /= done; m1 /= done; cm /= done
    p1 = np.diag(p2).copy(); cov = mom - np.outer(m1, m1); corr = cov / np.sqrt(np.outer(np.diag(cov), np.diag(cov)))

    # ---- statements
    def prop(e, val=True):
        i, t = events[e]
        if t is None:
            return EqualityProposition(variable=names[i], value=bool(val))
        return InequalityProposition(variable=names[i], threshold=t, is_lower_bound=bool(val))
    clip = lambda p, lo=0.002: float(np.clip(p, lo, 1 - lo))
    noisy = lambda p, sd: clip(expit(logit(clip(p, 1e-4)) + rng.normal(0, sd)))
    est, price = [], np.full(nE, np.nan)
    for e in range(nE):
        if rng.random() < 0.95:
            sd = float(rng.uniform(0.1, 0.35)); price[e] = noisy(p1[e], sd)
            est.append(ProbabilityEstimate(id=f"price{e}", proposition=prop(e), probability=price[e], sd=sd))
    structural = set()
    for kd, ids in tr.group:
        ev = [ev_of[i][0] for i in ids]
        if kd == "ladder":
            pairs = [(ev[1], ev[0], 0.998), (ev[2], ev[1], 0.998)]
        elif kd == "multi":
            pairs = [(a, b, 0.002) for k, a in enumerate(ev) for b in ev[k + 1:]]
        else:
            pairs = []
        for a, b, p in pairs:
            est.append(ConditionalProbabilityEstimate(id=f"fact{a}_{b}", proposition=prop(a), conditions=[prop(b)], probability=p, sd=0.5))
        structural |= {frozenset((a, b)) for a in ev for b in ev if a != b and len(ids) > 1}
    stated, J, k = set(), int(joint_per_var * n), 0
    while k < J:
        a = int(rng.integers(nE)); same = rng.random() > cross
        pool = np.flatnonzero((ev_topic == ev_topic[a]) == same); pool = pool[ev_var[pool] != ev_var[a]]
        if len(pool) < 2:
            continue
        lift = np.abs(corr[ev_var[a], ev_var[pool]]) + 0.03          # people comment on links that exist
        b, c = (int(v) for v in rng.choice(pool, 2, replace=False, p=lift / lift.sum()))
        if frozenset((a, b)) in structural or ev_var[b] == ev_var[c]:
            continue
        bad = rng.random() < outliers; sd = noise; u = rng.random(); ia, ib = ev_var[a], ev_var[b]
        wrong = lambda p: clip(expit(rng.normal(0, 1.5))) if bad else noisy(p, sd)
        neg = rng.random() < 0.2
        if u < 0.10:
            r = float(np.clip(rng.uniform(-.8, .8) if bad else corr[ia, ib] + rng.normal(0, 0.1), -.95, .95))
            est.append(CorrelationEstimate(id=f"j{k}", variable_a=names[ia], variable_b=names[ib], correlation=r, sd=0.15))
        elif u < 0.20 and ia in tr.num:
            mu = off[ia] + sc[ia] * cm[b, ia] / max(p1[b], 1e-6); w = 0.08 * sc[ia]
            mu = rng.uniform(off[ia], off[ia] + sc[ia]) if bad else mu + rng.normal(0, w)
            est.append(ConditionalExpectationEstimate(id=f"j{k}", variable=names[ia], conditions=[prop(b)],
                                                      expected_value=float(np.clip(mu, off[ia] + .02 * sc[ia], off[ia] + .98 * sc[ia])), sd=float(w)))
        elif u < 0.32:
            x = event_matrix(pilot, [events[a], events[b], events[c]]); m = x[:, 1] & x[:, 2]
            if m.sum() < 200 or frozenset((b, c)) in structural or frozenset((a, c)) in structural:
                continue
            est.append(ConditionalProbabilityEstimate(id=f"j{k}", proposition=prop(a), conditions=[prop(b), prop(c)], probability=wrong(x[m, 0].mean()), sd=sd))
        else:
            p = (p1[a] - p2[a, b]) / max(1 - p1[b], 1e-6) if neg else p2[a, b] / max(p1[b], 1e-6)
            for _ in range(2 if rng.random() < 0.1 else 1):          # sometimes two people comment
                est.append(ConditionalProbabilityEstimate(id=f"j{k}", proposition=prop(a), conditions=[prop(b, not neg)], probability=wrong(p), sd=sd))
        stated.add((a, b)); k += 1

    # ---- held-out questions
    st = np.zeros((nE, nE), bool)
    for a, b in stated:
        st[a, b] = st[b, a] = True
    for s in structural:
        a, b = tuple(s); st[a, b] = st[b, a] = True
    aa, bb = np.nonzero((ev_var[:, None] != ev_var[None]) & (p1[None] > 0.01) & (p1[:, None] > 0.003))
    same = ev_topic[aa] == ev_topic[bb]; un = ~st[aa, bb]
    def pick(m, cnt):
        j = np.flatnonzero(m); j = rng.permutation(j)[:cnt]; return aa[j], bb[j]
    def pairs(a, b): return (a, [b], p2[a, b] / p1[b])
    sa = np.array([s for s in stated if p1[s[1]] > 0.01 and p1[s[0]] > 0.003])
    den = p2[trip[:, 1], trip[:, 2]]; ok = den > 0.005
    q = {"marginal": (np.arange(nE), [], p1), "stated": pairs(sa[:, 0], sa[:, 1]),
         "unstated": pairs(*pick(same & un, 4000)), "triple": (trip[ok, 0], [trip[ok, 1], trip[ok, 2]], t3[ok] / den[ok]),
         "cross": pairs(*pick(~same & un, 4000))}
    return World(variables, est, tr.topic, events, ev_topic, p1, p2, price, q,
                 dict(n=n, seed=seed, n_estimates=len(est), n_events=nE, kinds={k: tr.kind.count(k) for k in set(tr.kind)}))


# --------------------------------------------------------------------------- scoring
def kl(t, p, eps=1e-4):
    t = np.clip(t, 1e-9, 1 - 1e-9); p = np.clip(p, eps, 1 - eps)
    return t * np.log(t / p) + (1 - t) * np.log((1 - t) / (1 - p))


def model_answers(world: World, x: np.ndarray) -> dict:
    """Answer every question by counting in a sample matrix (original units)."""
    B = event_matrix(x, world.events); F = B.astype(np.float32)
    P2 = np.zeros((F.shape[1],) * 2)
    for s in range(0, len(F), 50_000):
        P2 += F[s:s + 50_000].T @ F[s:s + 50_000]
    N = len(F); p1 = np.diag(P2) / N; out = {}
    for name, (a, cond, _) in world.queries.items():
        if not cond:
            out[name] = p1[a]
        elif len(cond) == 1:                                  # +1 pseudo-count at the marginal: no 0/0 on rare conditions
            out[name] = (P2[a, cond[0]] + p1[a]) / (np.diag(P2)[cond[0]] + 1)
        else:
            m = B[:, cond[0]] & B[:, cond[1]]; out[name] = ((m & B[:, a]).sum(0) + p1[a]) / (m.sum(0) + 1)
    return out


def price_answers(world: World) -> dict:
    """Null model: trust prices, ignore every joint statement."""
    p = np.where(np.isnan(world.price), 0.3, world.price)
    return {k: p[a] for k, (a, _, _) in world.queries.items()}


def score(world: World, answers: dict) -> dict:
    return {k: 1e3 * float(kl(world.queries[k][2], v).mean()) for k, v in answers.items()}
