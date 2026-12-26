"""Worlds with a known truth: a random computational graph over random numbers.

A row starts as independent random numbers, one per node.  Then, a fixed number
of times, one node is replaced by a mix of itself and a random function of two
others.  The last version of each node is read out as yes/no facts and numbers;
earlier versions and a few shared drivers stay hidden.  Rows are independent, so
the truth of any statement is a count over as many rows as we care to draw.

    w = make_world("medium", seed=0)
    estimates = w.statements(per_var=2, noise=.25)     # what a solver is told
    w.score(w.answer(samples), ...)                    # see run.py
"""
from __future__ import annotations

import os
import pickle
from dataclasses import dataclass, field, replace

import numpy as np

from calibrated_response.models.query import (
    ConditionalExpectationEstimate, ConditionalProbabilityEstimate, EqualityProposition, InequalityProposition, OddsRatioEstimate, ProbabilityEstimate,
)
from calibrated_response.models.variable import BinaryVariable, ContinuousVariable

CACHE = os.path.join(os.path.dirname(os.path.dirname(__file__)), "results", "graph_world_cache")
TRUTH_ROWS, PILOT_ROWS, CHUNK = 2_000_000, 200_000, 50_000


@dataclass(frozen=True)
class Shape:
    topics: int = 5
    size: int = 12                 # variables per topic
    updates: float = 4.            # rewrites per node: sets how strongly things are linked
    inside: float = .95            # share of (non-driver) inputs taken from the node's own topic
    shared: float = .1             # share of inputs taken from the hidden shared drivers
    odd: float = .2                # share of switches and products among the functions
    rare: bool = True              # most facts unlikely (else base rates uniform on 5-95%)
    logic: bool = True             # date ladders, single-winner groups
    numbers: bool = True           # some variables are numbers, seen through cutoffs


SHAPES = {
    "loose": Shape(updates=1.5),
    "medium": Shape(),
    "tight": Shape(updates=8.),
    "survey": Shape(topics=1, size=60, updates=9., inside=1., shared=0., odd=.57, rare=False, logic=False, numbers=False),
    "small": Shape(topics=1, numbers=False),                                    # 12 yes/no facts: exact maxent is possible
}

SMOOTH = [lambda a, b: a + b, lambda a, b: np.tanh(2 * a) + .5 * b, lambda a, b: np.maximum(a, b)]
ODD = [lambda a, b: a * b, lambda a, b: np.abs(a) - b, lambda a, b: (a > .5) * (1 + b), lambda a, b: np.where(b > 0, a, -.3 * a)]
DRIVERS = 3


def logit(p):
    return np.log(p) - np.log1p(-p)


def expit(x):
    return 1 / (1 + np.exp(-x))


class Graph:
    """The program itself.  Every constant is frozen at construction, so all rows come from one distribution."""

    def __init__(self, shape: Shape, rng):
        # ---- what each topic contains
        self.groups, topic = [], []                                             # (kind, nodes, variables, topic)
        n_var = 0
        for t in range(shape.topics):
            left = shape.size
            while left:
                u = rng.random(); kind, nodes, width = "plain", 1, 1
                if shape.logic and u < .12 and left >= 3:
                    kind, width = "ladder", 3                                   # one hidden time, three deadlines
                elif shape.logic and u < .20 and left >= 3:
                    kind = "winner"; nodes = width = int(rng.integers(3, min(5, left) + 1))
                elif shape.numbers and u > .85:
                    kind = "number"
                ids = list(range(len(topic), len(topic) + nodes)); topic += [t] * nodes
                self.groups.append((kind, ids, list(range(n_var, n_var + width)), t)); n_var += width; left -= width
        self.topic, self.n_nodes, self.n_vars = np.array(topic), len(topic), n_var; N, D = self.n_nodes, DRIVERS
        members = [np.flatnonzero(self.topic == t) for t in range(shape.topics)]

        # ---- the updates: (node, input a, input b, function, signs, mix, centre, scale)
        self.steps = []

        def pick(j):
            if rng.random() < shape.shared:
                return int(rng.integers(D))
            return D + int(rng.choice(members[self.topic[j]]) if rng.random() < shape.inside else rng.integers(N))
        for s in range(round(shape.updates * N)):
            j = s % N if s < N else int(rng.integers(N)); a, b = pick(j), pick(j)
            while a == b or D + j in (a, b):
                a, b = pick(j), pick(j)
            f = ODD[rng.integers(len(ODD))] if rng.random() < shape.odd else SMOOTH[rng.integers(len(SMOOTH))]
            self.steps.append([D + j, a, b, (ODD + SMOOTH).index(f), rng.choice([1., -1.], 2, p=[.7, .3]).tolist(), float(min(.95, .5 * np.exp(.5 * rng.normal()))), 0., 1.])
        z = self._nodes(PILOT_ROWS, rng, freeze=True)

        # ---- read-outs
        def rate():
            return float(np.clip(rng.beta(.7, 1.6), .01, .97) if shape.rare else rng.uniform(.05, .95))
        self.read, self.events, self.group_of = [], [], np.zeros(n_var, int)    # events: (variable, cutoff or None)
        for g, (kind, ids, var, _) in enumerate(self.groups):
            self.group_of[var] = g
            if kind == "winner":
                r = rng.normal(0, .8, len(ids)).astype(np.float32); s = z[ids] + r[:, None]; top = np.maximum(s.max(0), rng.standard_normal(z.shape[1], dtype=np.float32) + .5)
                while (s == top).mean(1).min() < .01:                           # everyone listed has a real chance
                    k = int((s == top).mean(1).argmin()); r[k] += .3; s[k] += .3; top = np.maximum(top, s[k])
                self.read.append(r); self.events += [(v, None) for v in var]
            elif kind == "ladder":
                p = np.sort(expit(logit(rate()) + np.array([-1., 0., .8]) * rng.uniform(.5, 1.2)))
                self.read.append(np.quantile(z[ids[0]], 1 - p)); self.events += [(v, None) for v in var]
            elif kind == "number":
                loc, scale = rng.normal(-.3, .5), rng.uniform(.6, 1.2); self.read.append((loc, scale)); x = 100 * expit(loc + scale * z[ids[0]])
                cuts = sorted({float(np.clip(5 * round(np.quantile(x, q) / 5), 5, 95)) for q in rng.choice([.15, .35, .55, .75, .9], 3, replace=False)})
                self.events += [(var[0], c) for c in cuts]
            else:
                self.read.append(np.quantile(z[ids[0]], 1 - rate())); self.events.append((var[0], None))
        self.ev_var = np.array([v for v, _ in self.events]); self.ev_group = self.group_of[self.ev_var]
        self.ev_topic = np.array([self.groups[g][3] for g in self.ev_group])
        self.is_number = np.array([self.groups[g][0] == "number" for g in self.group_of])

    def _nodes(self, n, rng, freeze=False):
        z = rng.standard_normal((DRIVERS + self.n_nodes, n), dtype=np.float32); F = ODD + SMOOTH
        for s in self.steps:
            j, a, b, f, sign, w, _, _ = s; y = F[f](sign[0] * z[a], sign[1] * z[b])
            if freeze:
                s[6], s[7] = float(y.mean()), float(y.std()) + 1e-6
            z[j] = (1 - w * w) ** .5 * z[j] + w * np.clip((y - s[6]) / s[7], -6, 6)
        return z[DRIVERS:]

    def columns(self, n, rng):
        """``n`` independent rows of the variables, as (n_vars, n): 0/1 for facts, 0-100 for numbers."""
        z, x = self._nodes(n, rng), np.empty((self.n_vars, n), np.float32)
        for (kind, ids, var, _), r in zip(self.groups, self.read):
            if kind == "winner":                                                # the largest wins, unless someone unlisted does
                s = z[ids] + r[:, None]; x[var] = s == np.maximum(s.max(0), rng.standard_normal(n, dtype=np.float32) + .5)
            elif kind == "ladder":
                x[var] = z[ids[0]] > r[:, None]
            elif kind == "number":
                x[var[0]] = 100 * expit(r[0] + r[1] * z[ids[0]])
            else:
                x[var[0]] = z[ids[0]] > r
        return x

    def happened(self, x):
        """Which events hold, (n_events, n), for variables given as (n_vars, n)."""
        return np.stack([x[v] > (.5 if c is None else c) for v, c in self.events])


def log_or(p2, a, b, eps=1e-6):
    pa, pb, ab = p2[a, a], p2[b, b], p2[a, b]
    return np.log(np.maximum(ab, eps)) + np.log(np.maximum(1 - pa - pb + ab, eps)) - np.log(np.maximum(pa - ab, eps)) - np.log(np.maximum(pb - ab, eps))


@dataclass
class World:
    name: str
    seed: int
    graph: Graph
    p2: np.ndarray                 # P(event i and event j); the diagonal is P(event i)
    mean: np.ndarray               # E[variable]
    sd: np.ndarray
    cond_mean: np.ndarray          # E[variable | event]
    links: list                    # the stream of possible link statements, best-known links first in expectation
    questions: list                # dict(target=event, given=[(event, bool)], truth=float, base=float)
    meta: dict = field(default_factory=dict)

    @property
    def names(self):
        return [("n" if k else "e") + str(i) for i, k in enumerate(self.graph.is_number)]

    @property
    def variables(self):
        return [ContinuousVariable(name=n, description=n, lower_bound=0., upper_bound=100., unit="points") if k else BinaryVariable(name=n, description=n)
                for n, k in zip(self.names, self.graph.is_number)]

    def says(self, e, yes=True):
        v, c = self.graph.events[e]; n = self.names[v]
        return EqualityProposition(variable=n, value=bool(yes)) if c is None else InequalityProposition(variable=n, threshold=c, is_lower_bound=bool(yes))

    def statements(self, per_var=2., noise=.25, form="mix", trust=1.):
        """-> (estimates, stated pairs).

        ``noise``: typical log-odds error of a statement, with fat tails.  In our
        tests Opus was around .25 and Haiku .8.  ``trust`` scales the belief width
        handed to the solver; 1 is honest.  A larger ``per_var`` only ever adds
        statements, and the same statement gets the same error at any noise level.

        ``form``: "given" P(a|b) · "both" P(a|b) and P(a|not b) · "or" OR(a,b) ·
        "mix" mostly P(a|b), some P(a|not b), P(a|b,c) and E[x|b].
        """
        g, clip, est, stated = self.graph, lambda p: float(np.clip(p, .001, .999)), [], set(); sd = max(noise, .05) / trust
        r = np.random.default_rng([self.seed, 17]); level_err = r.standard_t(4, len(g.events)) / 2 ** .5
        off = lambda p, z: clip(expit(logit(np.clip(p, 1e-4, 1 - 1e-4)) + noise * z))
        for e in range(len(g.events)):
            est.append(ProbabilityEstimate(id=f"level{e}", proposition=self.says(e), probability=off(self.p2[e, e], level_err[e]), sd=sd))
        for kind, _, var, _ in g.groups:                                        # logic is known for certain
            ev = [int(np.flatnonzero(g.ev_var == v)[0]) for v in var]
            pairs = [(ev[i + 1], ev[i], .998) for i in range(len(ev) - 1)] if kind == "ladder" else [(a, b, .002) for i, a in enumerate(ev) for b in ev[i + 1:]] if kind == "winner" else []
            est += [ConditionalProbabilityEstimate(id=f"logic{a}_{b}", proposition=self.says(a), conditions=[self.says(b)], probability=p, sd=.5) for a, b, p in pairs]
        want, k = round(per_var * g.n_vars), 0
        given = lambda a, conds, p, z, tag: ConditionalProbabilityEstimate(id=f"link{k}{tag}", proposition=self.says(a), conditions=[self.says(b, y) for b, y in conds], probability=off(p, z), sd=sd)
        for L in self.links:
            if k >= want:
                break
            a, b, c, u, z, p3 = L["a"], L["b"], L["c"], L["u"], L["z"], L["p3"]; pa, pb, ab = self.p2[a, a], self.p2[b, b], self.p2[a, b]; va = g.ev_var[a]
            yes, no = ab / pb, (pa - ab) / (1 - pb); stated.add((min(a, b), max(a, b)))
            if form == "or":
                est.append(OddsRatioEstimate(id=f"link{k}", proposition_a=self.says(a), proposition_b=self.says(b), odds_ratio=float(np.exp(np.clip(log_or(self.p2, a, b), -7, 7) + noise * z[0])), sd=sd))
            elif form == "both":
                est += [given(a, [(b, True)], yes, z[0], ""), given(a, [(b, False)], no, z[1], "n")]; k += 1
            elif form == "given" or u < .5:
                est.append(given(a, [(b, True)], yes, z[0], ""))
            elif u < .65:
                est.append(given(a, [(b, False)], no, z[0], "n"))
            elif u < .8 and p3 is not None:
                est.append(given(a, [(b, True), (c, True)], p3, z[0], "t"))
            elif g.is_number[va]:                                               # a mean, off by a similar fraction of the spread
                width = .5 * self.sd[va]; est.append(ConditionalExpectationEstimate(id=f"link{k}m", variable=self.names[va], conditions=[self.says(b)],
                                                     expected_value=float(np.clip(self.cond_mean[b, va] + noise * width * z[0], 1, 99)), sd=float(sd * width)))
            else:
                est.append(given(a, [(b, True)], yes, z[0], ""))
            k += 1
        return est, stated

    # ---------------------------------------------------------------- scoring
    def answer(self, x, w=None):
        """A solver's beliefs from its samples (optionally weighted): pair table and answers to the questions."""
        B = self.graph.happened(np.asarray(x).T); n = B.shape[1]; w = np.full(n, 1 / n) if w is None else w / w.sum(); p2 = np.zeros((len(B),) * 2)
        for s in range(0, n, CHUNK):
            F = B[:, s:s + CHUNK].astype(np.float32); p2 += F @ (F * w[s:s + CHUNK].astype(np.float32)).T
        one, out = 1 / n, []                                               # one pseudo-row at the model's own base rate
        for q in self.questions:
            m = np.ones(n, bool)
            for e, y in q["given"]:
                m &= B[e] == y
            out.append((w[m & B[q["target"]]].sum() + one * p2[q["target"], q["target"]]) / (w[m].sum() + one))
        return dict(p2=p2, target=np.array(out))

    def score(self, ans, stated=()):
        """Mean KL(truth || model) in thousandths of a nat, for five kinds of question.  0 is perfect."""
        g, P, Q = self.graph, self.p2, ans["p2"]; n = len(P); p, q = np.diag(P), np.diag(Q)
        a, b = np.nonzero((g.ev_group[:, None] != g.ev_group[None]) & (p[None] > .02)); same = g.ev_topic[a] == g.ev_topic[b]
        told = np.array([(min(i, j), max(i, j)) in stated for i, j in zip(a, b)])
        pair = kl(P[a, b] / p[b], (Q[a, b] + 1e-6 * q[a]) / (q[b] + 1e-6)); mean = lambda v: float(1e3 * v.mean()) if len(v) else float("nan")
        bad = [Q[i, i] - Q[i, j] for k, _, var, _ in g.groups if k == "ladder" for i, j in zip(*[[int(np.flatnonzero(g.ev_var == v)[0]) for v in s] for s in (var[:-1], var[1:])])]
        return dict(target=mean(kl(np.array([t["truth"] for t in self.questions]), ans["target"])), level=mean(kl(p, q)), stated=mean(pair[told]),
                    unstated=mean(pair[same & ~told]), cross=mean(pair[~same & ~told]), broken_logic=float(max(bad, default=0.)))


def kl(t, p, eps=1e-4):
    t, p = np.clip(t, 1e-9, 1 - 1e-9), np.clip(p, eps, 1 - eps)
    return t * np.log(t / p) + (1 - t) * np.log((1 - t) / (1 - p))


def make_world(name="medium", seed=0, n_questions=200, max_per_var=16, **override) -> World:
    shape = replace(SHAPES[name], **override); rng = np.random.default_rng([seed, sum(map(ord, name))]); g = Graph(shape, rng); nE = len(g.events)
    pilot = g.happened(g.columns(PILOT_ROWS, rng)); F = pilot.astype(np.float32); pp = (F @ F.T / PILOT_ROWS).astype(float); p = np.diag(pp)
    i, j = np.indices((nE, nE)); lor = np.abs(log_or(pp, i, j, 1e-5)); far = g.ev_group[:, None] != g.ev_group[None]; same = g.ev_topic[:, None] == g.ev_topic[None]

    # ---- link statements: people comment on links that exist, mostly within a topic, about conditions that can happen
    links = []; can = (p > .02) & (p < .98)
    while len(links) < max_per_var * g.n_vars:
        a = int(rng.integers(nE)); pool = np.flatnonzero(far[a] & can & (same[a] == (rng.random() < .85)))
        if len(pool) < 2 or not .003 < p[a] < .997:
            if shape.topics > 1 or not can.any():
                continue
            pool = np.flatnonzero(far[a] & can)
        w = np.minimum(lor[a, pool], 3) + .1; b, c = (int(v) for v in rng.choice(pool, 2, replace=False, p=w / w.sum()))
        links.append(dict(a=a, b=b, c=c, u=float(rng.random()), z=(rng.standard_t(4, 2) / 2 ** .5).tolist(), p3=None, two=bool(far[b, c] and pp[b, c] > .01)))

    # ---- questions: P(target | 2-4 known facts), facts copied from a random row, kept if they matter
    questions = []; tries = 0; packed = np.packbits(pilot, axis=1)
    while len(questions) < n_questions and tries < 200_000:
        tries += 1; t = int(rng.integers(nE)); k = int(rng.integers(2, 5)); row = pilot[:, rng.integers(PILOT_ROWS)]
        near = np.flatnonzero(far[t] & same[t]); near = near if rng.random() < .8 or shape.topics == 1 else np.flatnonzero(far[t]); ev = rng.permutation(near)[:3 * k]
        ev = ev[np.sort(np.unique(g.ev_group[ev], return_index=True)[1])][:k]
        if len(ev) < k or not .02 < p[t] < .98:
            continue
        m = np.bitwise_and.reduce([packed[e] if row[e] else ~packed[e] for e in ev]); n = np.bitwise_count(m).sum()
        if n < .01 * PILOT_ROWS or abs(logit(np.clip(np.bitwise_count(m & packed[t]).sum() / n, .001, .999)) - logit(p[t])) < .4:
            continue
        questions.append(dict(target=t, given=[(int(e), bool(row[e])) for e in ev]))

    # ---- truth, from fresh rows
    p2, m1, m2, cm, done = np.zeros((nE, nE)), np.zeros(g.n_vars), np.zeros(g.n_vars), np.zeros((nE, g.n_vars)), 0
    hit, n3, h3 = np.zeros((len(questions), 2)), np.zeros(len(links)), np.zeros(len(links))
    while done < TRUTH_ROWS:
        x = g.columns(CHUNK, rng); B = g.happened(x); F = B.astype(np.float32); done += CHUNK
        p2 += F @ F.T; m1 += x.sum(1, dtype=float); m2 += (x * x).sum(1, dtype=float); cm += F @ x.T; cols = list(np.packbits(B, axis=1)); flip = [~c for c in cols]
        count = lambda parts: int(np.bitwise_count(np.bitwise_and.reduce(parts)).sum())
        for s, q in enumerate(questions):
            parts = [(cols if y else flip)[e] for e, y in q["given"]]; hit[s] += count(parts), count(parts + [cols[q["target"]]])
        for s, L in enumerate(links):
            if L["two"] and .65 <= L["u"] < .8:
                ab = [cols[L["b"]], cols[L["c"]]]; n3[s] += count(ab); h3[s] += count(ab + [cols[L["a"]]])
    p2, m1, m2 = p2 / done, m1 / done, m2 / done; p = np.diag(p2)
    for s, L in enumerate(links):
        if n3[s]:
            L["p3"] = h3[s] / n3[s]
    for q, (n, h) in zip(questions, hit):
        q.update(truth=h / n, base=float(p[q["target"]]), rows=int(n))
    iu = np.triu_indices(nE, 1); L = np.abs(log_or(p2, *iu)); ok = far[iu] & (np.minimum(p[iu[0]], p[iu[1]]) > .01)
    quant = lambda v: [round(float(t), 2) for t in np.quantile(v, [.5, .75, .9])] if len(v) else None
    meta = dict(shape=shape, vars=g.n_vars, events=nE, same_topic=quant(L[ok & same[iu]]), cross_topic=quant(L[ok & ~same[iu]]))
    return World(name, seed, g, p2, m1, np.sqrt(np.maximum(m2 - m1 ** 2, 0)), cm / done / np.maximum(p, 1e-9)[:, None], links, questions, meta)


def load_world(name="medium", seed=0, **override) -> World:
    """``make_world``, cached on disk (the cache ignores itself in git; delete it after changing this file)."""
    os.makedirs(CACHE, exist_ok=True); path = os.path.join(CACHE, f"{name}_{seed}{''.join(f'_{k}{v}' for k, v in sorted(override.items()))}.pkl")
    if not os.path.exists(os.path.join(CACHE, ".gitignore")):
        open(os.path.join(CACHE, ".gitignore"), "w").write("*\n")
    if not os.path.exists(path):
        w = make_world(name, seed, **override); tmp = f"{path}.{os.getpid()}"; open(tmp, "wb").write(pickle.dumps(w)); os.replace(tmp, path)
    return pickle.load(open(path, "rb"))
