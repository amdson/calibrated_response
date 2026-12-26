"""Estimates -> a discrete product-form energy model.

Every statistic the elicitation grammar needs (event indicators, conjunctions,
``v * c``, ``x * y`` ...) is a product of one-variable functions.  Tabulating
those functions on a per-variable grid gives

    p(x)  proportional to  base(x) * exp(-sum_k theta_k * prod_j table_kj[x_j])

so the exact conditional of any variable given the rest is a small softmax:
no gradients in ``x``, no step size, no smoothed indicators.  Binary variables
have two states; continuous ones get a grid whose edges include every threshold
mentioned, so threshold events are represented exactly.

The penalties are those of ``maxent_sampler`` with ``value_penalty="square"``
(same kinds, same constants), so a fit here optimises the objective
``maxent_smm.fit_terms(..., value_penalty="square")`` does.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import jax
import jax.numpy as jnp
import numpy as np

from calibrated_response.models.query import (
    ConditionalExpectationEstimate, ConditionalProbabilityEstimate, CorrelationEstimate,
    EqualityProposition, ExpectationEstimate, OddsRatioEstimate, ProbabilityEstimate,
)
from calibrated_response.models.variable import BinaryVariable, ContinuousVariable

J_MAX = 5                                   # most statistics any one statement uses


# --------------------------------------------------------------------------- penalties
def _logit(p):
    p = jnp.clip(p, 1e-6, 1 - 1e-6)           # wide enough that a far-off event still feels a pull
    return jnp.log(p) - jnp.log1p(-p)


def _kl(k, t, p):
    p = jnp.clip(p, 1e-6, 1 - 1e-6)
    return k * (t * (jnp.log(t) - jnp.log(p)) + (1 - t) * (jnp.log1p(-t) - jnp.log1p(-p)))


def _ratio(m):
    return m[0] / jnp.maximum(m[1], 1e-9)


def _hinge(r, d):                            # d=+1: ceiling, d=-1: floor
    return jax.nn.relu(d * r) ** 2


def _corr(m, floor=1e-9):
    va, vb = jnp.maximum(m[3] - m[0] ** 2, floor), jnp.maximum(m[4] - m[1] ** 2, floor)
    return (m[2] - m[0] * m[1]) / jnp.sqrt(va * vb)


def _log_or(m, given, floor=1e-9):
    """Log odds ratio from P(a, b), P(a), P(b), each joint with the condition if there is one (then m[3] is its probability)."""
    c = jnp.maximum(jnp.stack([m[0], m[1] - m[0], m[2] - m[0], (m[3] if given else 1.) - m[1] - m[2] + m[0]]), floor)
    return jnp.log(c[0]) + jnp.log(c[3]) - jnp.log(c[1]) - jnp.log(c[2])


# kind -> phi(m, a): penalty on the statement's moments m (padded to J_MAX), parameters a (4,)
PHI = {
    "prob": lambda m, a: _kl(a[1], a[0], m[0]),
    "cond_prob": lambda m, a: _kl(a[1], a[0], _ratio(m)),
    "prob_ineq": lambda m, a: a[1] * _hinge(_logit(m[0]) - _logit(a[0]), a[2]),
    "cond_prob_ineq": lambda m, a: a[1] * _hinge(_logit(_ratio(m)) - _logit(a[0]), a[2]),
    "expect": lambda m, a: a[1] * (m[0] - a[0]) ** 2,
    "cond_expect": lambda m, a: a[1] * (_ratio(m) - a[0]) ** 2,
    "expect_ineq": lambda m, a: a[1] * _hinge(m[0] - a[0], a[2]),
    "cond_expect_ineq": lambda m, a: a[1] * _hinge(_ratio(m) - a[0], a[2]),
    "corr": lambda m, a: a[1] * (_corr(m) - a[0]) ** 2,
    "corr_ineq": lambda m, a: a[1] * _hinge(_corr(m) - a[0], a[2]),
    "odds": lambda m, a: a[1] * (_log_or(m, False) - a[0]) ** 2,
    "odds_given": lambda m, a: a[1] * (_log_or(m, True) - a[0]) ** 2,
    "odds_ineq": lambda m, a: a[1] * _hinge(_log_or(m, False) - a[0], a[2]),
    "odds_given_ineq": lambda m, a: a[1] * _hinge(_log_or(m, True) - a[0], a[2]),
}


# --------------------------------------------------------------------------- problem
@dataclass
class Problem:
    names: list
    lower: np.ndarray
    span: np.ndarray
    is_binary: np.ndarray
    edges: list                              # cell edges in [0,1]; None for binary
    log_base: list                           # log prior mass of each cell
    stats: list                              # K unique statistics: tuple of (var, table)
    kinds: list                              # per statement
    idx: np.ndarray                          # (S, J_MAX) statistic ids, -1 padded
    par: np.ndarray                          # (S, 4) penalty parameters
    ids: list = field(default_factory=list)
    source: list = field(default_factory=list)          # position in ``estimates``; -1 for an implied price
    skipped: list = field(default_factory=list)

    @property
    def n(self):
        return len(self.names)


def compile_problem(variables, estimates, *, cells: int = 20, prob_logit_sd=0.3,
                    value_rel_sd=0.05, corr_sd=0.15, implied_price_sd=None) -> Problem:
    """``implied_price_sd``: give each yes/no variable or threshold that only
    conditional statements mention a weak price, the average of what they say."""
    names, lo, sp, binary, skipped = [], [], [], [], []
    for v in variables:
        if isinstance(v, BinaryVariable):
            l, s, b = 0., 1., True
        elif isinstance(v, ContinuousVariable):
            l, s, b = float(v.lower_bound), float(v.upper_bound) - float(v.lower_bound), False
        else:
            skipped.append(f"{v.name}: unsupported variable type"); continue
        names.append(v.name); lo.append(l); sp.append(s); binary.append(b)
    pos = {k: i for i, k in enumerate(names)}

    # grid: uniform cells plus every threshold used as a cell edge
    cuts = {i: set() for i in range(len(names))}
    for e in estimates:
        for p in [getattr(e, k, None) for k in ("proposition", "proposition_a", "proposition_b")] + [*(getattr(e, "conditions", None) or [])]:
            if p is not None and not isinstance(p, EqualityProposition) and p.variable in pos:
                i = pos[p.variable]; u = (float(p.threshold) - lo[i]) / sp[i]
                if 0 < u < 1:
                    cuts[i].add(u)
    edges, base, val, val2 = [], [], [], []
    for i, b in enumerate(binary):
        if b:
            edges.append(None); base.append(np.log([.5, .5])); val.append(np.array([0., 1.])); val2.append(np.array([0., 1.]))
        else:
            c = sorted(cuts[i]); g = [x for x in np.linspace(0, 1, cells + 1) if all(abs(x - y) > .3 / cells for y in c) or x in (0., 1.)]
            e = np.array(sorted(set(g) | set(c))); w = np.diff(e); m = (e[1:] + e[:-1]) / 2
            edges.append(e); base.append(np.log(w)); val.append(m); val2.append(m * m + w * w / 12)

    stats, key2id = [], {}

    def stat(*factors):
        """Id of the product statistic; factors on the same variable are multiplied together."""
        by = {}
        for i, t in factors:
            by[i] = by[i] * t if i in by else t
        key = tuple((i, np.asarray(by[i], np.float64).tobytes()) for i in sorted(by))
        if key not in key2id:
            key2id[key] = len(stats); stats.append(tuple((i, np.asarray(by[i], np.float64)) for i in sorted(by)))
        return key2id[key]

    def event(p):
        if p.variable not in pos:
            raise ValueError(f"unknown variable or expression {p.variable!r}")
        i = pos[p.variable]
        if isinstance(p, EqualityProposition):
            if not binary[i] or not isinstance(p.value, bool):
                raise ValueError("equality needs a yes/no variable")
            up, thr = p.value, .5
        else:
            up, thr = p.is_lower_bound, (float(p.threshold) - lo[i]) / sp[i]
        hi = (val[i] > thr).astype(float)
        return i, hi if up else 1. - hi

    kinds, idx, par, ids, source = [], [], [], [], []; alone, implied = set(), {}

    pos_e = -1

    def add(kind, st, a, eid):
        kinds.append(kind); idx.append(list(st) + [-1] * (J_MAX - len(st))); par.append(list(a) + [0.] * (4 - len(a))); ids.append(eid); source.append(pos_e if eid is not None else -1)

    for pos_e, e in enumerate(estimates):
        try:
            eq, d = e.relation == "eq", 1. if e.relation == "le" else -1.
            if e.n and not eq:
                raise ValueError("one-sided estimates with an explicit sample size are not supported")
            if isinstance(e, (ProbabilityEstimate, ConditionalProbabilityEstimate)):
                t = float(np.clip(e.probability, 1e-4, 1 - 1e-4)); sd = e.sd or prob_logit_sd
                a = (t, float(e.n) if e.n else min(1e4, 1 / (sd * sd * t * (1 - t)))) if eq else (t, 1 / (2 * sd * sd), d)
                f = event(e.proposition); cs = [event(c) for c in getattr(e, "conditions", None) or []]
                name = ("cond_prob" if cs else "prob") + ("" if eq else "_ineq")
                add(name, (stat(f, *cs), stat(*cs)) if cs else (stat(f),), a, e.id)
                if not cs:
                    alone.add(f[0])
                elif eq and .01 < t < .99 and f[0] not in {c[0] for c in cs}:
                    up = f[1][-1] > 0; key = (f[0], (f[1] if up else 1 - f[1]).tobytes())
                    implied.setdefault(key, []).append(np.log(t / (1 - t)) * (1 if up else -1))
            elif isinstance(e, (ExpectationEstimate, ConditionalExpectationEstimate)):
                if e.variable not in pos:
                    raise ValueError(f"unknown variable or expression {e.variable!r}")
                i = pos[e.variable]; t = float(np.clip((e.expected_value - lo[i]) / sp[i], 0, 1)); sd = (e.sd / sp[i]) if e.sd else value_rel_sd
                cs = [event(c) for c in getattr(e, "conditions", None) or []]; v = (i, val[i])
                if e.n:
                    sd /= np.sqrt(e.n)
                a = (t, 1 / (2 * sd * sd), d)
                if cs:
                    add("cond_expect" + ("" if eq else "_ineq"), (stat(v, *cs), stat(*cs)), a, e.id)
                else:
                    add("expect" + ("" if eq else "_ineq"), (stat(v),), a, e.id); alone.add(i)
            elif isinstance(e, CorrelationEstimate):
                i, j = pos[e.variable_a], pos[e.variable_b]; sd = e.sd or corr_sd
                if i == j:
                    raise ValueError("correlation of a variable with itself")
                add("corr" + ("" if eq else "_ineq"), (stat((i, val[i])), stat((j, val[j])), stat((i, val[i]), (j, val[j])), stat((i, val2[i])), stat((j, val2[j]))),
                    (float(e.correlation), 1 / (2 * sd * sd), d), e.id)
            elif isinstance(e, OddsRatioEstimate):
                if e.n:
                    raise ValueError("an odds ratio with an explicit sample size is not supported")
                f, g = event(e.proposition_a), event(e.proposition_b); cs = [event(c) for c in e.conditions]; sd = e.sd or prob_logit_sd
                if len({v for v, _ in (f, g, *cs)}) < 2 + len(cs):
                    raise ValueError("an odds ratio needs different variables")
                add("odds" + ("_given" if cs else "") + ("" if eq else "_ineq"), (stat(f, g, *cs), stat(f, *cs), stat(g, *cs), *([stat(*cs)] if cs else [])),
                    (float(np.log(e.odds_ratio)), 1 / (2 * sd * sd), d), e.id)
            else:
                raise ValueError(f"{type(e).__name__} is not supported by this solver")
        except (ValueError, KeyError) as exc:
            skipped.append(f"{getattr(e, 'id', '?')}: {exc}")
    if implied_price_sd:
        for (i, tab), logits in implied.items():
            if i not in alone:
                t = 1 / (1 + np.exp(-np.mean(logits))); add("prob", (stat((i, np.frombuffer(tab))),), (t, 1 / (implied_price_sd ** 2 * t * (1 - t))), None)
    return Problem(names, np.array(lo), np.array(sp), np.array(binary), edges, base, stats, kinds,
                   np.array(idx, int).reshape(-1, J_MAX), np.array(par, float).reshape(-1, 4), ids, source, skipped)


# --------------------------------------------------------------------------- objective
def _y(kind):
    """The one number a statement is really about: log-odds, a mean, or a correlation."""
    if kind.startswith("corr"):
        return lambda m: _corr(m, 1e-3)       # a variable that hardly ever moves has no usable correlation
    if kind.startswith("odds"):
        return lambda m: _log_or(m, "given" in kind, 1e-4)
    r = _ratio if kind.startswith("cond") else (lambda m: m[0])
    return (lambda m: _logit(r(m))) if "prob" in kind else r


class Objective:
    """The penalties, and the one scalar ``y_s`` each statement constrains."""

    def __init__(self, prob: Problem):
        self.K, self.S = len(prob.stats), len(prob.kinds); self.groups = []; kinds = np.array(prob.kinds)
        for k in dict.fromkeys(prob.kinds):
            rows = np.flatnonzero(kinds == k)
            yj = jax.jit(jax.vmap(jax.value_and_grad(_y(k)))); phi = jax.jit(jax.vmap(PHI[k]))
            self.groups.append((k, rows, prob.idx[rows], prob.par[rows], yj, phi))

    def _inputs(self, k, idx, m, joint):
        return np.append(m if joint is None or not k.startswith(("corr", "odds")) else joint, 0.)[idx]

    def per_statement(self, m, joint=None):
        """``joint``: moments all taken from the same samples, used for correlations."""
        out = np.zeros(self.S)
        for k, rows, idx, a, _, phi in self.groups:
            out[rows] = np.asarray(phi(self._inputs(k, idx, m, joint), a), float)
        return out

    def linearise(self, m, joint=None):
        """-> y (S,), J = dy/dm (S, K), penalty (S,)."""
        y, J = np.zeros(self.S), np.zeros((self.S, self.K + 1))
        for k, rows, idx, a, yj, _ in self.groups:
            v, g = yj(self._inputs(k, idx, m, joint)); y[rows] = np.asarray(v, float); np.add.at(J, (rows[:, None], idx), np.nan_to_num(np.asarray(g, float)) * (idx >= 0))
        return y, J[:, :-1], self.per_statement(m, joint)
