"""Solvers under test: ``engine(names, prices, links, link_sd) -> dict(x=bool samples, b=, W=)``.

``b, W`` (the pairwise energy) are optional; without them the reveal-half score is skipped.
"""
from __future__ import annotations

import numpy as np

from calibrated_response.maxent_gibbs import fit
from calibrated_response.models.query import ConditionalProbabilityEstimate, EqualityProposition, ProbabilityEstimate
from calibrated_response.models.variable import BinaryVariable

PRICE_SD = .3                                           # stated belief width of a price, in log-odds
LINK_SD = {"opus": .25, "haiku": 1.3}                   # each forecaster's link error, measured on nhanes (the tuning set)


def estimates(names, prices, links, price_sd=PRICE_SD, link_sd=.4):
    yes = lambda n: EqualityProposition(variable=n, value=True); c = lambda p: float(np.clip(p, .001, .999))
    return ([BinaryVariable(name=n, description=n) for n in names],
            [ProbabilityEstimate(id=f"p{i}", proposition=yes(n), probability=c(prices[n]), sd=price_sd) for i, n in enumerate(names) if n in prices]
            + [ConditionalProbabilityEstimate(id=f"l{k}", proposition=yes(a), conditions=[yes(b)], probability=c(p), sd=link_sd) for k, (a, b, p) in enumerate(links)])


def pairwise(f, n):
    """Read ``b, W`` off a fitted energy whose statistics touch one or two yes/no variables."""
    b, W = np.zeros(n), np.zeros((n, n))
    for th, s in zip(np.asarray(f.theta, float), f.problem.stats):
        if len(s) == 1:
            (i, t), = s; b[i] -= th * (t[1] - t[0])
        else:
            (i, t), (j, u) = s; dt, du = t[1] - t[0], u[1] - u[0]
            b[i] -= th * dt * u[0]; b[j] -= th * du * t[0]; W[i, j] -= th * dt * du; W[j, i] = W[i, j]
    return b, W


def impossible(prices, a, b, q, slack=1.1):
    """P(a | b) = q contradicts the prices: it would need P(a and b) > P(a), or the same for "not a"."""
    pa, pb = prices.get(a, .5), prices.get(b, .5); return q * pb > slack * pa or (1 - q) * pb > slack * (1 - pa)


def repair(prices, links):
    """Links that contradict their author's own prices: read them the other way round if that is possible, else drop them."""
    out = []
    for a, b, q in links:
        if not impossible(prices, a, b, q):
            out.append((a, b, q))
        elif not impossible(prices, b, a, q):
            out.append((b, a, q))
    return out


def gibbs(draws=400_000, price_sd=PRICE_SD, fix=False, use_link_sd=False, **kw):
    def run(names, prices, links, link_sd):
        f = fit(*estimates(names, prices, repair(prices, links) if fix else links, price_sd, link_sd if use_link_sd else .4), **kw); b, W = pairwise(f, len(names))
        return dict(x=f.sample(draws) > .5, b=b, W=W, fit=f)
    return run


ENGINES = {"solver as it was (extras on)": gibbs(),
           "solver, tuned": gibbs(fix=True, use_link_sd=True, outliers=0),            # frozen on nhanes before any final test
           "solver, normal trust": gibbs(fix=True, outliers=0)}                       # chosen AFTER seeing the final tests: needs a fresh test
