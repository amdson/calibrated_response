"""One set of answers, read four ways: does an odds ratio carry a link better than conditional probabilities?

    python -m benchmarks.real_world.pairs gss opus            # the forecaster's own base rates
    python -m benchmarks.real_world.pairs gss opus true       # true base rates instead, as if markets supplied them

Forecasters gave ``[a, b, P(a | b), P(a | not b)]`` (see ``elicit.pairs_prompt``), so every reading uses the same
judgements.  ``nhanes`` is for choosing settings; the others run once with ``SD`` and ``HOLD`` as set here.
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

from calibrated_response.maxent_gibbs import fit
from calibrated_response.models.query import ConditionalProbabilityEstimate, EqualityProposition, OddsRatioEstimate

from . import days, people
from .elicit import HERE, reveals
from .engines import estimates, pairwise, repair
from .score import Counter, Truth, boot, kl, logit, logloss, reveal

SD, HOLD = .4, True                                      # belief width of a link in log-odds; do odds ratios leave base rates alone?
clip = lambda p: np.clip(p, .01, .99)


def load(who, name, names):
    j = json.load(open(os.path.join(HERE, "answers", f"{who}_{name}_pairs.json"))); known = set(names); seen, out = set(), []
    for a, b, p, q in j["pairs"]:
        if a in known and b in known and a != b and frozenset((a, b)) not in seen:
            seen.add(frozenset((a, b))); out.append((a, b, float(p), float(q)))
    return {n: float(j["prices"][n]) for n in names if n in j["prices"]}, out, len(j["pairs"]) - len(out)


def statements(names, prices, pairs, reading, sd=SD):
    yes = lambda n, v=True: EqualityProposition(variable=n, value=v)
    cond = lambda k, a, b, v, p: ConditionalProbabilityEstimate(id=f"c{k}{v}", proposition=yes(a), conditions=[yes(b, v)], probability=float(clip(p)), sd=sd)
    if reading == "P(a|b)":
        return estimates(names, prices, repair(prices, [(a, b, p) for a, b, p, _ in pairs]), link_sd=sd)
    V, E = estimates(names, prices, [])
    if reading == "P(a|b) and P(a|not b)":
        return V, E + [cond(k, a, b, v, x) for k, (a, b, p, q) in enumerate(pairs) for v, x in ((True, p), (False, q))]
    return V, E + [OddsRatioEstimate(id=f"o{k}", proposition_a=yes(a), proposition_b=yes(b), odds_ratio=float(np.exp(logit(clip(p)) - logit(clip(q)))), sd=sd) for k, (a, b, p, q) in enumerate(pairs)]


def run(name, who, true_rates=False, readings=("P(a|b)", "P(a|b) and P(a|not b)", "OR(a, b)"), sd=SD, hold=HOLD, label=""):
    survey = name in ("nhanes", "gss"); d = people.load(name) if survey else days.load(); names = d.names; ix = {k: i for i, k in enumerate(names)}; n = len(names)
    prices, pairs, dropped = load(who, name, names); T = Truth(d) if survey else None; p = np.array([prices.get(k, .3) for k in names]); out = []
    if survey:
        _, X, show, known = reveals(d, 500, seed=31); hid = known & ~show; group = np.arange(len(X))
        i, j = np.array([(ix[a], ix[b]) for a, b, *_ in pairs]).T; yes_, no_ = np.array([z[2:] for z in pairs]).T; ok = (T.p1[j] > .02) & (T.p1[j] < .98)
        t = T.p2[i, j]; u = np.clip((T.p1[i] - T.p1[j] * t) / (1 - T.p1[j]), 0, 1); L = lambda v: logit(clip(v)); rms = lambda e: float(np.sqrt(np.mean(e[ok] ** 2)))
        err = {"P(a|b)": rms(L(yes_) - L(t)), "P(a|not b)": rms(L(no_) - L(u)), "log OR": rms(L(yes_) - L(no_) - L(t) + L(u)), "right direction": float(np.mean(np.sign(yes_ - no_)[ok] == np.sign(t - u)[ok]))}
    else:
        X = np.repeat(d.B, 6, 0); show = np.random.default_rng(41).random(X.shape) < .5; hid = ~show; group = np.repeat(np.arange(len(d.B)), 6); err = {}
    inside = np.mean([min(a, b) - .005 <= p[ix[x]] <= max(a, b) + .005 for x, _, a, b in pairs])
    _, X8, s8, k8 = reveals(d, 8); h8 = k8 & ~s8
    print(f"== {name}, {who}{', true base rates' if true_rates else ''}: {len(pairs)} pairs ({dropped} unusable); own base rate lies between the two answers in {inside:.0%}; " + ", ".join(f"{k} {v:.2f}" for k, v in err.items()), flush=True)
    if true_rates:
        p = T.oracle[0]; prices = dict(zip(names, p.astype(float)))
    per = lambda P: np.array([logloss(X[group == g], P[group == g])[hid[group == g]].mean() for g in np.unique(group)]); eight = lambda P: [float(logloss(x[h], q[h]).mean()) for x, q, h in zip(X8, P, h8)]
    base = per(np.tile(p, (len(X), 1))); stated = {frozenset((ix[a], ix[b])) for a, b, *_ in pairs}; prev = None
    def row(system, x1, cond, half, half8):
        nonlocal prev
        r = {"system": system, "single": float((kl(T.p1, x1) if survey else logloss(d.B, x1[None]).mean(0)).mean()), "half": float(half.mean()), "gain": boot(base - half), "cases": half8, "half8": float(np.mean(half8)), "per": half.tolist()}
        if survey:
            r["pairs"] = float(np.mean([kl(t, cond(*q)) for q, t in zip(T.sets["pairs"], T.answers["pairs"]) if frozenset((q[0], q[1][0][0])) not in stated]))
        out.append(r); print(f"{(label + system)[:44]:44s} base rates {r['single']:6.1f}   " + (f"unstated pairs {r['pairs']:5.1f}   " if survey else "") + f"half revealed {r['half']:6.1f}  gain {r['gain'][0]:+6.1f} ± {r['gain'][1]:.1f}   8 cases {r['half8']:.1f}", flush=True)
    row("base rates only", p, lambda t, cs: p[t], base, eight(np.tile(p, (8, 1))))
    for reading in readings:
        f = fit(*statements(names, prices, pairs, reading, sd), outliers=0, hold_rates=hold); assert not f.problem.skipped, f.problem.skipped[:3]; b, W = pairwise(f, n); c = Counter(f.sample(400_000) > .5)
        row(reading, c.p, c, per(reveal(b, W, X, show, reps=8 if survey else 16)), eight(reveal(b, W, X8, s8, reps=64)))
    return out


if __name__ == "__main__":
    name, who = sys.argv[1:3]; t = "true" in sys.argv[3:]
    json.dump(run(name, who, t), open(os.path.join(HERE, "results", f"pairs_{name}_{who}{'_true' if t else ''}.json"), "w"), indent=0, default=float)
