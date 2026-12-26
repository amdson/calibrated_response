"""Score solvers on real joints from LLM statements.

    python -m benchmarks.real_world.run nhanes who=opus # tuning; one forecaster per process is quicker
    python -m benchmarks.real_world.run gss days month  # final tests: do not tune on these
"""
from __future__ import annotations

import json
import os
import sys
import time

import numpy as np

from . import days, people
from .elicit import HERE, reveals, split
from .engines import ENGINES, LINK_SD
from .score import Counter, Truth, boot, kl, logit, logloss, pairwise_from_people, reveal, sig


def load_statements(who, name, names):
    j = json.load(open(os.path.join(HERE, "answers", f"{who}_{name}_statements.json"))); known = set(names)
    links = [(a, b, float(p)) for a, b, p in j["links"] if a in known and b in known and a != b]
    return {n: float(j["prices"][n]) for n in names if n in j["prices"]}, links, len(j["links"]) - len(links)


def unwrap(case, wanted):
    """One case of direct answers; some forecasters nest them a level deeper.  Refuses answers that do not cover the case."""
    if not set(wanted) & set(case):
        case = next((v for v in case.values() if isinstance(v, dict)), {})
    missing = [k for k in wanted if k not in case]
    if len(missing) > .1 * len(wanted):
        raise ValueError(f"direct answers miss {len(missing)} of {len(wanted)} facts, e.g. {missing[:3]}")
    return case


def survey(name, whos=("opus", "haiku"), engines=ENGINES, people_n=500, ceiling=True):
    d = people.load(name); T = Truth(d); n = len(d.names); ix = {k: i for i, k in enumerate(d.names)}; out = []
    index = json.load(open(os.path.join(HERE, "ask_index.json")))[name]; Q = [(t, [tuple(c) for c in cs]) for t, cs in index["questions"]]; qk = np.array([len(c) for _, c in Q]); qt = np.array([T.count(*q) for q in Q])
    _, X, show, known = reveals(d, people_n, seed=31); hid = known & ~show; _, X8, show8, known8 = reveals(d, 8); hid8 = known8 & ~show8
    base = None

    def row(label, p1, cond, half, half8, note="", links=()):
        nonlocal base
        r = {"system": label, "single": kl(T.p1, p1).mean()}; st = {frozenset((ix[a], ix[b])) for a, b, _ in links}
        if st:
            r["stated"] = float(np.mean([kl(T.p2[i, j], cond(i, [(j, 1)])) for i, j in ((ix[a], ix[b]) for a, b, _ in links) if T.p1[j] > .02]))
        for k, qs in T.sets.items():
            r[k] = float(np.mean([kl(t, cond(*q)) for q, t in zip(qs, T.answers[k]) if k != "pairs" or frozenset((q[0], q[1][0][0])) not in st]))
        r["ask"] = [float(np.mean([kl(t, cond(*q)) for q, t, k in zip(Q, qt, qk) if k == j])) for j in (1, 2, 3)]
        if half is not None:
            per = np.array([logloss(x[h], p[h]).mean() for x, p, h in zip(X, half, hid)]); r["half"] = per.mean(); r["cases"] = [float(logloss(x[h], p[h]).mean()) for x, p, h in zip(X8, half8, hid8)]; r["half8"] = float(np.mean(r["cases"]))
            if base is not None and len(base):
                r["half_vs_prices"] = boot(per - base)
        else:
            per = None
        r["note"] = note; out.append(r); show_row(r); return per

    print(f"\n== {name}: {n} facts, {len(d.B)} people ({len(T.B)} for scoring)\n{'':44s}{'single':>7s}{'stated':>8s}{'pairs':>7s}{'two':>7s}{'three':>7s} |{'asked: 1':>9s}{'2':>6s}{'3':>6s} |{'half':>7s}{'(8)':>7s}  against prices")
    def prices_only(label, p):
        nonlocal base
        base = None; base = row(label, p, lambda t, cs: p[t], np.tile(p, (len(X), 1)), np.tile(p, (8, 1)))
    def solve(label, eng, prices, links, sd):
        t = time.time(); m = eng(d.names, prices, links, sd); sec = time.time() - t; c = Counter(m["x"]); g = "W" in m
        row(label, c.p, c, reveal(m["b"], m["W"], X, show) if g else None, reveal(m["b"], m["W"], X8, show8, reps=64) if g else None, f"{sec:.0f}s", links)
    for who in whos:
        prices, links, dropped = load_statements(who, name, d.names); p = np.array([prices.get(k, .3) for k in d.names]); err = [logit(q) - logit(T.p2[ix[a], ix[b]]) for a, b, q in links if .02 < T.p2[ix[a], ix[b]] < .98]
        print(f"-- {who}: {len(links)} links ({dropped} unusable); price error {np.abs(p - T.p1).mean():.3f}, link log-odds error sd {np.std(err):.2f}, worst 5% above {np.quantile(np.abs(err), .95):.2f}")
        prices_only(f"{who} prices only", p)
        for label, eng in engines.items():
            solve(f"{who} + {label}", eng, prices, links, LINK_SD[who])
        a = json.load(open(os.path.join(HERE, "answers", f"{who}_{name}_ask.json"))); q1 = np.array(a["part1"], float); aligned = len(q1) == len(Q)         # a list of the wrong length cannot be matched to its questions
        a["part2"] = [unwrap(c, [d.names[i] for i in np.flatnonzero(hid8[j])]) for j, c in enumerate(a["part2"])]
        h8 = [logloss(X8[j, i], float(a["part2"][j].get(d.names[i], p[i]))) for j in range(8) for i in np.flatnonzero(hid8[j])]; w8 = np.concatenate([[j] * hid8[j].sum() for j in range(8)])
        r = {"system": f"{who} asked directly", **({"ask": [float(kl(qt[qk == j], q1[qk == j]).mean()) for j in (1, 2, 3)]} if aligned else {"note": f"{len(q1)} answers for {len(Q)} questions: not scored"}), "cases": [float(np.mean(np.array(h8)[w8 == j])) for j in range(8)]}; r["half8"] = float(np.mean(r["cases"])); out.append(r); show_row(r)
        op, oc = T.oracle; true = [(x, y, float(oc[ix[x], ix[y]])) for x, y, _ in links]; eng = engines.get("solver, tuned") or list(engines.values())[-1]
        solve(f"true prices + {who} links, tuned", eng, dict(zip(d.names, op)), links, LINK_SD[who]); solve(f"true prices + true links ({who}'s choice)", eng, dict(zip(d.names, op)), true, .1)
    if ceiling:
        s = split(d); b, W = pairwise_from_people(d.B[s], d.w[s]); base_p = np.tile(T.oracle[0], (len(X), 1)); base = np.array([logloss(x[h], q[h]).mean() for x, q, h in zip(X, base_p, hid)])
        z = reveal(b, W, np.full((3000, n), np.nan), np.zeros((3000, n), bool), reps=1, burn=60, keep=1)      # marginals only
        r = {"system": "learned from the other half of the people", "single": float(kl(T.p1, T.oracle[0]).mean()), "half": float(np.mean([logloss(x[h], q[h]).mean() for x, q, h in zip(X, reveal(b, W, X, show), hid)])), "half8": float(np.mean([logloss(x[h], q[h]).mean() for x, q, h in zip(X8, reveal(b, W, X8, show8, reps=64), hid8)]))}
        r["half_vs_prices"] = (r["half"] - base.mean(), float("nan")); out.append(r); show_row(r)
    return out


def rows_only(name, whos=("opus", "haiku"), engines=ENGINES, masks=6):
    """``days`` and ``month``: actual outcomes only, so everything is mean log loss per fact."""
    if name == "days":
        d = days.load(); cluster = None
    else:
        from .month_questions import QUESTIONS
        o = json.load(open(os.path.join(HERE, "month_outcomes.json"))); names = [k for k in QUESTIONS if o[k]["answer"] is not None]
        d = people.People("month", "", names, names, np.array([[float(o[k]["answer"]) for k in names]]), np.ones(1)); cluster = [QUESTIONS[k][0] for k in names]; masks = 60
    n = len(d.names); r = np.random.default_rng(41); X = np.repeat(d.B, masks, 0); show = r.random(X.shape) < .5; hid = ~show; out = []
    if name == "days":
        _, XA, showA, knownA = reveals(d, 8); hidA = knownA & ~showA
    else:
        XA, showA = np.repeat(d.B, 2, 0), month_halves(d.names); hidA = ~showA
    print(f"\n== {name}: {n} facts, {len(d.B)} row(s)\n{'':44s}{'nothing revealed':>17s}{'half revealed':>15s}{'same cases as asked directly':>30s}   against prices, half revealed")
    for who in whos:
        prices, links, dropped = load_statements(who, name, d.names); p = np.array([prices.get(k, .3) for k in d.names]); print(f"-- {who}: {len(links)} links ({dropped} unusable or void)")
        def row(label, p1, half, ask, note=""):
            L = logloss(X, half); per = None
            if half is not base_half:
                D = np.where(hid, L - logloss(X, base_half), np.nan)
                if cluster is None:
                    per = boot(np.nanmean(D, 1).reshape(len(d.B), masks).mean(1))                            # each day is one independent draw
                else:
                    q = np.nanmean(D, 0); g = np.array([q[[c == t for c in cluster]].sum() for t in sorted(set(cluster))]); k = len(g); per = (q.mean(), float(np.sqrt(k / (k - 1) * ((g - g.mean()) ** 2).sum()) / n))   # topics are the independent units
            cases = [float(logloss(x[h], z[h]).mean()) for x, z, h in zip(XA, ask, hidA)]; a = float(np.mean(cases)); r = {"system": label, "cases": cases, "none": float(logloss(d.B, p1[None]).mean()), "half": float(L[hid].mean()), "ask": a, "half_vs_prices": per, "note": note}
            out.append(r); print(f"{label[:44]:44s}{r['none']:17.1f}{r['half']:15.1f}{a:30.1f}   " + (f"{per[0]:+.1f} ± {per[1]:.1f}" if per else "") + f"  {note}", flush=True)
        base_half = np.tile(p, (len(X), 1)); row(f"{who} prices only", p, base_half, np.tile(p, (len(XA), 1)))
        for label, eng in engines.items():
            t = time.time(); m = eng(d.names, prices, links, LINK_SD[who]); sec = time.time() - t; row(f"{who} + {label}", m["x"].mean(0), reveal(m["b"], m["W"], X, show, reps=16), reveal(m["b"], m["W"], XA, showA, reps=256), f"{sec:.0f}s")
        a = [json.load(open(os.path.join(HERE, "answers", f)))for f in ([f"{who}_days_ask.json"] if name == "days" else [f"{who}_month_ask{h}.json" for h in "AB"])]; a = a[0]["part2"] if name == "days" else a
        a = [unwrap(c, [d.names[i] for i in np.flatnonzero(hidA[j])]) for j, c in enumerate(a)]
        z = np.array([[float(a[j].get(k, p[i])) for i, k in enumerate(d.names)] for j in range(len(XA))]); cases = [float(logloss(x[h], y[h]).mean()) for x, y, h in zip(XA, z, hidA)]; v = float(np.mean(cases)); out.append({"system": f"{who} asked directly", "ask": v, "cases": cases}); print(f"{who + ' asked directly':44s}{'':32s}{v:30.1f}")
    return out


def month_halves(names, seed=51):
    """Two complementary splits of the month questions: shown in A are asked in B, and the other way round."""
    from .month_questions import QUESTIONS
    s = dict(zip(QUESTIONS, np.random.default_rng(seed).random(len(QUESTIONS)) < .5)); a = np.array([s[k] for k in names]); return np.array([a, ~a])


def show_row(r):
    f = lambda k, w: f"{r[k]:{w}.1f}" if k in r else " " * w
    a = r.get("ask"); v = r.get("half_vs_prices")
    print(f"{r['system'][:44]:44s}{f('single', 7)}{f('stated', 8)}{f('pairs', 7)}{f('two', 7)}{f('three', 7)} |" + (f"{a[0]:9.1f}{a[1]:6.1f}{a[2]:6.1f}" if a else " " * 21) + f" |{f('half', 7)}{f('half8', 7)}  " + (f"{v[0]:+.1f} ± {v[1]:.1f}" if v else "") + f"  {r.get('note', '')}", flush=True)


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("who=")]; whos = next((tuple(a[4:].split(",")) for a in sys.argv if a.startswith("who=")), ("opus", "haiku"))
    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
    for name in args:
        res = rows_only(name, whos) if name in ("days", "month") else survey(name, whos, ceiling="opus" in whos)
        json.dump(res, open(os.path.join(HERE, "results", f"{name}{'' if len(whos) == 2 else '_' + whos[0]}.json"), "w"), indent=1, default=float)
