"""Write the forecasters' prompt files, and read their answers back.

    python -m benchmarks.real_world.elicit OUTDIR      # nhanes, gss, days, month

Prompts hold descriptions only.  ``*_ask`` files hold held-out questions chosen by
code: a forecaster that writes statements never sees them, and the other way round.
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

from . import days, people
from .month_questions import QUESTIONS

HERE = os.path.dirname(os.path.abspath(__file__))
RULES = ("Work only from your own knowledge and judgement. Do not search, browse, run code or open any file other than this one. "
         "The numbers are used in a calibration test: they are scored with log loss, so avoid careless 0s and 1s.\n")


def split(d, seed=0):
    """True for the half of the rows that oracle inputs may use; the rest is for scoring."""
    return np.random.default_rng(seed).random(len(d.B)) < .5


def questions(d, per=60, seed=11, need=120):
    """Held-out conditionals P(target yes | 1, 2 or 3 facts), conditions copied from a random person so that they co-occur."""
    r = np.random.default_rng(seed); B = d.B[~split(d)]; out = {1: [], 2: [], 3: []}
    for k in out:
        while len(out[k]) < per:
            x = B[r.integers(len(B))]; ok = np.flatnonzero(~np.isnan(x)); c = r.choice(ok, k + 1, replace=False); t, c = int(c[0]), sorted(int(i) for i in c[1:])
            m = ~np.isnan(B[:, t]) & np.all(B[:, c] == x[c], axis=1)
            if m.sum() >= need and any(x[i] == 1 for i in c):
                out[k].append((t, [(i, int(x[i])) for i in c]))
    return out


def reveals(d, rows, seed=12):
    """For each chosen row, a random half of its known facts to reveal (True) and the rest to predict."""
    r = np.random.default_rng(seed); B = d.B[~split(d)] if d.name in ("nhanes", "gss") else d.B
    full = np.flatnonzero((~np.isnan(B)).mean(1) > .6); pick = np.sort(r.choice(full, min(rows, len(full)), replace=False)); known = ~np.isnan(B[pick])
    return pick, B[pick], known & (r.random(known.shape) < .5), known


def _facts(d):
    return "\n".join(f"{n}: {t}" for n, t in zip(d.names, d.texts))


def statements_prompt(subject, facts, links, extra=""):
    return (f"{RULES}{extra}\nEach line below is `name: fact` about {subject}.\n\n{facts}\n\n"
            f"Write one JSON object with two keys:\n"
            f'"prices": an object giving, for EVERY name above, your probability that the fact is true.\n'
            f'"links": a list of about {links} conditional probabilities [target, condition, p], meaning P(target is true | condition is true) = p. '
            "Use names exactly as written. Choose the pairs yourself: cover every fact at least once, and prefer relationships that are strong, or that a careful analyst would want to know. "
            "Do not repeat a pair in the other direction.\n")


def pairs_prompt(subject, facts, pairs, extra=""):
    """Both sides of every link, so the same answers can be read as levels P(a | b), P(a | not b) or as an odds ratio."""
    return (f"{RULES}{extra}\nEach line below is `name: fact` about {subject}.\n\n{facts}\n\n"
            f"Write one JSON object with two keys:\n"
            f'"prices": an object giving, for EVERY name above, your probability that the fact is true.\n'
            f'"pairs": a list of about {pairs} entries [a, b, p_if, p_if_not]: p_if is your probability that a is true when b is true, and p_if_not is your probability that a is true when b is false. '
            "Use names exactly as written. Choose the pairs yourself: cover every fact at least once, and prefer relationships that are strong, or that a careful analyst would want to know. "
            "Do not repeat a pair in the other direction.\n")


def pairs(out):
    """Prompts for the odds-ratio test: ``{name}_pairs.txt``."""
    os.makedirs(out, exist_ok=True)
    for name, k in (("nhanes", 330), ("gss", 380), ("days", 180)):
        d = days.load() if name == "days" else people.load(name); open(os.path.join(out, f"{name}_pairs.txt"), "w").write(pairs_prompt(d.population, _facts(d), k))


def main(out):
    os.makedirs(out, exist_ok=True); w = lambda f, s: open(os.path.join(out, f), "w").write(s); index = {}
    for name, links in (("nhanes", 330), ("gss", 380), ("days", 180)):
        d = days.load() if name == "days" else people.load(name); lit = lambda i, v: f"{d.names[i]}={'yes' if v else 'no'}"
        w(f"{name}_statements.txt", statements_prompt(d.population, _facts(d), links)); body = []; index[name] = {}
        if name != "days":
            q = questions(d); flat = [x for k in q for x in q[k]]; index[name]["questions"] = flat
            body.append("PART 1. Key \"part1\": a list of " + str(len(flat)) + " probabilities, in order, that the target is true given the listed facts.\n" + "\n".join(f"{j + 1}. {d.names[t]} given {', '.join(lit(*c) for c in cs)}" for j, (t, cs) in enumerate(flat)))
        pick, X, show, known = reveals(d, 8); rows = []; index[name]["reveal_rows"] = pick.tolist()
        for j in range(len(pick)):
            hid = np.flatnonzero(known[j] & ~show[j])
            rows.append(f"CASE {j + 1}\nKnown: {', '.join(lit(i, X[j, i]) for i in np.flatnonzero(show[j]))}\nPredict: {', '.join(d.names[i] for i in hid)}")
        body.append(f"PART 2. Key \"part2\": a list of {len(pick)} objects, one per case. Each case is one separate {'trading day' if name == 'days' else 'person'}; use all its known facts together. Each object gives, for every name under Predict, your probability that the fact is true.\n\n" + "\n\n".join(rows))
        w(f"{name}_ask.txt", f"{RULES}\nEach line below is `name: fact` about {d.population}.\n\n{_facts(d)}\n\nAnswer with one JSON object.\n\n" + "\n\n".join(body) + "\n")
    lv = {t: days.daily(t, "2026-10-20", "2026-10-30")[-1][1] for t in {v[2][1] for v in QUESTIONS.values() if v[2][0] == "px"}}
    texts = {n: t.replace("{p}", f"{lv[res[1]]:,.4g}" if res[0] == "px" and lv[res[1]] < 1000 else f"{lv[res[1]]:,.0f}" if res[0] == "px" else "") for n, (_, t, res) in QUESTIONS.items()}
    json.dump(texts, open(os.path.join(HERE, "month_texts.json"), "w"), indent=0)
    w("month_statements.txt", statements_prompt("the world between 1 November and 15 December 2026", "\n".join(f"{n}: {t}" for n, t in texts.items()), 330, "Answer as of 31 October 2026: treat everything after that date as unknown.\n"))
    json.dump(index, open(os.path.join(HERE, "ask_index.json"), "w"))


def month_ask(out):
    """After annotation: one prompt per half of the month's outcomes.  Different forecasters must get A and B, or the halves leak."""
    from .run import month_halves
    texts = json.load(open(os.path.join(HERE, "month_texts.json"))); o = json.load(open(os.path.join(HERE, "month_outcomes.json"))); names = [k for k in QUESTIONS if o[k]["answer"] is not None]
    for h, show in zip("AB", month_halves(names)):
        known = "\n".join(f"{'YES' if o[k]['answer'] else 'NO '} {texts[k]}" for k, s in zip(names, show) if s); ask = "\n".join(f"{k}: {texts[k]}" for k, s in zip(names, show) if not s)
        open(os.path.join(out, f"month_ask{h}.txt"), "w").write(f"{RULES}\nQuestions about the world between 1 November and 15 December 2026. These outcomes are already known (YES = it happened):\n\n{known}\n\n"
            f"Using those outcomes together with what you know, give your probability that each statement below is true (`name: statement`):\n\n{ask}\n\nAnswer with one JSON object: name -> probability, for every name in this second list.\n")


if __name__ == "__main__":
    {"month_ask": month_ask, "pairs": pairs}.get(" ".join(sys.argv[2:]), main)(sys.argv[1])
