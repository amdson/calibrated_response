"""Do many weak, very plausible statements improve one final prediction?

    python -m benchmarks.real_world.weak gss opus            # scores, solver against every rival
    python -m benchmarks.real_world.weak gss opus stack      # error as statements are added
    python -m benchmarks.real_world.weak prompts OUTDIR      # prompts for a new forecaster

A question is P(target | 3 or 4 facts about a person), scored against the share in a real survey.  The forecaster
writes about 30 ranges per question, each one about a smaller quantity and each 90% likely to hold the truth.  The
solver sees those ranges only.  Rivals: direct answers, reasoned answers, and the statement writer's own final answer.
``nhanes`` (24 questions) chose the settings; ``gss`` (48 questions) ran once with them frozen.
"""
from __future__ import annotations

import itertools
import json
import os
import re
import sys

import numpy as np
from scipy.optimize import minimize

from . import people

ANSWERS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "answers", "weak")
TAG = {"nhanes": "N", "gss": "G"}
WIDTH = 4.                                              # frozen on nhanes: every stated range counts as this many times wider
lg = lambda p: np.log(p) - np.log1p(-np.asarray(p, float))
sg = lambda z: 1 / (1 + np.exp(-np.asarray(z, float)))
clip = lambda p: np.clip(np.asarray(p, float), .005, .995)


def kl(truth, p):
    """Millinats lost by forecasting p when the true share is ``truth``."""
    p = clip(p); return 1000 * (truth * np.log(truth / p) + (1 - truth) * np.log((1 - truth) / (1 - p)))


def parse(quantity):
    """``P(a)``, ``P(a | b, not c)`` or ``OR(a, b)`` -> (kind, [(name, 0/1)], [(name, 0/1)])."""
    lits = lambda z: [(k[4:].strip(), 0) if k.startswith("not ") else (k, 1) for k in (u.strip() for u in z.split(",")) if k]
    q = re.sub(r"\s+", " ", quantity.strip()); m = re.fullmatch(r"P\(([^|]+?)(?:\|(.+))?\)", q)
    if m:
        return "P", lits(m[1]), lits(m[2] or "")
    m = re.fullmatch(r"OR\(([^,|]+),([^,|]+)\)", q)
    if not m:
        raise ValueError(f"cannot read {quantity!r}")
    return "OR", lits(m[1]), lits(m[2])


def solve(target, given, statements, width=WIDTH):
    """Exact maximum entropy over every yes/no combination -> P(target | given).

    Each statement ``(kind, A, B, low, high)`` pulls its quantity to the middle of the range, in log-odds (or log odds
    ratio), with sd = range / 3.29 x ``width``.
    """
    names = [target] + [k for k, _ in given]
    for _, A, B, *_ in statements:
        names += [k for k, _ in A + B if k not in names]
    if len(names) > 15:
        raise ValueError("too many facts to enumerate")
    S = np.array(list(itertools.product([0, 1], repeat=len(names))), np.int8); ix = {k: i for i, k in enumerate(names)}; feats, where = [], {}
    holds = lambda L: np.all([S[:, ix[k]] == v for k, v in L], 0) if L else np.ones(len(S), bool)

    def feature(L):
        key = tuple(sorted(set(L)))
        if key not in where:
            where[key] = len(feats); feats.append(holds(L).astype(float))
        return where[key]

    feature([])
    I = np.array([(feature(A + B), feature(A), feature(B)) for _, A, B, *_ in statements]).T
    X = np.stack(feats, 1); is_p = np.array([s[0] == "P" for s in statements]); lo, hi = np.array([s[3:5] for s in statements], float).T; eps = 1e-7
    L = np.where(is_p, lg(np.clip(lo, .001, .998)), np.log(np.clip(lo, .01, None))); H = np.where(is_p, lg(np.clip(hi, .002, .999)), np.log(np.clip(hi, .011, None)))
    L = np.minimum(L, H - .05); mid, sd = (L + H) / 2, np.maximum((H - L) / 3.29, .05) * width

    def objective(theta):
        z = X @ theta; top = z.max(); p = np.exp(z - top); Z = p.sum(); p /= Z; logp = z - top - np.log(Z); m = p @ X; ab, a, b = m[I[0]], m[I[1]], m[I[2]]
        c11, c01, c10, c00 = ab + eps, np.maximum(b - ab, 0) + eps, np.maximum(a - ab, 0) + eps, np.maximum(1 - a - b + ab, 0) + eps
        y = np.log(c11 / c01) + np.where(is_p, 0, np.log(c00 / c10)); d = (y - mid) / sd; u = d / sd; g = np.zeros(X.shape[1])
        np.add.at(g, I[0], u * (1 / c11 + 1 / c01 + np.where(is_p, 0, 1 / c00 + 1 / c10)))
        np.add.at(g, I[2], u * (-1 / c01 - np.where(is_p, 0, 1 / c00))); np.add.at(g, I[1], u * np.where(is_p, 0, -1 / c00 - 1 / c10))
        v = X @ (theta + g); return p @ logp + .5 * (d * d).sum(), X.T @ (p * (v - p @ v))

    r = minimize(objective, np.zeros(X.shape[1]), jac=True, method="L-BFGS-B", options=dict(maxiter=1500, maxfun=2500, ftol=1e-11, gtol=1e-6))
    z = X @ r.x; p = np.exp(z - z.max()) * holds(given); return float((p * S[:, 0]).sum() / p.sum())


class Answers:
    """Everything one forecaster said about one world, in question order."""

    def __init__(self, world, who):
        read = lambda f: json.load(open(os.path.join(ANSWERS, f"{f}.json")))
        self.questions = [q | {"given": [tuple(g) for g in q["given"]]} for q in read("questions")[world]]; keys = [f"{TAG[world]}{i + 1}" for i in range(len(self.questions))]
        self.truth = np.array([q["truth"] for q in self.questions]); known = set(people.load(world).names); written = {}
        for b in range(1, 1 + (len(keys) + 11) // 12):
            written |= read(f"{who}_{world}_statements{b}")
        self.direct = np.array([[d[k] for k in keys] for d in (read(f"{who}_direct{r}") for r in (1, 2, 3))], float)
        self.reasoned = np.array([[d[k]["p"] for k in keys] for d in (read(f"{who}_reasoned{r}") for r in (1, 2, 3))], float)
        self.final = np.array([written[k]["final"] for k in keys], float); self.dropped = 0; self.statements = []
        for q, k in zip(self.questions, keys):
            names, out = {q["target"]} | {n for n, _ in q["given"]}, []
            for z in written[k]["statements"]:
                try:
                    kind, A, B = parse(z[0]); lo, hi = sorted(map(float, z[1:3])); use = {n for n, _ in A + B}
                except (ValueError, TypeError, IndexError):
                    self.dropped += 1; continue
                if not use <= known or len(A) != 1 or len(B) > 2 or len(use) != 1 + len(B) or hi <= 0 or (kind == "P" and hi > 1) or len(names | use) > 13:
                    self.dropped += 1; continue             # unknown name, more than two conditions, or too many helpers
                names |= use; out.append((kind, A, B, lo, hi))
            self.statements.append(out)

    def solver(self, statements=None):
        return np.array([solve(q["target"], q["given"], s) for q, s in zip(self.questions, statements or self.statements)])


def compare(world, who):
    a = Answers(world, who); average = lambda P: sg(lg(clip(P)).mean(0)); ours = a.solver(); e0 = kl(a.truth, ours)
    rows = {"base rate only": kl(a.truth, [q["base"] for q in a.questions]), "one direct answer": np.mean([kl(a.truth, d) for d in a.direct], 0), "three direct answers averaged": kl(a.truth, average(a.direct)),
            "one reasoned answer": np.mean([kl(a.truth, d) for d in a.reasoned], 0), "three reasoned answers averaged": kl(a.truth, average(a.reasoned)), "statement writer's own final": kl(a.truth, a.final)}
    print(f"== {who} on {world}: {len(ours)} questions, {np.mean([len(s) for s in a.statements]):.0f} statements each ({a.dropped} dropped). Error in millinats, lower is better\n{'solver, weak statements only':34s}{e0.mean():7.1f}")
    for k, e in rows.items():
        d = e0 - e; print(f"{k:34s}{e.mean():7.1f}   solver minus this {d.mean():+6.1f} ± {d.std(ddof=1) / len(d) ** .5:.1f}")
    return e0, rows


def stack(world, who, sizes=(5, 10, 20, None), repeats=3):
    a = Answers(world, who); out = {}
    for n in sizes:
        e = [kl(a.truth, a.solver([[s[j] for j in np.random.default_rng(100 * r + i).permutation(len(s))[:n]] for i, s in enumerate(a.statements)])).mean() for r in range(repeats if n else 1)]
        out[n] = float(np.mean(e)); print(f"{who} on {world}, {n or 'all'} statements: {out[n]:.1f}", flush=True)
    return out


def make_questions(world, count, seed=7):
    """Facts copied from random people.  Kept if they move the target by .6 log-odds in one half of the sample; the other half gives the truth."""
    d = people.load(world); B, w = d.B, d.w; half = np.random.default_rng(5).random(len(B)) < .5; r = np.random.default_rng(seed); out, used = [], {}

    def share(t, given, rows):
        m = rows & ~np.isnan(B[:, t])
        for i, v in given:
            m &= B[:, i] == v
        return (B[m, t] * w[m]).sum() / w[m].sum() if m.any() else np.nan, int(m.sum())

    while len(out) < count:
        x = B[r.integers(len(B))]; ok = np.flatnonzero(~np.isnan(x)); c = r.choice(ok, r.choice([3, 4]) + 1, replace=False); t, c = c[0], c[1:]
        if x[c].sum() < 2 or used.get(t, 0) >= 2:
            continue
        given = [(i, x[i]) for i in c]; (a, na), (b, nb) = share(t, given, half), share(t, given, ~half)
        if min(na, nb) < 300 or not .03 < a < .97 or abs(lg(a) - lg(share(t, [], half)[0])) < .6:
            continue
        used[t] = used.get(t, 0) + 1; out.append(dict(target=d.names[t], given=[(d.names[i], int(v)) for i, v in given], truth=float(np.clip(b, .004, .996)), base=float(share(t, [], ~half)[0]), n=nb))
    return out


RULES = ("Work only from your own knowledge and judgement. Do not search, browse, run code or open any file other than this one. "
         "Your probabilities are scored against the real survey data with log loss, so avoid careless 0s and 1s.\n")
STATEMENTS = """Each line below is `name: fact` about {pop}.

{facts}

Below are {k} questions. Each asks for one probability: the share of people for whom the target is true, among people for whom all the listed facts hold (`not x` means fact x is false).

{questions}

For EACH question, first write about 30 weak statements that would help someone else work out the answer, and only then your own final answer.

A statement is a list [quantity, low, high]: a range that you are about 90% sure contains the true value. A quantity is one of
- "P(a)", the share of people for whom a is true
- "P(a | b)" or "P(a | b, not c)", the share among people who meet one or two conditions
- "OR(a, b)", the odds ratio between two facts: 1 means unrelated, above 1 means they go together, below 1 means they go against each other
where a, b and c are names from the list above, written exactly as they appear.

Rules for the statements:
- Each one must be very plausibly true. A wide range you are confident in is better than a narrow one you are not. Many weak statements that each help a little are the goal.
- Judge each one separately, from what you know about that quantity. Do not work backwards from a final answer.
- Cover the base rates of the target and of every given fact, the link between the target and each given fact, the links among the given facts themselves, and anything else that helps. You may bring in up to 5 other names from the list as helpers.
- Never state the target given more than two facts.

Write one JSON object with a key for each question ("{first}" and so on). Each value is an object with "statements": the list of [quantity, low, high], and then "final": your own probability for the question.
"""


def prompts(out):
    Q = json.load(open(os.path.join(ANSWERS, "questions.json"))); os.makedirs(out, exist_ok=True); groups = []
    ask = lambda t, i, q: f"{t}{i + 1}. P({q['target']} | {', '.join(('' if v else 'not ') + k for k, v in q['given'])})"
    write = lambda f, s: open(os.path.join(out, f), "w").write(f"{RULES}\n{s}")
    for world, t in TAG.items():
        d = people.load(world); facts = "\n".join(f"{n}: {x}" for n, x in zip(d.names, d.texts)); lines = [ask(t, i, q) for i, q in enumerate(Q[world])]
        groups.append(f"GROUP {len(groups) + 1}. Each line below is `name: fact` about {d.population}.\n\n{facts}\n\nQuestions {t}1 to {t}{len(lines)}:\n" + "\n".join(lines))
        for b in range(0, len(lines), 12):
            write(f"{world}_statements{b // 12 + 1}.txt", STATEMENTS.format(pop=d.population, facts=facts, k=len(lines[b:b + 12]), first=f"{t}{b + 1}", questions="\n".join(lines[b:b + 12])))
    intro = "There are two groups of facts and questions. Each question asks for one probability: the share of people for whom the target is true, among people for whom all the listed facts hold (`not x` means fact x is false).\n\n" + "\n\n".join(groups)
    write("direct.txt", f"{intro}\n\nAnswer every question. Write one JSON object: question number (such as \"N1\") -> probability.\n")
    write("reasoned.txt", f"{intro}\n\nAnswer every question. For each one, first reason in writing: the base rate, how each given fact moves it and by how much, and how far those facts overlap. Then give your probability. "
                          "Write one JSON object: question number (such as \"N1\") -> {\"reasoning\": two to four sentences, \"p\": probability}.\n")


if __name__ == "__main__":
    if sys.argv[1] == "prompts":
        prompts(sys.argv[2])
    else:
        (stack if "stack" in sys.argv else compare)(*sys.argv[1:3])
