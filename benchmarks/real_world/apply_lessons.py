"""Apply PC-benchmark and NHANES-tuned lessons to held-out real LLM data.

Evaluates frozen recipes (all settings chosen strictly on NHANES + synthetic PC
sweeps) on held-out real datasets:
  1. Full-joint ``pairs`` (``gss`` D=128, ``days`` D=59 post-cutoff):
     - Both-arms ``OR(a, b)`` via ``protocol.complements_to_odds_ratios``
     - Multi-LLM reliability-weighted combination via ``protocol.combine_estimates``
       (frozen NHANES weights: Opus ``prob_sd=0.3, link_sd=0.4``; Haiku ``1.2, 1.0``)
     - Solver comparison: ``maxent_gibbs`` (``outliers=0, link_prior=True, hold_rates=True``)
       vs ``maxent_smm (mixed, n_chains=2048)`` vs direct LLM answers
  2. Post-cutoff ``month`` (D=160 real events, one-sided ``statements``):
     - ``gibbs`` vs ``mixed (n_chains=2048)`` vs calibrated ``opus + haiku`` combination
       vs direct LLM answers
  3. Single-target ``weak`` statements (``gss`` 48 held-out questions):
     - Exact solver vs scalable EBM (``gibbs`` & ``mixed``) parity
     - Single-LLM vs multi-LLM raw-statement pooling vs calibrated posterior log-odds pool

Run:
    uv run python -u -m benchmarks.real_world.apply_lessons
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from calibrated_response.generation.protocol import (
    combine_estimates,
    complements_to_odds_ratios,
)
from calibrated_response.maxent_gibbs import fit as gibbs_fit
from calibrated_response.maxent_smm.term_solver import fit_terms
from calibrated_response.models.query import (
    ConditionalProbabilityEstimate,
    EqualityProposition,
    OddsRatioEstimate,
    ProbabilityEstimate,
)
from calibrated_response.models.variable import BinaryVariable

from . import days, pairs as rw_pairs, people, run as rw_run, weak
from .elicit import HERE, reveals
from .engines import estimates, pairwise, repair
from .score import Counter, Truth, boot, kl, logit, logloss, reveal, sig

OUT_PATH = Path(__file__).resolve().parents[1] / "results" / "real_world_lessons.json"

# Frozen reliability weights calibrated strictly on NHANES (never touched held-out sets)
FROZEN_SPEC = {
    "opus": {"prob_sd": 0.3, "link_sd": 0.4},
    "haiku": {"prob_sd": 1.2, "link_sd": 1.0},
}
CLIP = lambda p: float(np.clip(p, 0.01, 0.99))


def _save(results: dict, out_path: Path | None = None):
    p = out_path or OUT_PATH
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(f"{p.name}.{os.getpid()}.tmp")
    with open(tmp, "w") as f:
        json.dump(results, f, indent=2, default=float)
    tmp.replace(p)


def _pairs_to_arm_estimates(names, prices, pair_list):
    """Build ProbabilityEstimate + both-arm ConditionalProbabilityEstimate objects."""
    yes = lambda nm, v=True: EqualityProposition(variable=nm, value=v)
    ests = [
        ProbabilityEstimate(id=f"p_{i}", proposition=yes(nm), probability=CLIP(prices[nm]))
        for i, nm in enumerate(names)
        if nm in prices
    ]
    for k, (a, b, p1, p0) in enumerate(pair_list):
        ests.append(
            ConditionalProbabilityEstimate(
                id=f"c_{k}T", proposition=yes(a), conditions=[yes(b, True)], probability=CLIP(p1),
            )
        )
        ests.append(
            ConditionalProbabilityEstimate(
                id=f"c_{k}F", proposition=yes(a), conditions=[yes(b, False)], probability=CLIP(p0),
            )
        )
    return ests


def _extract_bw_from_energy(energy_fn, theta, n: int, pair_edges: list[tuple[int, int]]):
    """Read exact pairwise (b, W) off any binary pairwise EBM energy function."""
    batched_e = jax.jit(jax.vmap(energy_fn, in_axes=(None, 0)))
    U0 = np.zeros((1 + n + len(pair_edges), n), dtype=np.float32)
    for i in range(n):
        U0[1 + i, i] = 1.0
    for k, (i, j) in enumerate(pair_edges):
        U0[1 + n + k, i] = 1.0
        U0[1 + n + k, j] = 1.0
    E = np.asarray(batched_e(theta, jnp.asarray(U0)), dtype=np.float64)
    e0, ei, eij = E[0], E[1 : 1 + n], E[1 + n :]
    b = e0 - ei
    W = np.zeros((n, n), dtype=np.float64)
    for k, (i, j) in enumerate(pair_edges):
        w = ei[i] + ei[j] - e0 - eij[k]
        W[i, j] = w
        W[j, i] = w
    rng = np.random.default_rng(0)
    U_chk = rng.integers(0, 2, size=(16, n)).astype(np.float32)
    E_true = np.asarray(batched_e(theta, jnp.asarray(U_chk)), dtype=np.float64)
    E_quad = e0 - U_chk @ b - 0.5 * np.einsum("ci,ij,cj->c", U_chk, W, U_chk)
    return b, W, float(np.max(np.abs(E_true - E_quad)))


def _active_edges(ests, ix: dict[str, int]) -> list[tuple[int, int]]:
    edges = set()
    for e in ests:
        if e.estimate_type == "odds_ratio":
            i, j = ix[e.proposition_a.variable], ix[e.proposition_b.variable]
            edges.add((min(i, j), max(i, j)))
        elif e.estimate_type == "conditional_probability" and len(e.conditions) == 1:
            i, j = ix[e.proposition.variable], ix[e.conditions[0].variable]
            edges.add((min(i, j), max(i, j)))
    return sorted(edges)


def _fit_and_extract(V, E, ix, engine: str, *, seed: int = 0):
    t0 = time.time()
    n = len(V)
    if engine == "gibbs":
        f = gibbs_fit(V, E, outliers=0.0, link_prior=True, hold_rates=True, seed=seed)
        fit_sec = time.time() - t0
        b, W = pairwise(f, n)
        x = f.sample(200_000, seed=seed + 1) > 0.5
        tau = float(f.tau)
        err = 0.0
    elif engine == "mixed_2048":
        th, info = fit_terms(V, E, sampler="mixed", steps=400, n_chains=2048, seed=seed)
        fit_sec = time.time() - t0
        b, W, err = _extract_bw_from_energy(info["energy_fn"], th, n, _active_edges(E, ix))
        x = info["sample"](65_536, n_warmup=100, thin=2, seed=seed + 1) > 0.5
        tau = float("nan")
    else:
        raise ValueError(engine)
    jax.clear_caches()
    gc.collect()
    return dict(b=b, W=W, x=x, fit_sec=fit_sec, tau=tau, err=err)


def run_gss_pairs(results: dict):
    print("\n================ 1. HELD-OUT GSS PAIRS (D=128) ================", flush=True)
    d = people.load("gss")
    T = Truth(d)
    n = len(d.names)
    ix = {k: i for i, k in enumerate(d.names)}
    V = [BinaryVariable(name=nm, description=nm) for nm in d.names]
    _, X, show, known = reveals(d, 500, seed=31)
    hid = known & ~show
    _, X8, show8, known8 = reveals(d, 8)
    hid8 = known8 & ~show8

    po, pairs_o, _ = rw_pairs.load("opus", "gss", d.names)
    ph, pairs_h, _ = rw_pairs.load("haiku", "gss", d.names)
    p_o = np.array([po.get(k, 0.3) for k in d.names])
    p_h = np.array([ph.get(k, 0.3) for k in d.names])
    p_t = T.oracle[0]
    base_o = np.array([logloss(x[h], p_o[h]).mean() for x, h in zip(X, hid)])
    base_h = np.array([logloss(x[h], p_h[h]).mean() for x, h in zip(X, hid)])
    base_t = np.array([logloss(x[h], p_t[h]).mean() for x, h in zip(X, hid)])
    st_o = {frozenset((ix[a], ix[b])) for a, b, *_ in pairs_o}
    st_h = {frozenset((ix[a], ix[b])) for a, b, *_ in pairs_h}
    st_u = st_o | st_h

    eo_raw = _pairs_to_arm_estimates(d.names, po, pairs_o)
    eh_raw = _pairs_to_arm_estimates(d.names, ph, pairs_h)
    e_true_p = [
        ProbabilityEstimate(id=f"tp_{i}", proposition=EqualityProposition(variable=nm, value=True), probability=float(np.clip(p_t[i], 0.001, 0.999)), sd=0.15)
        for i, nm in enumerate(d.names)
    ]

    # Direct answers (8 cases) for reference
    direct_8 = {}
    for who, parr in (("opus", p_o), ("haiku", p_h)):
        a = json.load(open(os.path.join(HERE, "answers", f"{who}_gss_ask.json")))
        p2 = [rw_run.unwrap(c, [d.names[i] for i in np.flatnonzero(hid8[j])]) for j, c in enumerate(a["part2"])]
        h8 = [logloss(X8[j, i], float(p2[j].get(d.names[i], parr[i]))) for j in range(8) for i in np.flatnonzero(hid8[j])]
        w8 = np.concatenate([[j] * hid8[j].sum() for j in range(8)])
        direct_8[who] = float(np.mean([float(np.mean(np.array(h8)[w8 == j])) for j in range(8)]))
    print(f"  baselines: opus_base={base_o.mean():.1f} | haiku_base={base_h.mean():.1f} | true_base={base_t.mean():.1f} | direct8: opus={direct_8['opus']:.1f}, haiku={direct_8['haiku']:.1f}", flush=True)
    print(f"  pair counts: opus={len(pairs_o)}, haiku={len(pairs_h)}, overlap={len(st_o & st_h)}, union={len(st_u)}", flush=True)

    rows = []

    def score_and_log(label, m, base_ref, stated):
        c = Counter(m["x"])
        sng = float(kl(T.p1, c.p).mean())
        pk = float(np.mean([kl(t, c(*q)) for q, t in zip(T.sets["pairs"], T.answers["pairs"]) if frozenset((q[0], q[1][0][0])) not in stated]))
        t2 = float(np.mean([kl(t, c(*q)) for q, t in zip(T.sets["two"], T.answers["two"])]))
        t3 = float(np.mean([kl(t, c(*q)) for q, t in zip(T.sets["three"], T.answers["three"])]))
        hp = reveal(m["b"], m["W"], X, show, reps=8)
        per = np.array([logloss(x[h], p[h]).mean() for x, p, h in zip(X, hp, hid)])
        h8 = float(np.mean([logloss(x[h], p[h]).mean() for x, p, h in zip(X8, reveal(m["b"], m["W"], X8, show8, reps=64), hid8)]))
        g = boot(base_ref - per)
        row = dict(
            label=label, single=sng, pairs=pk, two=t2, three=t3,
            qkl=float(np.mean([sng, pk, t2, t3])),
            half=float(per.mean()), half8=h8, gain_mean=float(g[0]), gain_se=float(g[1]),
            fit_sec=m["fit_sec"], tau=m["tau"], bw_err=m["err"],
        )
        rows.append(row)
        print(
            f"  {label:44s} | sng={sng:4.1f} p={pk:4.1f} 2={t2:4.1f} 3={t3:4.1f} | "
            f"half={per.mean():5.1f} (8:{h8:5.1f}) gain={g[0]:+5.1f}±{g[1]:.1f} [{m['fit_sec']:4.0f}s]",
            flush=True,
        )
        results["gss_pairs"] = {"direct_8": direct_8, "base_opus": float(base_o.mean()), "base_haiku": float(base_h.mean()), "rows": rows}
        _save(results)

    # 1. Opus OR (gibbs vs mixed_2048)
    E_opus = combine_estimates([(eo_raw, FROZEN_SPEC["opus"])], convert_complements=True)
    score_and_log("opus OR [gibbs]", _fit_and_extract(V, E_opus, ix, "gibbs"), base_o, st_o)
    score_and_log("opus OR [mixed c=2048]", _fit_and_extract(V, E_opus, ix, "mixed_2048"), base_o, st_o)

    # 2. Haiku OR (gibbs vs mixed_2048) — note: Haiku answered GSS pairs backwards!
    E_haiku = combine_estimates([(eh_raw, FROZEN_SPEC["haiku"])], convert_complements=True)
    score_and_log("haiku OR (cal sd=1.0) [gibbs]", _fit_and_extract(V, E_haiku, ix, "gibbs"), base_h, st_h)
    E_haiku_04 = combine_estimates([(eh_raw, {"prob_sd": 0.3, "link_sd": 0.4})], convert_complements=True)
    score_and_log("haiku OR (sd=0.4) [gibbs]", _fit_and_extract(V, E_haiku_04, ix, "gibbs"), base_h, st_h)
    score_and_log("haiku OR (sd=0.4) [mixed c=2048]", _fit_and_extract(V, E_haiku_04, ix, "mixed_2048"), base_h, st_h)

    # 3. Multi-LLM (Opus + Haiku): equal vs frozen NHANES-calibrated!
    E_eq = combine_estimates(
        [(eo_raw, {"prob_sd": 0.3, "link_sd": 0.4}), (eh_raw, {"prob_sd": 0.3, "link_sd": 0.4})],
        convert_complements=True,
    )
    score_and_log("opus+haiku OR EQUAL [gibbs]", _fit_and_extract(V, E_eq, ix, "gibbs"), base_o, st_u)

    E_cal = combine_estimates(
        [(eo_raw, FROZEN_SPEC["opus"]), (eh_raw, FROZEN_SPEC["haiku"])],
        convert_complements=True,
    )
    score_and_log("opus+haiku OR FROZEN-CAL [gibbs]", _fit_and_extract(V, E_cal, ix, "gibbs"), base_o, st_u)
    score_and_log("opus+haiku OR FROZEN-CAL [mixed c=2048]", _fit_and_extract(V, E_cal, ix, "mixed_2048"), base_o, st_u)

    # 4. True/market base rates + Opus OR vs Opus+Haiku OR
    E_to = e_true_p + [e for e in E_opus if e.estimate_type != "probability"]
    E_toh = e_true_p + [e for e in E_cal if e.estimate_type != "probability"]
    score_and_log("TRUE prices + opus OR [gibbs]", _fit_and_extract(V, E_to, ix, "gibbs"), base_t, st_o)
    score_and_log("TRUE prices + opus+haiku OR CAL [gibbs]", _fit_and_extract(V, E_toh, ix, "gibbs"), base_t, st_u)


def run_days_pairs(results: dict):
    print("\n================ 2. HELD-OUT POST-CUTOFF DAYS PAIRS (D=59, 36 days) ================", flush=True)
    d = days.load()
    n = len(d.names)
    ix = {k: i for i, k in enumerate(d.names)}
    V = [BinaryVariable(name=nm, description=nm) for nm in d.names]
    X = np.repeat(d.B, 6, 0)
    show = np.random.default_rng(41).random(X.shape) < 0.5
    hid = ~show
    group = np.repeat(np.arange(len(d.B)), 6)
    _, X8, s8, k8 = reveals(d, 8)
    h8 = k8 & ~s8

    po, pairs_o, _ = rw_pairs.load("opus", "days", d.names)
    ph, pairs_h, _ = rw_pairs.load("haiku", "days", d.names)
    p_o = np.array([po.get(k, 0.3) for k in d.names])
    p_h = np.array([ph.get(k, 0.3) for k in d.names])
    per_fn = lambda P: np.array([logloss(X[group == g], P[group == g])[hid[group == g]].mean() for g in np.unique(group)])
    eight_fn = lambda P: float(np.mean([logloss(x[h], q[h]).mean() for x, q, h in zip(X8, P, h8)]))
    base_o = per_fn(np.tile(p_o, (len(X), 1)))
    base_h = per_fn(np.tile(p_h, (len(X), 1)))

    eo_raw = _pairs_to_arm_estimates(d.names, po, pairs_o)
    eh_raw = _pairs_to_arm_estimates(d.names, ph, pairs_h)

    # Direct answers (8 days)
    direct_8 = {}
    for who, parr in (("opus", p_o), ("haiku", p_h)):
        a = json.load(open(os.path.join(HERE, "answers", f"{who}_days_ask.json")))["part2"]
        a = [rw_run.unwrap(c, [d.names[i] for i in np.flatnonzero(h8[j])]) for j, c in enumerate(a)]
        z = np.array([[float(a[j].get(k, parr[i])) for i, k in enumerate(d.names)] for j in range(len(X8))])
        direct_8[who] = eight_fn(z)
    print(f"  baselines: opus_base={base_o.mean():.1f} | haiku_base={base_h.mean():.1f} | direct8: opus={direct_8['opus']:.1f}, haiku={direct_8['haiku']:.1f}", flush=True)

    rows = []

    def score_and_log(label, m, base_ref):
        sng = float(logloss(d.B, m["x"].mean(0)[None]).mean())
        per = per_fn(reveal(m["b"], m["W"], X, show, reps=16))
        ask8 = eight_fn(reveal(m["b"], m["W"], X8, s8, reps=64))
        g = boot(base_ref - per)
        row = dict(label=label, none=sng, half=float(per.mean()), half8=ask8, gain_mean=float(g[0]), gain_se=float(g[1]), fit_sec=m["fit_sec"], bw_err=m["err"])
        rows.append(row)
        print(f"  {label:44s} | none={sng:5.1f} half={per.mean():5.1f} (8:{ask8:5.1f}) gain={g[0]:+5.1f}±{g[1]:.1f} [{m['fit_sec']:3.0f}s]", flush=True)
        results["days_pairs"] = {"direct_8": direct_8, "base_opus": float(base_o.mean()), "base_haiku": float(base_h.mean()), "rows": rows}
        _save(results)

    E_opus = combine_estimates([(eo_raw, FROZEN_SPEC["opus"])], convert_complements=True)
    E_haiku_04 = combine_estimates([(eh_raw, {"prob_sd": 0.3, "link_sd": 0.4})], convert_complements=True)
    E_eq = combine_estimates(
        [(eo_raw, {"prob_sd": 0.3, "link_sd": 0.4}), (eh_raw, {"prob_sd": 0.3, "link_sd": 0.4})],
        convert_complements=True,
    )
    E_cal = combine_estimates(
        [(eo_raw, FROZEN_SPEC["opus"]), (eh_raw, FROZEN_SPEC["haiku"])],
        convert_complements=True,
    )

    score_and_log("opus OR [gibbs]", _fit_and_extract(V, E_opus, ix, "gibbs"), base_o)
    score_and_log("opus OR [mixed c=2048]", _fit_and_extract(V, E_opus, ix, "mixed_2048"), base_o)
    score_and_log("haiku OR (sd=0.4) [gibbs]", _fit_and_extract(V, E_haiku_04, ix, "gibbs"), base_h)
    score_and_log("haiku OR (sd=0.4) [mixed c=2048]", _fit_and_extract(V, E_haiku_04, ix, "mixed_2048"), base_h)
    score_and_log("opus+haiku OR EQUAL [gibbs]", _fit_and_extract(V, E_eq, ix, "gibbs"), base_o)
    score_and_log("opus+haiku OR FROZEN-CAL [gibbs]", _fit_and_extract(V, E_cal, ix, "gibbs"), base_o)
    score_and_log("opus+haiku OR FROZEN-CAL [mixed c=2048]", _fit_and_extract(V, E_cal, ix, "mixed_2048"), base_o)


def run_month_statements(results: dict):
    print("\n================ 3. HELD-OUT POST-CUTOFF MONTH (D=160, one-sided statements) ================", flush=True)
    from .month_questions import QUESTIONS

    o = json.load(open(os.path.join(HERE, "month_outcomes.json")))
    names = [k for k in QUESTIONS if o[k]["answer"] is not None]
    n = len(names)
    ix = {k: i for i, k in enumerate(names)}
    V = [BinaryVariable(name=nm, description=nm) for nm in names]
    B = np.array([[float(o[k]["answer"]) for k in names]])
    cluster = [QUESTIONS[k][0] for k in names]
    X = np.repeat(B, 60, 0)
    show = np.random.default_rng(41).random(X.shape) < 0.5
    hid = ~show
    XA = np.repeat(B, 2, 0)
    showA = rw_run.month_halves(names)
    hidA = ~showA

    po, lo, _ = rw_run.load_statements("opus", "month", names)
    ph, lh, _ = rw_run.load_statements("haiku", "month", names)
    p_o = np.array([po.get(k, 0.3) for k in names])
    p_h = np.array([ph.get(k, 0.3) for k in names])
    base_o_half = np.tile(p_o, (len(X), 1))
    base_h_half = np.tile(p_h, (len(X), 1))

    # Direct answers
    direct_ask = {}
    for who, parr in (("opus", p_o), ("haiku", p_h)):
        a = [json.load(open(os.path.join(HERE, "answers", f"{who}_month_ask{h}.json"))) for h in "AB"]
        a = [rw_run.unwrap(c, [names[i] for i in np.flatnonzero(hidA[j])]) for j, c in enumerate(a)]
        z = np.array([[float(a[j].get(k, parr[i])) for i, k in enumerate(names)] for j in range(2)])
        direct_ask[who] = float(np.mean([logloss(x[h], y[h]).mean() for x, y, h in zip(XA, z, hidA)]))
    print(f"  baselines: opus_half={logloss(X, base_o_half)[hid].mean():.1f} | haiku_half={logloss(X, base_h_half)[hid].mean():.1f} | direct_ask: opus={direct_ask['opus']:.1f}, haiku={direct_ask['haiku']:.1f}", flush=True)

    rows = []

    def score_and_log(label, m, base_half):
        none_l = float(logloss(B, m["x"].mean(0)[None]).mean())
        half_p = reveal(m["b"], m["W"], X, show, reps=16)
        L = logloss(X, half_p)
        D = np.where(hid, L - logloss(X, base_half), np.nan)
        q = np.nanmean(D, 0)
        g = np.array([q[[c == t for c in cluster]].sum() for t in sorted(set(cluster))])
        k = len(g)
        se = float(np.sqrt(k / (k - 1) * ((g - g.mean()) ** 2).sum()) / n)
        ask_p = reveal(m["b"], m["W"], XA, showA, reps=256)
        ask_l = float(np.mean([logloss(x[h], z[h]).mean() for x, z, h in zip(XA, ask_p, hidA)]))
        row = dict(label=label, none=none_l, half=float(L[hid].mean()), ask=ask_l, vs_base_mean=float(q.mean()), vs_base_se=se, fit_sec=m["fit_sec"], bw_err=m["err"])
        rows.append(row)
        print(f"  {label:44s} | none={none_l:5.1f} half={L[hid].mean():5.1f} ask={ask_l:5.1f} vs_p={q.mean():+6.1f}±{se:5.1f} [{m['fit_sec']:3.0f}s]", flush=True)
        results["month_statements"] = {"direct_ask": direct_ask, "rows": rows}
        _save(results)

    _, Eo = estimates(names, po, repair(po, lo), price_sd=0.3, link_sd=0.4)
    _, Eh = estimates(names, ph, repair(ph, lh), price_sd=0.3, link_sd=0.4)
    E_cal = combine_estimates(
        [(Eo, FROZEN_SPEC["opus"]), (Eh, FROZEN_SPEC["haiku"])],
        convert_complements=False,
    )

    score_and_log("opus stmt (fix,out=0) [gibbs]", _fit_and_extract(V, Eo, ix, "gibbs"), base_o_half)
    score_and_log("opus stmt (fix) [mixed c=2048]", _fit_and_extract(V, Eo, ix, "mixed_2048"), base_o_half)
    score_and_log("haiku stmt (fix,out=0) [gibbs]", _fit_and_extract(V, Eh, ix, "gibbs"), base_h_half)
    score_and_log("haiku stmt (fix) [mixed c=2048]", _fit_and_extract(V, Eh, ix, "mixed_2048"), base_h_half)
    score_and_log("opus+haiku stmt FROZEN-CAL [gibbs]", _fit_and_extract(V, E_cal, ix, "gibbs"), base_o_half)
    score_and_log("opus+haiku stmt FROZEN-CAL [mixed c=2048]", _fit_and_extract(V, E_cal, ix, "mixed_2048"), base_o_half)


def run_gss_weak(results: dict):
    print("\n================ 4. HELD-OUT GSS WEAK STATEMENTS (48 Qs) ================", flush=True)
    ao = weak.Answers("gss", "opus")
    ah = weak.Answers("gss", "haiku")
    truth = ao.truth
    avg_p = lambda P: weak.sg(weak.lg(weak.clip(P)).mean(0))

    po_exact = ao.solver()
    ph_exact = ah.solver()

    # Check scalable EBM parity (gibbs & mixed) on all 48 GSS opus questions!
    def weak_to_estimates(q, stmts, width=weak.WIDTH):
        names = [q["target"]] + [k for k, _ in q["given"]]
        for _, A, B, *_ in stmts:
            for k, _ in A + B:
                if k not in names:
                    names.append(k)
        V = [BinaryVariable(name=nm, description=nm) for nm in names]
        prop = lambda nm, v: EqualityProposition(variable=nm, value=bool(v))
        E = []
        for idx_s, (kind, A, B, lo, hi) in enumerate(stmts):
            is_p = (kind == "P")
            L = float(weak.lg(np.clip(lo, 0.001, 0.998))) if is_p else float(np.log(max(lo, 0.01)))
            H = float(weak.lg(np.clip(hi, 0.002, 0.999))) if is_p else float(np.log(max(hi, 0.011)))
            L = min(L, H - 0.05)
            mid = 0.5 * (L + H)
            sd = max((H - L) / 3.29, 0.05) * width
            if is_p and not B:
                E.append(ProbabilityEstimate(id=f"w{idx_s}", proposition=prop(*A[0]), probability=float(weak.sg(mid)), sd=sd))
            elif is_p:
                E.append(ConditionalProbabilityEstimate(id=f"w{idx_s}", proposition=prop(*A[0]), conditions=[prop(*c) for c in B], probability=float(weak.sg(mid)), sd=sd))
            else:
                E.append(OddsRatioEstimate(id=f"w{idx_s}", proposition_a=prop(*A[0]), proposition_b=prop(*B[0]), odds_ratio=float(np.exp(mid)), sd=sd))
        return names, V, E

    def eval_ebm_on_weak(ans_obj, engine: str, limit: int = 48):
        preds = []
        t0 = time.time()
        for qi in range(limit):
            q, ss = ans_obj.questions[qi], ans_obj.statements[qi]
            names, V, E = weak_to_estimates(q, ss)
            ix = {nm: i for i, nm in enumerate(names)}
            if engine == "gibbs":
                f = gibbs_fit(V, E, chains=4096, rounds=80, outliers=0.0, link_prior=False, hold_rates=False, seed=qi)
                X_s = f.sample(65_536, seed=qi + 100) > 0.5
            else:
                _, info = fit_terms(V, E, sampler="mixed", steps=300, n_chains=1024, seed=qi)
                X_s = info["sample"](32_768, n_warmup=80, thin=2, seed=qi + 100) > 0.5
            m = np.ones(len(X_s), dtype=bool)
            for nm, v in q["given"]:
                m &= (X_s[:, ix[nm]] == bool(v))
            p_t = float((X_s[m, 0].sum() + 0.5) / (m.sum() + 1.0)) if m.sum() > 0 else float(X_s[:, 0].mean())
            preds.append(p_t)
            jax.clear_caches()
        return np.array(preds), time.time() - t0

    # Fast exact check + posterior-level calibrated 80/20 pooling (frozen from NHANES)
    p_sol_8020 = weak.sg(0.8 * weak.lg(weak.clip(po_exact)) + 0.2 * weak.lg(weak.clip(ph_exact)))
    p_rea_8020 = weak.sg(0.8 * weak.lg(weak.clip(avg_p(ao.reasoned))) + 0.2 * weak.lg(weak.clip(avg_p(ah.reasoned))))
    p_fin_8020 = weak.sg(0.8 * weak.lg(weak.clip(ao.final)) + 0.2 * weak.lg(weak.clip(ah.final)))
    p_sol_5050 = weak.sg(0.5 * weak.lg(weak.clip(po_exact)) + 0.5 * weak.lg(weak.clip(ph_exact)))

    # Scalable Gibbs parity across all 48 GSS questions (opus) + mixed on first 16 Qs
    po_gibbs, t_g = eval_ebm_on_weak(ao, "gibbs", limit=48)
    po_mixed16, t_m = eval_ebm_on_weak(ao, "mixed", limit=16)

    summary = {
        "opus_exact": float(weak.kl(truth, po_exact).mean()),
        "opus_gibbs_48": float(weak.kl(truth, po_gibbs).mean()),
        "opus_gibbs_mae_vs_exact": float(np.mean(np.abs(po_gibbs - po_exact))),
        "opus_gibbs_sec": t_g,
        "opus_exact_16": float(weak.kl(truth[:16], po_exact[:16]).mean()),
        "opus_mixed_16": float(weak.kl(truth[:16], po_mixed16).mean()),
        "opus_mixed16_mae_vs_exact": float(np.mean(np.abs(po_mixed16 - po_exact[:16]))),
        "opus_mixed16_sec": t_m,
        "opus_3direct": float(weak.kl(truth, avg_p(ao.direct)).mean()),
        "opus_3reasoned": float(weak.kl(truth, avg_p(ao.reasoned)).mean()),
        "opus_final": float(weak.kl(truth, ao.final).mean()),
        "haiku_exact": float(weak.kl(truth, ph_exact).mean()),
        "haiku_3reasoned": float(weak.kl(truth, avg_p(ah.reasoned)).mean()),
        "haiku_final": float(weak.kl(truth, ah.final).mean()),
        "o+h_80_20_solver": float(weak.kl(truth, p_sol_8020).mean()),
        "o+h_50_50_solver": float(weak.kl(truth, p_sol_5050).mean()),
        "o+h_80_20_reasoned": float(weak.kl(truth, p_rea_8020).mean()),
        "o+h_80_20_final": float(weak.kl(truth, p_fin_8020).mean()),
    }
    diff_sol = weak.kl(truth, p_sol_8020) - weak.kl(truth, po_exact)
    diff_rea = weak.kl(truth, p_sol_8020) - weak.kl(truth, p_rea_8020)
    summary["o+h_80_20_solver_vs_opus_solver"] = [float(diff_sol.mean()), float(diff_sol.std(ddof=1) / np.sqrt(len(truth)))]
    summary["o+h_80_20_solver_vs_80_20_reasoned"] = [float(diff_rea.mean()), float(diff_rea.std(ddof=1) / np.sqrt(len(truth)))]

    for k, v in summary.items():
        print(f"  {k:36s}: {v}", flush=True)
    results["gss_weak"] = summary
    _save(results)


def run_metaculus_ebm(results: dict):
    """Evaluate OR-conversion + EBM solvers (gibbs & mixed) on real resolved Metaculus caches."""
    print("\n================ 5. REAL FUTURE EVENTS: METACULUS CACHES ================", flush=True)
    from pydantic import TypeAdapter
    from calibrated_response.generation.protocol import collapse_repeats
    from calibrated_response.models.query import EstimateUnion
    from calibrated_response.models.variable import ContinuousVariable

    root = Path(__file__).resolve().parents[2]
    ds = json.load(open(root / "metaculus" / "data" / "full_dataset.json"))
    by_key = {f"{q['id']}@{q.get('round_due_date', '')}": q for q in ds["questions"]}
    adapter = TypeAdapter(EstimateUnion)
    var_cls = {"BinaryVariable": BinaryVariable, "ContinuousVariable": ContinuousVariable}

    def deserialize(entry):
        vs = [var_cls[d["__class__"]].model_validate({k: v for k, v in d.items() if k != "__class__"}) for d in entry["variables"]]
        es = [adapter.validate_python(d) for d in entry["estimates"]]
        return vs, es

    def direct_p(ests):
        for e in ests:
            if e.estimate_type == "probability" and e.proposition.variable == "target" and e.relation == "eq":
                return float(e.probability if e.proposition.value else 1.0 - e.probability)
        return None

    def score_preds(y_arr, p_arr, d_arr):
        y = np.asarray(y_arr, float)
        p = np.clip(np.asarray(p_arr, float), 1e-3, 1.0 - 1e-3)
        d = np.clip(np.asarray(d_arr, float), 1e-3, 1.0 - 1e-3)
        b_p = (p - y) ** 2
        b_d = (d - y) ** 2
        ll_p = -1e3 * (y * np.log(p) + (1 - y) * np.log(1 - p))
        ll_d = -1e3 * (y * np.log(d) + (1 - y) * np.log(1 - d))
        db = b_p - b_d
        dl = ll_p - ll_d
        return dict(
            n=len(y),
            brier=float(b_p.mean()),
            direct_brier=float(b_d.mean()),
            d_brier=float(db.mean()),
            d_brier_se=float(db.std(ddof=1) / np.sqrt(len(y))),
            ll_mnat=float(ll_p.mean()),
            direct_ll_mnat=float(ll_d.mean()),
            d_ll=float(dl.mean()),
            d_ll_se=float(dl.std(ddof=1) / np.sqrt(len(y))),
            mean_abs_move=float(np.mean(np.abs(p - d))),
        )

    out_meta = {}
    cache_specs = [
        ("v1x2_29", root / "metaculus" / "caches" / "v1x2" / "llm_cache_v1x2.json", ("gibbs_cond", "gibbs_or", "mixed_cond", "mixed_or")),
        ("full_147", root / "metaculus" / "caches" / "full" / "llm_cache_full.json", ("gibbs_cond", "gibbs_or", "mixed_or")),
    ]

    for cname, cpath, arms in cache_specs:
        cache = json.load(open(cpath))
        items = [(k, cache[k], float(by_key[k]["resolved_to"])) for k in sorted(cache) if k in by_key and by_key[k].get("resolved_to") is not None]
        print(f"\n  -- Cache {cname}: {len(items)} resolved future questions --", flush=True)
        out_meta[cname] = {}
        for arm in arms:
            use_or = arm.endswith("_or")
            use_mixed = arm.startswith("mixed_")
            ys, ps, ds_arr, errs, n_or_conv = [], [], [], 0, 0
            t0 = time.time()
            for qi, (k, entry, y) in enumerate(items):
                vs, es = deserialize(entry)
                dp = direct_p(es)
                if dp is None:
                    continue
                es_c = collapse_repeats(es)
                if use_or:
                    es_use = complements_to_odds_ratios(es_c, default_sd=0.4)
                    n_or_conv += sum(1 for e in es_use if e.estimate_type == "odds_ratio")
                else:
                    es_use = es_c
                try:
                    if use_mixed:
                        _, info = fit_terms(vs, es_use, sampler="mixed", steps=300, n_chains=1024, seed=qi)
                        X_s = info["sample"](16_384, n_warmup=80, thin=2, seed=qi + 100)
                        p_hat = float(np.mean(X_s[:, 0] > 0.5))
                    else:
                        f = gibbs_fit(vs, es_use, chains=4096, rounds=80, outliers=0.0, link_prior=True, hold_rates=True, seed=qi)
                        X_s = f.sample(32_768, seed=qi + 100)
                        p_hat = float(np.mean(X_s[:, 0] > 0.5))
                    ys.append(y)
                    ps.append(p_hat)
                    ds_arr.append(dp)
                except Exception as exc:
                    errs += 1
                if (qi + 1) % 25 == 0:
                    jax.clear_caches()
                    gc.collect()
            jax.clear_caches()
            gc.collect()
            sc = score_preds(ys, ps, ds_arr)
            # Also score 50/50 log-odds blend of solver + direct (post-processing lesson)
            p_blend = sig(0.5 * logit(np.clip(ps, 1e-3, 1 - 1e-3)) + 0.5 * logit(np.clip(ds_arr, 1e-3, 1 - 1e-3)))
            sc_b = score_preds(ys, p_blend, ds_arr)
            sc["blend50_brier"] = sc_b["brier"]
            sc["blend50_d_brier"] = sc_b["d_brier"]
            sc["blend50_d_brier_se"] = sc_b["d_brier_se"]
            sc["blend50_ll"] = sc_b["ll_mnat"]
            sc["blend50_d_ll"] = sc_b["d_ll"]
            sc["n_or_converted"] = n_or_conv
            sc["errors"] = errs
            sc["sec"] = time.time() - t0
            out_meta[cname][arm] = sc
            print(
                f"    {arm:12s} | n={sc['n']:3d} err={errs} ORs={n_or_conv:3d} | "
                f"Brier={sc['brier']:.4f} (dir={sc['direct_brier']:.4f}, d={sc['d_brier']:+.4f}±{sc['d_brier_se']:.4f}) | "
                f"LL={sc['ll_mnat']:.1f} (d={sc['d_ll']:+.1f}±{sc['d_ll_se']:.1f}) | "
                f"blend50 Brier={sc_b['brier']:.4f} ({sc_b['d_brier']:+.4f}) [{sc['sec']:.0f}s]",
                flush=True,
            )
            results["metaculus"] = out_meta
            _save(results)


def main():
    global OUT_PATH
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--section",
        choices=["gss_pairs", "days_pairs", "month", "gss_weak", "days_weak", "metaculus", "all"],
        default="all",
    )
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    if args.out:
        OUT_PATH = Path(args.out)

    results = {}
    if args.section in ("gss_pairs", "all"):
        run_gss_pairs(results)
    if args.section in ("days_pairs", "days_weak", "all"):
        run_days_pairs(results)
    if args.section in ("month", "all"):
        run_month_statements(results)
    if args.section in ("gss_weak", "days_weak", "all"):
        run_gss_weak(results)
    if args.section in ("metaculus", "all"):
        run_metaculus_ebm(results)
    print(f"\nAll held-out validations saved -> {OUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
