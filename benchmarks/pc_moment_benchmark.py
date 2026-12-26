"""Probabilistic-Circuit -> Finite-Sample Moments -> EBM Reconstruction Benchmark.

Clean, self-contained benchmark for evaluating EBM solvers and samplers:
  1. Construct a structured, spiky ``calibrated_response.pc.Circuit`` as the
     true joint distribution ``p*`` (exact analytical probabilities & moments).
  2. Draw ``N_obs`` finite sample observations ``X_obs ~ p*`` (producing
     realistic, naturally correlated finite-sample moment errors controlled by
     a single knob ``N_obs``).
  3. Derive empirical moment statements strictly from ``X_obs`` (sweeping
     number of constraints, statement variety, and ``N_obs``).
  4. Fit each EBM engine (``mixed``, ``hmc``, ``gibbs_plain``, ``gibbs_reg``)
     and score with ONE single, proper, interpretable headline metric:

     ``QueryKL`` — mean Bernoulli KL(p*(q) || q_hat(q)) in millinats across a
     balanced held-out battery of marginal, 1-condition, and 2-condition
     queries whose truth ``p*(q)`` is computed *analytically* by the circuit
     (zero MC truth noise; 0 = exact reconstruction).
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import jax
import jax.numpy as jnp
import numpy as np

from calibrated_response.maxent_gibbs import fit as gibbs_fit
from calibrated_response.maxent_smm.term_solver import fit_terms
from calibrated_response.models.query import (
    ConditionalExpectationEstimate,
    ConditionalProbabilityEstimate,
    CorrelationEstimate,
    EqualityProposition,
    ExpectationEstimate,
    InequalityProposition,
    OddsRatioEstimate,
    ProbabilityEstimate,
)
from calibrated_response.models.variable import BinaryVariable, ContinuousVariable
from calibrated_response.pc.circuit import Circuit, VarSpec
from calibrated_response.pc.sampling import sample as pc_sample

OUT_DIR = Path("benchmarks/results/pc_moment_benchmark")
OUT_DIR.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# 1. Structured Probabilistic Circuit Truth Generator
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class StratumSpec:
    name: str
    n_topics: int
    bin_per_topic: int
    cont_per_topic: int
    C: int = 8
    K: int = 3
    R: int = 4
    w_scale: float = 3.0       # sum-weight sharpness (strong latent regimes)
    diag_boost: float = 1.8    # aligns component indices down subtrees -> rich correlation
    cross_swap: float = 0.15   # fraction of vars swapped across topics in extra reps


STRATA: dict[str, StratumSpec] = {
    "S1_small_bin": StratumSpec(
        name="S1_small_bin", n_topics=2, bin_per_topic=6, cont_per_topic=0,
        C=8, K=2, R=4, w_scale=3.2, diag_boost=2.0, cross_swap=0.18,
    ),
    "S2_med_mixed": StratumSpec(
        name="S2_med_mixed", n_topics=3, bin_per_topic=7, cont_per_topic=3,
        C=8, K=3, R=4, w_scale=3.2, diag_boost=2.0, cross_swap=0.15,
    ),
    "S3_large_mixed": StratumSpec(
        name="S3_large_mixed", n_topics=8, bin_per_topic=8, cont_per_topic=2,
        C=6, K=3, R=3, w_scale=3.2, diag_boost=2.0, cross_swap=0.12,
    ),
}


@dataclass
class PCWorld:
    spec: StratumSpec
    seed: int
    circuit: Circuit
    params: dict
    variables: list
    var_names: list[str]
    is_binary: np.ndarray
    topic_of: np.ndarray
    # Events: (var_idx, threshold_or_None) -> True iff x > (0.5 if None else thr)
    events: list[tuple[int, Optional[float]]]
    ev_var: np.ndarray
    ev_topic: np.ndarray
    # Exact analytical query battery: list of (target_ev, [cond_evs], true_prob, kind)
    # kind in {"marg", "pair", "triple"}
    queries: list[tuple[int, list[int], float, str]]
    exact_ev_p: np.ndarray
    meta: dict = field(default_factory=dict)


def _topic_orders(n_topics: int, topic_size: int, R: int, cross_swap: float, rng) -> list[list[int]]:
    n_vars = n_topics * topic_size
    orders = []
    for r in range(R):
        t_perm = np.arange(n_topics) if r == 0 else rng.permutation(n_topics)
        order = []
        for t in t_perm:
            block = np.arange(t * topic_size, (t + 1) * topic_size)
            if r > 0:
                block = rng.permutation(block)
            order.extend(block.tolist())
        # Mild cross-topic swaps in extra repetitions for realistic cross-topic coupling
        if r >= 2 and cross_swap > 0 and n_topics > 1:
            n_swaps = max(1, int(0.5 * cross_swap * n_vars))
            for _ in range(n_swaps):
                i, j = rng.choice(n_vars, size=2, replace=False)
                order[i], order[j] = order[j], order[i]
        orders.append(order)
    return orders


def _init_structured_params(circuit: Circuit, spec: StratumSpec, rng) -> dict:
    """Initialize regime-structured PC weights with coherent multi-factor regimes.

    Each circuit state c in 0..C-1 encodes a latent regime vector (macro +
    topic + sub-regime bits) shared coherently across repetitions so different
    repetitions enrich higher-order interactions instead of canceling pairwise
    correlations. Gaussians stay safely inside [16, 84] (<0.05% boundary clip).
    """
    p = {}
    C, K, D = circuit.C, circuit.K, circuit.n_vars

    # Latent regime embedding for the C circuit states: (C, 3) in {-1, +1}
    # dim 0 = macro factor, dim 1 = primary topic regime, dim 2 = sub-topic regime
    bits = np.array(
        [[(c >> 0) & 1, (c >> 1) & 1, (c >> 2) & 1] for c in range(C)],
        dtype=np.float32,
    ) * 2.0 - 1.0  # (C, 3)

    # Per-variable latent loadings (shared across R repetitions so reps don't cancel!)
    var_load = np.zeros((D, 3), dtype=np.float32)
    var_load[:, 0] = rng.choice([-1.0, 1.0], size=D) * rng.uniform(0.5, 1.2, size=D)   # macro
    var_load[:, 1] = rng.choice([-1.0, 1.0], size=D) * rng.uniform(1.8, 2.8, size=D)   # topic
    var_load[:, 2] = rng.choice([-1.0, 1.0], size=D) * rng.uniform(0.9, 1.7, size=D)   # sub-regime
    var_base = rng.normal(-0.35, 0.70, size=D).astype(np.float32)  # skewed market base rates

    # Continuous Gaussian leaves: K modes spanning [18, 82], mapped by var's regime score
    Lg = len(circuit.g_var)
    if Lg:
        centers = np.linspace(18.0, 82.0, K).astype(np.float32)
        mu = np.broadcast_to(centers[None, :], (Lg, K)).copy() + rng.normal(0.0, 2.0, size=(Lg, K))
        mu = np.clip(mu, 16.0, 84.0)
        sigma = rng.uniform(4.2, 6.0, size=(Lg, K))
        p["g_mu"] = jnp.asarray(mu, jnp.float32)
        p["g_logvar"] = jnp.asarray(np.log(sigma ** 2), jnp.float32)
        g_mix = np.zeros((Lg, C, K), dtype=np.float32)
        mode_pos = np.linspace(-2.8, 2.8, K).astype(np.float32)
        for li_idx, v in enumerate(circuit.g_var):
            sc = bits @ var_load[v] + rng.normal(0.0, 0.25, size=C)
            g_mix[li_idx] = -2.8 * (sc[:, None] - mode_pos[None, :]) ** 2
        p["g_mix"] = jnp.asarray(g_mix, jnp.float32)

    # Binary categorical leaves: K probability levels spanning ~2%..97%
    Lc = len(circuit.c_var)
    if Lc:
        c_logits = np.zeros((Lc, K, circuit.M), dtype=np.float32)
        base_levels = np.linspace(-3.8, 3.6, K).astype(np.float32)
        for li_idx, v in enumerate(circuit.c_var):
            c_logits[li_idx, :, 1] = np.clip(base_levels + var_base[v] * 0.6, -4.2, 4.0)
        p["c_logits"] = jnp.asarray(c_logits, jnp.float32)
        c_mix = np.zeros((Lc, C, K), dtype=np.float32)
        mode_pos = np.linspace(-2.8, 2.8, K).astype(np.float32)
        for li_idx, v in enumerate(circuit.c_var):
            sc = bits @ var_load[v] + rng.normal(0.0, 0.25, size=C)
            c_mix[li_idx] = -2.8 * (sc[:, None] - mode_pos[None, :]) ** 2
        p["c_mix"] = jnp.asarray(c_mix, jnp.float32)

    # Internal layers: preserve regime identity inside topics; at top cross-topic
    # layers preserve macro bit (bit 0) while letting topic bits (bits 1,2) branch!
    n_layers = len(circuit.rg.layers)
    layer_W = []
    for li, layer in enumerate(circuit.rg.layers):
        P = layer["parent"].shape[0]
        is_top = (n_layers >= 3) and (li >= n_layers - 2)
        W = np.full((P, C, C, C), -12.0, dtype=np.float32)
        for pi in range(P):
            for c in range(C):
                if is_top:
                    # Preserve macro regime bit 0 across topics; mix topic/sub-regimes freely
                    for cl in range(C):
                        for cr in range(C):
                            same_m = int((cl & 1) == (c & 1)) + int((cr & 1) == (c & 1))
                            if same_m == 2:
                                W[pi, c, cl, cr] = float(rng.normal(1.2, 0.8))
                            elif same_m == 1:
                                W[pi, c, cl, cr] = float(rng.normal(-1.8, 0.7))
                    W[pi, c, c, c] += 2.2
                else:
                    # Within-topic: strong coherence on (macro, topic), mild sub-regime branching
                    W[pi, c, c, c] = 5.5
                    c_flip_sub = (c ^ 4) if C > 4 else (c ^ 1)
                    if c_flip_sub < C:
                        W[pi, c, c, c_flip_sub] = float(rng.uniform(1.4, 2.4))
                        W[pi, c, c_flip_sub, c] = float(rng.uniform(1.4, 2.4))
        layer_W.append(jnp.asarray(W, jnp.float32))
    p["layer_W"] = layer_W

    # Root mixture across repetitions & macro/topic regimes
    root_W = rng.normal(0.0, 0.8, size=(circuit.R * C,)).astype(np.float32)
    p["root_W"] = jnp.asarray(root_W, jnp.float32)
    return p


def _batch_exact_probs(
    circuit: Circuit, params: dict, events_list: list[dict]
) -> np.ndarray:
    """Compute exact analytical ``circuit.prob(event)`` for many events in one vmap call."""
    if not events_list:
        return np.zeros(0, dtype=np.float64)
    los, his, cmasks = [], [], []
    for ev in events_list:
        lo, hi, cm = circuit.encode_event(ev)
        los.append(lo)
        his.append(hi)
        cmasks.append(cm)
    lo_b = jnp.stack(los, axis=0)
    hi_b = jnp.stack(his, axis=0)
    cm_b = jnp.stack(cmasks, axis=0)
    a_b = jnp.zeros((len(events_list), circuit.n_vars), dtype=jnp.float32)

    @jax.jit
    def run_all(p_, a_, l_, h_, c_):
        m0, _, _ = jax.vmap(circuit._moment_pass, in_axes=(None, 0, 0, 0, 0))(p_, a_, l_, h_, c_)
        return m0

    # Chunk in batches of 512 to keep peak memory small even at D=80
    out = []
    for s in range(0, len(events_list), 512):
        res = run_all(params, a_b[s:s + 512], lo_b[s:s + 512], hi_b[s:s + 512], cm_b[s:s + 512])
        out.append(np.asarray(res, dtype=np.float64))
    return np.concatenate(out, axis=0)


def build_pc_world(stratum_name: str, seed: int = 0) -> PCWorld:
    """Build a structured PC ground-truth world and its exact held-out query battery."""
    spec = STRATA[stratum_name]
    rng = np.random.default_rng([seed, sum(map(ord, stratum_name))])
    topic_size = spec.bin_per_topic + spec.cont_per_topic

    var_specs, variables, var_names, is_binary, topic_of = [], [], [], [], []
    for t in range(spec.n_topics):
        for j in range(spec.bin_per_topic):
            nm = f"t{t}_b{j}"
            var_specs.append(VarSpec(name=nm, kind="categorical", values=(0.0, 1.0)))
            variables.append(BinaryVariable(name=nm, description=nm))
            var_names.append(nm)
            is_binary.append(True)
            topic_of.append(t)
        for j in range(spec.cont_per_topic):
            nm = f"t{t}_c{j}"
            var_specs.append(VarSpec(name=nm, kind="gaussian", lower=0.0, upper=100.0))
            variables.append(
                ContinuousVariable(name=nm, description=nm, lower_bound=0.0, upper_bound=100.0, unit="u")
            )
            var_names.append(nm)
            is_binary.append(False)
            topic_of.append(t)

    orders = _topic_orders(spec.n_topics, topic_size, spec.R, spec.cross_swap, rng)
    circuit = Circuit(var_specs, C=spec.C, K=spec.K, R=spec.R, seed=seed, orders=orders)
    params = _init_structured_params(circuit, spec, rng)

    is_bin_arr = np.array(is_binary, dtype=bool)
    topic_arr = np.array(topic_of, dtype=int)

    # Event catalog: each binary variable + 2 thresholds (35 and 65) per continuous variable
    events: list[tuple[int, Optional[float]]] = []
    for vi, is_b in enumerate(is_binary):
        if is_b:
            events.append((vi, None))
        else:
            events.append((vi, 35.0))
            events.append((vi, 65.0))

    nE = len(events)
    ev_var = np.array([v for v, _ in events], dtype=int)
    ev_topic = topic_arr[ev_var]

    def ev_dict(ev_indices: list[int]) -> dict:
        d = {}
        for ei in ev_indices:
            vi, thr = events[ei]
            d[var_names[vi]] = ("=", 1.0) if thr is None else (">", thr)
        return d

    # 1. Exact marginal probabilities for all events
    exact_p1 = _batch_exact_probs(circuit, params, [ev_dict([e]) for e in range(nE)])

    # 2. Sample a rich held-out query battery & compute EXACT analytical circuit probabilities
    queries: list[tuple[int, list[int], float, str]] = []

    # (a) All marginal events
    for e in range(nE):
        if 0.01 <= exact_p1[e] <= 0.99:
            queries.append((e, [], float(exact_p1[e]), "marg"))

    # (b) Pairwise conditionals P(a | b) — 75% within-topic, 25% cross-topic
    pair_cands = []
    for a in range(nE):
        if not (0.02 <= exact_p1[a] <= 0.98):
            continue
        for b in range(nE):
            if ev_var[a] == ev_var[b] or not (0.04 <= exact_p1[b] <= 0.96):
                continue
            pair_cands.append((a, b, bool(ev_topic[a] == ev_topic[b])))

    same_p = [(a, b) for a, b, s in pair_cands if s]
    cross_p = [(a, b) for a, b, s in pair_cands if not s]
    rng.shuffle(same_p)
    rng.shuffle(cross_p)
    chosen_pairs = same_p[: min(150, len(same_p))] + cross_p[: min(50, len(cross_p))]
    if chosen_pairs:
        p_ab = _batch_exact_probs(circuit, params, [ev_dict([a, b]) for a, b in chosen_pairs])
        for (a, b), pab in zip(chosen_pairs, p_ab):
            queries.append((a, [b], float(np.clip(pab / max(exact_p1[b], 1e-9), 0.0, 1.0)), "pair"))

    # (c) 2-condition conditionals P(a | b, c) — within-topic triples with exact P(b, c) >= 0.04
    triple_cands = []
    seen_tr = set()
    for _ in range(3000):
        if len(triple_cands) >= 220:
            break
        t = int(rng.integers(spec.n_topics))
        pool = np.flatnonzero((ev_topic == t) & (exact_p1 >= 0.05) & (exact_p1 <= 0.95))
        if len(pool) < 3:
            continue
        a, b, c = (int(x) for x in rng.choice(pool, size=3, replace=False))
        if len({ev_var[a], ev_var[b], ev_var[c]}) < 3:
            continue
        key = (a, min(b, c), max(b, c))
        if key in seen_tr:
            continue
        seen_tr.add(key)
        triple_cands.append((a, b, c))

    if triple_cands:
        p_bc = _batch_exact_probs(circuit, params, [ev_dict([b, c]) for _, b, c in triple_cands])
        keep = [(a, b, c, pbc) for (a, b, c), pbc in zip(triple_cands, p_bc) if pbc >= 0.04][:150]
        if keep:
            p_abc = _batch_exact_probs(circuit, params, [ev_dict([a, b, c]) for a, b, c, _ in keep])
            for (a, b, c, pbc), pabc in zip(keep, p_abc):
                queries.append((a, [b, c], float(np.clip(pabc / max(pbc, 1e-9), 0.0, 1.0)), "triple"))

    # Measure true dependence strength (for sanity check)
    pair_lifts = [abs(t - exact_p1[a]) for a, cs, t, k in queries if k == "pair"]
    triple_lifts = [abs(t - exact_p1[a]) for a, cs, t, k in queries if k == "triple"]

    meta = {
        "n_vars": len(variables),
        "n_bin": int(is_bin_arr.sum()),
        "n_cont": int((~is_bin_arr).sum()),
        "n_events": nE,
        "n_queries": len(queries),
        "n_marg": sum(1 for q in queries if q[3] == "marg"),
        "n_pair": sum(1 for q in queries if q[3] == "pair"),
        "n_triple": sum(1 for q in queries if q[3] == "triple"),
        "med_pair_lift": float(np.median(pair_lifts)) if pair_lifts else 0.0,
        "p90_pair_lift": float(np.quantile(pair_lifts, 0.90)) if pair_lifts else 0.0,
        "p90_triple_lift": float(np.quantile(triple_lifts, 0.90)) if triple_lifts else 0.0,
    }

    return PCWorld(
        spec=spec, seed=seed, circuit=circuit, params=params,
        variables=variables, var_names=var_names, is_binary=is_bin_arr,
        topic_of=topic_arr, events=events, ev_var=ev_var, ev_topic=ev_topic,
        queries=queries, exact_ev_p=exact_p1, meta=meta,
    )


# ---------------------------------------------------------------------------
# 2. Finite-Sample Empirical Moment Extractor (realistic correlated errors!)
# ---------------------------------------------------------------------------
def _event_matrix(X: np.ndarray, events: list[tuple[int, Optional[float]]]) -> np.ndarray:
    return np.stack(
        [X[:, vi] > (0.5 if thr is None else thr) for vi, thr in events], axis=1
    )


def extract_empirical_moments(
    world: PCWorld,
    X_obs: np.ndarray,
    *,
    links_per_var: float = 2.0,
    variety: str = "mixed_rich",
    seed: int = 0,
) -> tuple[list, dict]:
    """Derive empirical moment estimates strictly from finite sample ``X_obs``.

    Varieties:
      * ``marginals_only`` — empirical P(event) + E[x] only
      * ``cond_1``         — marginals + empirical pairwise P(a | b)
      * ``odds_ratio``     — marginals + empirical OR(a, b)
      * ``mixed_rich``     — marginals + P(a|b), OR(a,b), P(a|b,c), E[x|b], Corr(x,y)
      * ``inequalities``   — marginals + one-sided empirical confidence bounds
    """
    rng = np.random.default_rng(seed + 991)
    N = X_obs.shape[0]
    B = _event_matrix(X_obs, world.events)
    nE = len(world.events)
    D = len(world.variables)

    def prop(ei: int, val: bool = True):
        vi, thr = world.events[ei]
        if thr is None:
            return EqualityProposition(variable=world.var_names[vi], value=val)
        return InequalityProposition(variable=world.var_names[vi], threshold=thr, is_lower_bound=val)

    def emp_prob_sd(hits: float, denom: float) -> tuple[float, float]:
        # Jeffreys-smoothed empirical rate + Fisher-matched log-odds SE
        p = float(np.clip((hits + 0.5) / (denom + 1.0), 0.004, 0.996))
        sd = float(np.clip(1.0 / np.sqrt(max(denom, 1.0) * p * (1.0 - p)), 0.08, 0.9))
        return p, sd

    estimates: list = []
    # 1. Empirical marginals for every event + continuous means
    emp_p1 = np.zeros(nE, dtype=np.float64)
    for e in range(nE):
        p, sd = emp_prob_sd(float(B[:, e].sum()), float(N))
        emp_p1[e] = p
        estimates.append(
            ProbabilityEstimate(id=f"m_{e}", proposition=prop(e), probability=p, sd=sd)
        )
    for vi in range(D):
        if not world.is_binary[vi]:
            mu = float(np.clip(X_obs[:, vi].mean(), 2.0, 98.0))
            se = float(np.clip(X_obs[:, vi].std() / np.sqrt(N), 1.0, 12.0))
            estimates.append(
                ExpectationEstimate(id=f"ex_{vi}", variable=world.var_names[vi], expected_value=mu, sd=se)
            )

    if variety == "marginals_only" or links_per_var <= 0:
        return estimates, {"emp_p1": emp_p1, "n_links": 0}

    # 2. Rank candidate pairs strictly from empirical dependence in X_obs
    #    (monotone prefix ordering so sweeping links_per_var adds links cleanly!)
    F = B.astype(np.float64)
    C2 = F.T @ F
    C1 = np.diag(C2)
    pair_pool = []
    for a in range(nE):
        for b in range(a + 1, nE):
            if world.ev_var[a] == world.ev_var[b]:
                continue
            # Require decent empirical support on conditioning events
            if C1[b] < 15 or (N - C1[b]) < 15 or C1[a] < 15 or (N - C1[a]) < 15:
                continue
            c11 = C2[a, b] + 0.5
            c10 = (C1[a] - C2[a, b]) + 0.5
            c01 = (C1[b] - C2[a, b]) + 0.5
            c00 = (N - C1[a] - C1[b] + C2[a, b]) + 0.5
            lor = float(np.log((c11 * c00) / (c10 * c01)))
            se_lor = float(np.sqrt(1.0 / c11 + 1.0 / c10 + 1.0 / c01 + 1.0 / c00))
            # Score by empirical signal-to-noise + small jitter (so ~20% weaker pairs enter too)
            score_pair = abs(lor) / max(se_lor, 0.1) + float(rng.uniform(0.0, 1.2))
            if world.ev_topic[a] == world.ev_topic[b]:
                score_pair += 0.6
            pair_pool.append((score_pair, a, b, lor, se_lor))
    pair_pool.sort(key=lambda t: -t[0])

    # Continuous correlations & conditional expectations pool (from X_obs)
    cont_vars = [vi for vi in range(D) if not world.is_binary[vi]]
    Xc = X_obs - X_obs.mean(axis=0, keepdims=True)
    sd_x = np.maximum(X_obs.std(axis=0), 1e-6)
    emp_corr = (Xc.T @ Xc) / (N * np.outer(sd_x, sd_x))

    target_links = int(round(links_per_var * D))
    added = 0
    pair_idx = 0
    triple_used = set()
    cexp_used = set()
    corr_used = set()

    while added < target_links and pair_idx < len(pair_pool):
        _, a, b, lor, se_lor = pair_pool[pair_idx]
        pair_idx += 1
        # Randomly pick direction a|b vs b|a
        if rng.random() < 0.5:
            a, b = b, a

        if variety == "cond_1":
            p_ab, sd_ab = emp_prob_sd(float(C2[a, b]), float(C1[b]))
            estimates.append(
                ConditionalProbabilityEstimate(
                    id=f"c1_{added}", proposition=prop(a), conditions=[prop(b)], probability=p_ab, sd=sd_ab,
                )
            )
            added += 1

        elif variety == "odds_ratio":
            or_val = float(np.exp(np.clip(lor, -4.5, 4.5)))
            sd_or = float(np.clip(se_lor, 0.10, 0.90))
            estimates.append(
                OddsRatioEstimate(
                    id=f"or_{added}", proposition_a=prop(a), proposition_b=prop(b),
                    odds_ratio=or_val, sd=sd_or,
                )
            )
            added += 1

        elif variety == "inequalities":
            # One-sided directional bound from the 80% CI side pointing away from marginal
            p_ab, sd_ab = emp_prob_sd(float(C2[a, b]), float(C1[b]))
            z80 = 0.85 * sd_ab
            l_ab = float(np.log(p_ab / (1.0 - p_ab)))
            if p_ab >= emp_p1[a]:
                # Lower bound P(a | b) >= expit(l_ab - 0.85*sd)
                bnd = float(np.clip(1.0 / (1.0 + np.exp(-(l_ab - z80))), 0.01, 0.99))
                rel = "ge"
            else:
                bnd = float(np.clip(1.0 / (1.0 + np.exp(-(l_ab + z80))), 0.01, 0.99))
                rel = "le"
            estimates.append(
                ConditionalProbabilityEstimate(
                    id=f"iq_{added}", proposition=prop(a), conditions=[prop(b)],
                    probability=bnd, relation=rel, sd=sd_ab,
                )
            )
            added += 1

        elif variety == "mixed_rich":
            u = rng.random()
            # 15% conditional expectation on continuous var
            if u < 0.15 and cont_vars:
                ci = int(rng.choice(cont_vars))
                if world.ev_var[b] != ci and (ci, b) not in cexp_used:
                    cexp_used.add((ci, b))
                    mask = B[:, b]
                    mu = float(np.clip(X_obs[mask, ci].mean(), 2.0, 98.0))
                    se = float(np.clip(X_obs[mask, ci].std() / np.sqrt(mask.sum()), 1.5, 14.0))
                    estimates.append(
                        ConditionalExpectationEstimate(
                            id=f"ce_{added}", variable=world.var_names[ci],
                            conditions=[prop(b)], expected_value=mu, sd=se,
                        )
                    )
                    added += 1
                    continue
            # 10% correlation
            if u < 0.25:
                va, vb = int(world.ev_var[a]), int(world.ev_var[b])
                key = (min(va, vb), max(va, vb))
                if va != vb and key not in corr_used:
                    corr_used.add(key)
                    r_val = float(np.clip(emp_corr[va, vb], -0.92, 0.92))
                    sd_r = float(np.clip(1.0 / np.sqrt(max(N - 3, 10)), 0.06, 0.25))
                    estimates.append(
                        CorrelationEstimate(
                            id=f"cr_{added}", variable_a=world.var_names[va],
                            variable_b=world.var_names[vb], correlation=r_val, sd=sd_r,
                        )
                    )
                    added += 1
                    continue
            # 15% 2-condition conditional P(a | b, c)
            if u < 0.40:
                c_pool = [
                    c for c in range(nE)
                    if world.ev_topic[c] == world.ev_topic[a]
                    and world.ev_var[c] not in (world.ev_var[a], world.ev_var[b])
                ]
                rng.shuffle(c_pool)
                placed = False
                for c in c_pool[:8]:
                    key = (a, min(b, c), max(b, c))
                    if key in triple_used:
                        continue
                    mbc = B[:, b] & B[:, c]
                    cnt = int(mbc.sum())
                    if cnt >= 15:
                        triple_used.add(key)
                        p3, sd3 = emp_prob_sd(float((mbc & B[:, a]).sum()), float(cnt))
                        estimates.append(
                            ConditionalProbabilityEstimate(
                                id=f"c2_{added}", proposition=prop(a),
                                conditions=[prop(b), prop(c)], probability=p3, sd=sd3,
                            )
                        )
                        added += 1
                        placed = True
                        break
                if placed:
                    continue
            # 25% odds ratio
            if u < 0.65:
                or_val = float(np.exp(np.clip(lor, -4.5, 4.5)))
                sd_or = float(np.clip(se_lor, 0.10, 0.90))
                estimates.append(
                    OddsRatioEstimate(
                        id=f"or_{added}", proposition_a=prop(a), proposition_b=prop(b),
                        odds_ratio=or_val, sd=sd_or,
                    )
                )
                added += 1
            else:
                # 35% pairwise conditional P(a | b)
                p_ab, sd_ab = emp_prob_sd(float(C2[a, b]), float(C1[b]))
                estimates.append(
                    ConditionalProbabilityEstimate(
                        id=f"c1_{added}", proposition=prop(a), conditions=[prop(b)],
                        probability=p_ab, sd=sd_ab,
                    )
                )
                added += 1

    return estimates, {"emp_p1": emp_p1, "n_links": added}


# ---------------------------------------------------------------------------
# 3. Single Clean Metric: QueryKL (exact circuit truth, millinats)
# ---------------------------------------------------------------------------
def _kl_mnats(truth: np.ndarray, pred: np.ndarray, eps: float = 1e-4) -> np.ndarray:
    t = np.clip(truth, 1e-9, 1.0 - 1e-9)
    p = np.clip(pred, eps, 1.0 - eps)
    return 1e3 * (t * np.log(t / p) + (1.0 - t) * np.log((1.0 - t) / (1.0 - p)))


def score_query_kl(
    world: PCWorld,
    X: Optional[np.ndarray],
    *,
    emp_p1: Optional[np.ndarray] = None,
) -> dict:
    """Compute single headline ``query_kl`` (millinats) + breakdown (marg/pair/triple).

    If ``X is None`` and ``emp_p1`` is given, evaluates the ``indep`` baseline
    (using empirical marginals and ignoring all conditioning).
    """
    if X is None:
        assert emp_p1 is not None
        preds = np.array([emp_p1[a] for a, _, _, _ in world.queries], dtype=np.float64)
    else:
        B = _event_matrix(X, world.events)
        p1 = B.mean(axis=0)
        preds = np.empty(len(world.queries), dtype=np.float64)
        for qi, (a, conds, _, _) in enumerate(world.queries):
            if not conds:
                preds[qi] = p1[a]
            elif len(conds) == 1:
                m = B[:, conds[0]]
                preds[qi] = (float((m & B[:, a]).sum()) + p1[a]) / (float(m.sum()) + 1.0)
            else:
                m = B[:, conds[0]] & B[:, conds[1]]
                preds[qi] = (float((m & B[:, a]).sum()) + p1[a]) / (float(m.sum()) + 1.0)

    truths = np.array([q[2] for q in world.queries], dtype=np.float64)
    kinds = [q[3] for q in world.queries]
    kls = _kl_mnats(truths, preds)

    by_k = {}
    for k in ("marg", "pair", "triple"):
        idx = [i for i, kk in enumerate(kinds) if kk == k]
        by_k[k] = float(np.mean(kls[idx])) if idx else float("nan")

    # Balanced headline metric: equal weight on marginal, 1-cond pair, and 2-cond triple
    parts = [v for v in (by_k["marg"], by_k["pair"], by_k["triple"]) if np.isfinite(v)]
    return {
        "query_kl": float(np.mean(parts)),
        "marg_kl": by_k["marg"],
        "pair_kl": by_k["pair"],
        "triple_kl": by_k["triple"],
    }


def _ac1_summary(X: np.ndarray, n_chains: int) -> tuple[float, float]:
    n_draws = X.shape[0] // n_chains
    if n_draws < 2:
        return float("nan"), float("nan")
    traj = X[: n_draws * n_chains].reshape(n_draws, n_chains, X.shape[1])
    x0, x1 = traj[:-1].reshape(-1, X.shape[1]), traj[1:].reshape(-1, X.shape[1])
    m0, m1 = x0.mean(0), x1.mean(0)
    s0, s1 = x0.std(0), x1.std(0)
    ok = (s0 > 1e-6) & (s1 > 1e-6)
    if not ok.any():
        return 0.0, 0.0
    ac = ((x0[:, ok] - m0[ok]) * (x1[:, ok] - m1[ok])).mean(0) / (s0[ok] * s1[ok])
    ac = np.clip(ac, -0.99, 0.999)
    return float(np.median(ac)), float(np.max(ac))


# ---------------------------------------------------------------------------
# 4. Unified Engine Runner
# ---------------------------------------------------------------------------
def run_engine(
    world: PCWorld,
    estimates: list,
    X_obs: np.ndarray,
    emp_p1: np.ndarray,
    engine: str,
    *,
    n_eval: int = 16_384,
    seed: int = 0,
    engine_kw: Optional[dict] = None,
) -> dict:
    kw = dict(engine_kw or {})
    if engine == "indep":
        sc = score_query_kl(world, None, emp_p1=emp_p1)
        return {"engine": engine, **sc, "fit_sec": 0.0, "smp_sec": 0.0, "ac1_med": float("nan"), "ac1_max": float("nan"), "skipped": 0}

    if engine == "emp_obs":
        sc = score_query_kl(world, X_obs)
        return {"engine": engine, **sc, "fit_sec": 0.0, "smp_sec": 0.0, "ac1_med": float("nan"), "ac1_max": float("nan"), "skipped": 0}

    if engine == "truth_floor":
        t0 = time.time()
        X_ref = pc_sample(world.circuit, world.params, min(n_eval, 8192), seed=seed + 777)
        sc = score_query_kl(world, X_ref)
        return {"engine": engine, **sc, "fit_sec": 0.0, "smp_sec": time.time() - t0, "ac1_med": 0.0, "ac1_max": 0.0, "skipped": 0}

    t0 = time.time()
    if engine == "mixed":
        n_chains = int(kw.pop("n_chains", 1024))
        steps = int(kw.pop("steps", 400))
        _, info = fit_terms(
            world.variables, estimates,
            sampler="mixed", steps=steps, n_chains=n_chains, seed=seed, **kw,
        )
        fit_sec = time.time() - t0
        t1 = time.time()
        X = info["sample"](n_eval, n_warmup=150, thin=3, seed=seed + 100)
        smp_sec = time.time() - t1
        ac_m, ac_M = _ac1_summary(X, n_chains)
        skipped = len(info["skipped"])

    elif engine == "hmc":
        n_chains = int(kw.pop("n_chains", 1024))
        steps = int(kw.pop("steps", 400))
        _, info = fit_terms(
            world.variables, estimates,
            sampler="hmc", steps=steps, n_chains=n_chains, seed=seed, **kw,
        )
        fit_sec = time.time() - t0
        t1 = time.time()
        X = info["sample"](n_eval, n_warmup=150, thin=3, seed=seed + 100)
        smp_sec = time.time() - t1
        ac_m, ac_M = _ac1_summary(X, n_chains)
        skipped = len(info["skipped"])

    elif engine == "gibbs_plain":
        chains = int(kw.pop("chains", 4096))
        rounds = int(kw.pop("rounds", 100))
        f = gibbs_fit(
            world.variables, estimates,
            chains=chains, rounds=rounds,
            outliers=0.0, link_prior=False, hold_rates=False, seed=seed, **kw,
        )
        fit_sec = time.time() - t0
        t1 = time.time()
        X = f.sample(n_eval, seed=seed + 100)
        smp_sec = time.time() - t1
        ac_m, ac_M = _ac1_summary(X, chains)
        skipped = len(f.problem.skipped)

    elif engine == "gibbs_reg":
        chains = int(kw.pop("chains", 4096))
        rounds = int(kw.pop("rounds", 100))
        f = gibbs_fit(
            world.variables, estimates,
            chains=chains, rounds=rounds,
            outliers=0.05, link_prior=True, hold_rates=True, seed=seed, **kw,
        )
        fit_sec = time.time() - t0
        t1 = time.time()
        X = f.sample(n_eval, seed=seed + 100)
        smp_sec = time.time() - t1
        ac_m, ac_M = _ac1_summary(X, chains)
        skipped = len(f.problem.skipped)
    else:
        raise ValueError(f"unknown engine {engine!r}")

    sc = score_query_kl(world, X)
    del X
    jax.clear_caches()
    gc.collect()
    return {
        "engine": engine,
        **sc,
        "fit_sec": fit_sec,
        "smp_sec": smp_sec,
        "ac1_med": ac_m,
        "ac1_max": ac_M,
        "skipped": skipped,
    }


def _save_partial(out_path: Optional[Path], suite_name: str, rows: list[dict]):
    if out_path is None:
        return
    tmp = out_path.with_suffix(".json.tmp")
    with open(tmp, "w") as f:
        json.dump({suite_name: rows}, f, indent=2)
    tmp.replace(out_path)


def _log_row(r: dict):
    print(
        f"    -> QueryKL={r['query_kl']:.2f} "
        f"(M={r['marg_kl']:.1f}/P={r['pair_kl']:.1f}/T={r['triple_kl']:.1f}) "
        f"fit={r['fit_sec']:.1f}s smp={r['smp_sec']:.1f}s "
        f"AC1={r['ac1_med']:.2f}/{r['ac1_max']:.2f} skip={r['skipped']}",
        flush=True,
    )


def _print_rows(title: str, rows: list[dict], extra_cols: list[str]):
    print("\n" + "=" * 118)
    print(f"PC MOMENT BENCHMARK — {title}")
    print("Headline metric: QueryKL (millinats vs exact analytical PC truth; 0 = exact reconstruction)")
    print("=" * 118)
    ec = " | ".join(f"{c:>11}" for c in extra_cols)
    hdr = f"{ec} | {'Engine':<11} | {'QueryKL':>8} | {'Marg':>6} {'Pair':>6} {'Trip':>6} | {'Fit/Smp':>10} | {'AC1m/M':>10}"
    print(hdr)
    print("-" * 118)
    for r in rows:
        ev = " | ".join(f"{str(r.get(c, '')):>11}" for c in extra_cols)
        fs = f"{r['fit_sec']:4.1f}/{r['smp_sec']:3.1f}s" if (r["fit_sec"] > 0 or r["smp_sec"] > 0) else "—"
        ac = f"{r['ac1_med']:.2f}/{r['ac1_max']:.2f}" if np.isfinite(r["ac1_max"]) else "—"
        print(
            f"{ev} | {r['engine']:<11} | {r['query_kl']:8.2f} | "
            f"{r['marg_kl']:6.2f} {r['pair_kl']:6.2f} {r['triple_kl']:6.2f} | {fs:>10} | {ac:>10}"
        )
    print("=" * 118)


# ---------------------------------------------------------------------------
# 5. Modular Experiment Suites (parallelizable across swarm workers)
# ---------------------------------------------------------------------------
def run_suite_strata(seeds: list[int], out_path: Optional[Path] = None) -> list[dict]:
    rows = []
    for seed in seeds:
        for name in ("S1_small_bin", "S2_med_mixed", "S3_large_mixed"):
            w = build_pc_world(name, seed=seed)
            X_obs = pc_sample(w.circuit, w.params, 400, seed=seed + 10)
            est, emeta = extract_empirical_moments(w, X_obs, links_per_var=2.0, variety="mixed_rich", seed=seed)
            for eng in ("indep", "emp_obs", "mixed", "hmc", "gibbs_plain", "gibbs_reg"):
                print(f"  [strata] s={seed} {name} {eng} (E={len(est)}) ...", flush=True)
                r = run_engine(w, est, X_obs, emeta["emp_p1"], eng, seed=seed)
                r.update(stratum=name, seed=seed, n_est=len(est), n_vars=w.meta["n_vars"])
                rows.append(r)
                _log_row(r)
                _save_partial(out_path, "strata", rows)
    _print_rows("A. Strata Overview (N_obs=400, 2 links/var, mixed_rich)", rows, ["stratum", "seed", "n_est"])
    return rows


def run_suite_count(seeds: list[int], out_path: Optional[Path] = None) -> list[dict]:
    rows = []
    for seed in seeds:
        for name in ("S1_small_bin", "S2_med_mixed"):
            w = build_pc_world(name, seed=seed)
            X_obs = pc_sample(w.circuit, w.params, 400, seed=seed + 10)
            for lpv in (0.0, 0.5, 1.0, 2.0, 4.0, 6.0):
                var = "marginals_only" if lpv == 0.0 else "mixed_rich"
                est, emeta = extract_empirical_moments(w, X_obs, links_per_var=lpv, variety=var, seed=seed)
                engs = ("indep", "emp_obs", "mixed", "gibbs_plain", "gibbs_reg", "hmc") if lpv == 0.0 else ("mixed", "gibbs_plain", "gibbs_reg", "hmc")
                for eng in engs:
                    print(f"  [count] s={seed} {name} lpv={lpv} E={len(est)} {eng} ...", flush=True)
                    r = run_engine(w, est, X_obs, emeta["emp_p1"], eng, seed=seed)
                    r.update(stratum=name, seed=seed, lpv=lpv, n_est=len(est))
                    rows.append(r)
                    _log_row(r)
                    _save_partial(out_path, "count", rows)
    _print_rows("B. Sweep 1: Constraint Count (N_obs=400)", rows, ["stratum", "lpv", "n_est"])
    return rows


def run_suite_variety(seeds: list[int], out_path: Optional[Path] = None) -> list[dict]:
    rows = []
    for seed in seeds:
        w = build_pc_world("S2_med_mixed", seed=seed)
        X_obs = pc_sample(w.circuit, w.params, 400, seed=seed + 10)
        for variety in ("marginals_only", "cond_1", "odds_ratio", "mixed_rich", "inequalities"):
            est, emeta = extract_empirical_moments(w, X_obs, links_per_var=2.0, variety=variety, seed=seed)
            engs = ("indep", "emp_obs", "mixed", "gibbs_plain", "gibbs_reg", "hmc") if variety == "marginals_only" else ("mixed", "gibbs_plain", "gibbs_reg", "hmc")
            for eng in engs:
                print(f"  [variety] s={seed} {variety} E={len(est)} {eng} ...", flush=True)
                r = run_engine(w, est, X_obs, emeta["emp_p1"], eng, seed=seed)
                r.update(seed=seed, variety=variety, n_est=len(est))
                rows.append(r)
                _log_row(r)
                _save_partial(out_path, "variety", rows)
    _print_rows("C. Sweep 2: Constraint Variety (S2_med_mixed, N_obs=400, lpv=2.0)", rows, ["seed", "variety", "n_est"])
    return rows


def run_suite_noise(seeds: list[int], out_path: Optional[Path] = None) -> list[dict]:
    rows = []
    for seed in seeds:
        w = build_pc_world("S2_med_mixed", seed=seed)
        X_all = pc_sample(w.circuit, w.params, 2000, seed=seed + 20)
        for n_obs in (50, 120, 300, 800, 2000):
            X_o = X_all[:n_obs]
            est, emeta = extract_empirical_moments(w, X_o, links_per_var=2.0, variety="mixed_rich", seed=seed)
            for eng in ("indep", "emp_obs", "mixed", "gibbs_plain", "gibbs_reg", "hmc"):
                print(f"  [noise] s={seed} N_obs={n_obs} E={len(est)} {eng} ...", flush=True)
                r = run_engine(w, est, X_o, emeta["emp_p1"], eng, seed=seed)
                r.update(seed=seed, N_obs=n_obs, n_est=len(est))
                rows.append(r)
                _log_row(r)
                _save_partial(out_path, "noise", rows)
    _print_rows("D. Sweep 3: Observation Sample Size N_obs (S2_med_mixed, lpv=2.0)", rows, ["seed", "N_obs", "n_est"])
    return rows


def run_suite_model(seeds: list[int], out_path: Optional[Path] = None) -> list[dict]:
    rows = []
    for seed in seeds:
        w = build_pc_world("S2_med_mixed", seed=seed)
        X_obs = pc_sample(w.circuit, w.params, 400, seed=seed + 10)
        est, emeta = extract_empirical_moments(w, X_obs, links_per_var=2.0, variety="mixed_rich", seed=seed)
        hp_specs = [
            ("indep", "null", {}),
            ("emp_obs", "raw_obs", {}),
            ("mixed", "steps=150", dict(steps=150, n_chains=1024)),
            ("mixed", "steps=400", dict(steps=400, n_chains=1024)),
            ("mixed", "steps=800", dict(steps=800, n_chains=1024)),
            ("mixed", "chains=512", dict(steps=400, n_chains=512)),
            ("mixed", "chains=2048", dict(steps=400, n_chains=2048)),
            ("mixed", "ent=0.25", dict(steps=400, n_chains=1024, entropy_reg=0.25)),
            ("mixed", "ent=1.0", dict(steps=400, n_chains=1024, entropy_reg=1.0)),
            ("mixed", "ent=2.0", dict(steps=400, n_chains=1024, entropy_reg=2.0)),
            ("mixed", "pool=False", dict(steps=400, n_chains=1024, pool_sweeps=False)),
            ("gibbs_plain", "rounds=40", dict(rounds=40)),
            ("gibbs_plain", "rounds=100", dict(rounds=100)),
            ("gibbs_plain", "rounds=200", dict(rounds=200)),
            ("gibbs_plain", "cells=10", dict(rounds=100, cells=10)),
            ("gibbs_plain", "cells=30", dict(rounds=100, cells=30)),
            ("gibbs_reg", "default", dict(rounds=100)),
            ("hmc", "steps=200", dict(steps=200, n_chains=1024)),
            ("hmc", "steps=400", dict(steps=400, n_chains=1024)),
            ("hmc", "chains=512", dict(steps=400, n_chains=512)),
        ]
        for eng, label, kw in hp_specs:
            print(f"  [model] s={seed} {eng} {label} ...", flush=True)
            r = run_engine(w, est, X_obs, emeta["emp_p1"], eng, seed=seed, engine_kw=kw)
            r.update(seed=seed, setting=label)
            rows.append(r)
            _log_row(r)
            _save_partial(out_path, "model", rows)
    _print_rows("E. Sweep 4: Model / Solver Hyperparameters (S2_med_mixed, N_obs=400)", rows, ["seed", "setting"])
    return rows


SUITE_FNS = {
    "strata": run_suite_strata,
    "count": run_suite_count,
    "variety": run_suite_variety,
    "noise": run_suite_noise,
    "model": run_suite_model,
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", choices=["strata", "count", "variety", "noise", "model", "all"], default="all")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--tag", default=None)
    ap.add_argument("--verify-only", action="store_true")
    args = ap.parse_args()

    if args.verify_only:
        seed = args.seeds[0]
        for name in ("S1_small_bin", "S2_med_mixed", "S3_large_mixed"):
            t0 = time.time()
            w = build_pc_world(name, seed=seed)
            t_b = time.time() - t0
            t1 = time.time()
            X_obs = pc_sample(w.circuit, w.params, 400, seed=seed + 10)
            t_s = time.time() - t1
            est, emeta = extract_empirical_moments(w, X_obs, links_per_var=2.0, variety="mixed_rich", seed=seed)
            sc_ind = score_query_kl(w, None, emp_p1=emeta["emp_p1"])
            sc_emp = score_query_kl(w, X_obs)
            X_big = pc_sample(w.circuit, w.params, 4000, seed=seed + 20)
            sc_flr = score_query_kl(w, X_big)
            print(
                f"{name:<15s} | build={t_b:4.1f}s smp400={t_s:4.2f}s | {w.meta}\n"
                f"   E={len(est)} | indep={sc_ind['query_kl']:6.2f} (M={sc_ind['marg_kl']:.1f}/P={sc_ind['pair_kl']:.1f}/T={sc_ind['triple_kl']:.1f}) | "
                f"emp400={sc_emp['query_kl']:6.2f} | truth4k_floor={sc_flr['query_kl']:.2f}"
            )
        return

    suites = list(SUITE_FNS.keys()) if args.suite == "all" else [args.suite]
    tag = args.tag or f"suite_{args.suite}"
    out_path = OUT_DIR / f"{tag}.json"
    out = {}
    for sn in suites:
        partial_p = out_path if len(suites) == 1 else None
        out[sn] = SUITE_FNS[sn](args.seeds, out_path=partial_p)
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
