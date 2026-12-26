"""Independent Polymarket-style causal DAG benchmark suite (50–200 variables).

Constructs a realistic, non-Gaussian, regime-switching prediction-exchange DAG
from scratch to stress-test energy-based MaxEnt solvers at scale:

Generative structure (outside the linear EBM family)
----------------------------------------------------
* **Macro regime hubs** (discrete rare shocks like Recession / Geopolitical
  Crisis + heavy-tailed Student-t macro index) creating multimodal, asymmetric
  tail co-movements across connected sectors.
* **Sector modules (~12–15 vars each, ~25% truly isolated like Sports/Awards):**
  - **NegRisk multi-outcome exclusive races** (3–5 candidates, mix of exhaustive
    and unlisted-"Other" races, with slight realistic market overround).
  - **Monotonic strike/deadline ladders** (3–4 rungs driven by one heavy-tailed
    latent hitting time / peak price).
  - **Continuous underlying indices + locked binary threshold contracts**
    (hard binary-continuous threshold locks via ``EquationEstimate`` /
    threshold conditionals).
  - **3-stage prerequisite funnels** (e.g. Announced -> Beta -> GA, rare tails).
  - **Standalone skewed binary contracts** (with realistic longshot bias).
* **Realistic Polymarket orderbook + analyst elicitations:**
  - Liquid markets (tight logit sd 0.06–0.14), illiquid markets (sd 0.22–0.40
    + systematic longshot overpricing on p < 0.12), and **~12% UNPRICED
    markets** whose probabilities must be inferred purely via graph links.
  - Structural constraints (one-sided ``ge``/``le`` hinges for ladders, mutex,
    and threshold locks) + noisy analyst links (1-cond, 2-cond conjunctions,
    one-sided bounds, correlations, conditional expectations, and 6% outliers).

Metrics (scored against 400k exact DAG draws)
---------------------------------------------
* ``MargKL``: KL(truth || model) in millinats on priced markets (denoising).
* ``UnprKL`` / ``UnprMAE``: inference accuracy on UNPRICED markets.
* ``StatKL`` / ``UnstKL``: stated pairs & unstated same-sector 2-hop pairs.
* ``ShckKL``: rare 2-condition regime-shock conjunctions (P(cond) in 1–12%).
* ``Indep``: spurious dependence |P(A|B) - P(A)| on genuinely independent
  cross-sector pairs (0 = perfect MaxEnt independence).
* ``Arb(Lad/Neg/Lck)``: forbidden probability mass on ladders, NegRisk mutexes,
  and continuous–binary threshold locks.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
import types
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import jax
import jax.numpy as jnp
import numpy as np
import optax
from scipy.special import expit, logit

from calibrated_response.energy_models.neural import NeuralEnergyModel
from calibrated_response.maxent_sampler.distribution_builder import evaluate_report_rows
from calibrated_response.maxent_smm.mcmc import make_hmc_kernel
from calibrated_response.maxent_smm.mixed_mcmc import make_mixed_kernel
from calibrated_response.maxent_smm.term_gradient import (
    build_entropy_grad,
    build_term_grad,
    stack_terms,
)
from calibrated_response.maxent_smm.term_solver import (
    compile_estimates,
    fit_terms,
    rescale_terms,
)
from calibrated_response.models.query import (
    ConditionalExpectationEstimate,
    ConditionalProbabilityEstimate,
    CorrelationEstimate,
    EqualityProposition,
    EquationEstimate,
    ExpectationEstimate,
    InequalityProposition,
    ProbabilityEstimate,
)
from calibrated_response.models.variable import BinaryVariable, ContinuousVariable

OUT_DIR = Path("benchmarks/results/polymarket_dag_suite")
OUT_DIR.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# Exchange specification & exact DAG sampler
# ---------------------------------------------------------------------------
@dataclass
class PolymarketExchange:
    n_vars: int
    variables: list
    estimates: list
    var_names: list[str]
    is_binary: np.ndarray                 # (D,) bool
    sector_id: np.ndarray                 # (D,) int (-1 for macro hubs)
    isolated_sectors: set[int]
    # Structural registries for arbitrage evaluation
    ladders: list[list[int]]              # each list ordered easy -> hard
    negrisk_groups: list[tuple[list[int], bool]]  # (var_indices, exhaustive)
    funnels: list[list[int]]              # stage1 -> stage2 -> stage3
    locks: list[tuple[int, int, float]]   # (bin_idx, cont_idx, threshold)
    # Market price metadata (indexed over binary variables)
    priced_bins: list[int]
    unpriced_bins: list[int]
    noisy_price: dict[int, float]         # bin_idx -> observed noisy price
    # Held-out evaluation queries (all over binary variables for clean KL)
    # Each query: (target_bin, cond_bins, true_prob)
    stated_queries: list[tuple[int, list[int], float]]
    unstated_queries: list[tuple[int, list[int], float]]
    shock_queries: list[tuple[int, list[int], float]]
    indep_pairs: list[tuple[int, int, float]]   # (a, b, true P(a)) where a _|_ b
    true_marginals: np.ndarray            # (D,) mean (P(X=1) for bin, E[X] for cont)
    meta: dict = field(default_factory=dict)


def _student_t(rng: np.random.Generator, shape, df: float = 5.0) -> np.ndarray:
    """Unit-variance Student-t noise for heavy-tailed macro/asset moves."""
    raw = rng.standard_t(df, size=shape)
    return (raw / np.sqrt(df / (df - 2.0))).astype(np.float32)


def build_polymarket_exchange(
    n_vars: int = 50,
    seed: int = 0,
    n_truth: int = 400_000,
) -> PolymarketExchange:
    """Construct a synthetic Polymarket exchange of ~``n_vars`` variables."""
    rng = np.random.default_rng(seed)
    variables: list = []
    var_names: list[str] = []
    is_binary: list[bool] = []
    sector_id: list[int] = []
    cont_bounds: dict[int, tuple[float, float]] = {}

    def add_bin(name: str, sec: int) -> int:
        idx = len(variables)
        variables.append(BinaryVariable(name=name, description=name))
        var_names.append(name)
        is_binary.append(True)
        sector_id.append(sec)
        return idx

    def add_cont(name: str, sec: int, lo: float, hi: float) -> int:
        idx = len(variables)
        variables.append(
            ContinuousVariable(
                name=name, description=name, lower_bound=lo, upper_bound=hi, unit="u"
            )
        )
        var_names.append(name)
        is_binary.append(False)
        sector_id.append(sec)
        cont_bounds[idx] = (lo, hi)
        return idx

    # ---- Layer 0: Global macro regime hubs ----
    n_hubs = 2 if n_vars <= 60 else (3 if n_vars <= 130 else 4)
    macro_bins = [add_bin(f"macro_shock_{i}", -1) for i in range(n_hubs)]
    macro_idx = add_cont("macro_rate_idx", -1, 0.0, 10.0)

    # ---- Layer 1: Sector modules until we reach n_vars ----
    ladders: list[list[int]] = []
    negrisk_groups: list[tuple[list[int], bool]] = []
    funnels: list[list[int]] = []
    locks: list[tuple[int, int, float]] = []
    sector_catalysts: list[int] = []
    sector_standalone: list[list[int]] = []
    sector_conts: list[list[int]] = []
    isolated_sectors: set[int] = set()
    sector_macro_parents: dict[int, list[int]] = {}
    sector_bridge_parent: dict[int, Optional[int]] = {}

    sec = 0
    while len(variables) < n_vars:
        rem = n_vars - len(variables)
        # Every 4th sector (starting at sec=2) is truly isolated (Sports/Awards)
        is_iso = (sec >= 2) and (sec % 4 == 2)
        if is_iso:
            isolated_sectors.add(sec)
            sector_macro_parents[sec] = []
            sector_bridge_parent[sec] = None
        else:
            k_par = int(rng.integers(1, min(2, n_hubs) + 1))
            sector_macro_parents[sec] = list(
                int(x) for x in rng.choice(macro_bins, size=k_par, replace=False)
            )
            # Sparse cross-sector causal bridge from a previous non-isolated sector
            prev_non_iso = [s for s in range(sec) if s not in isolated_sectors]
            if prev_non_iso and rng.random() < 0.45:
                sector_bridge_parent[sec] = int(rng.choice(prev_non_iso))
            else:
                sector_bridge_parent[sec] = None

        cat = add_bin(f"s{sec}_catalyst", sec)
        sector_catalysts.append(cat)
        sector_standalone.append([])
        sector_conts.append([])
        rem = n_vars - len(variables)

        # Pick realistic Polymarket blocks within this sector (~12-15 vars target)
        target_sec_vars = min(rem, int(rng.integers(11, 15)))
        added = 0

        # 1. NegRisk multi-outcome exclusive race (3-5 outcomes)
        if target_sec_vars - added >= 3:
            k_cand = int(rng.integers(3, min(4 if sec % 2 == 0 else 5, target_sec_vars - added) + 1))
            exh = bool(rng.random() < 0.30)
            grp = [add_bin(f"s{sec}_nr_{j}", sec) for j in range(k_cand)]
            negrisk_groups.append((grp, exh))
            added += k_cand

        # 2. On even sectors: 3-stage prerequisite funnel; on odd sectors: 3-rung strike/deadline ladder
        # (and add the other one too if room remains!)
        if sec % 2 == 0 and target_sec_vars - added >= 3:
            fun = [add_bin(f"s{sec}_fun_{j}", sec) for j in range(3)]
            funnels.append(fun)
            added += 3
        elif target_sec_vars - added >= 3:
            lad = [add_bin(f"s{sec}_lad_{j}", sec) for j in range(3)]
            ladders.append(lad)  # lad[0]=easy, lad[1]=med, lad[2]=hard
            added += 3

        # 3. Continuous index + 2 locked binary threshold contracts
        if target_sec_vars - added >= 3:
            lo = float(rng.choice([0.0, 10.0, 50.0, 100.0]))
            hi = lo + float(rng.choice([20.0, 50.0, 100.0]))
            c_idx = add_cont(f"s{sec}_idx", sec, lo, hi)
            sector_conts[sec].append(c_idx)
            b1 = add_bin(f"s{sec}_thr_lo", sec)
            b2 = add_bin(f"s{sec}_thr_hi", sec)
            tau1 = round(lo + (hi - lo) * float(rng.uniform(0.32, 0.48)), 2)
            tau2 = round(lo + (hi - lo) * float(rng.uniform(0.58, 0.76)), 2)
            locks.append((b1, c_idx, tau1))
            locks.append((b2, c_idx, tau2))
            added += 3

        # 4. Add second ladder if room remains
        if sec % 2 == 0 and target_sec_vars - added >= 3:
            lad = [add_bin(f"s{sec}_lad_{j}", sec) for j in range(3)]
            ladders.append(lad)
            added += 3

        # 5. Fill remainder of sector with standalone skewed binary markets
        while added < target_sec_vars and len(variables) < n_vars:
            sb = add_bin(f"s{sec}_mkt_{added}", sec)
            sector_standalone[sec].append(sb)
            added += 1

        sec += 1

    D = len(variables)
    n_sectors = sec
    is_binary_arr = np.array(is_binary, dtype=bool)
    sector_arr = np.array(sector_id, dtype=int)

    # ---- Sample exact causal DAG ground truth (400k draws, fast vectorized) ----
    # Generate deterministic structural parameters per node first
    hub_base_p = rng.uniform(0.12, 0.28, size=n_hubs)
    # Hub 1 is correlated with Hub 0 (recession <-> crisis)
    hub_couple = rng.uniform(0.8, 1.4, size=n_hubs)

    cat_params = []
    for s in range(n_sectors):
        base = float(rng.normal(-0.3, 0.8))
        w_m = [float(rng.choice([-1.0, 1.0]) * rng.uniform(0.9, 1.7)) for _ in sector_macro_parents[s]]
        w_b = float(rng.choice([-1.0, 1.0]) * rng.uniform(0.8, 1.4)) if sector_bridge_parent[s] is not None else 0.0
        cat_params.append((base, w_m, w_b))

    X = np.zeros((n_truth, D), dtype=np.float32)

    # Layer 0 draws
    z_h0 = rng.normal(0, 1, size=n_truth)
    X[:, macro_bins[0]] = (z_h0 > -logit(hub_base_p[0]) * 0.58).astype(np.float32)
    # Calibrate hub 0 exact base rate cleanly via quantile
    X[:, macro_bins[0]] = (rng.random(n_truth) < hub_base_p[0]).astype(np.float32)
    for hi_i in range(1, n_hubs):
        p_h = expit(logit(hub_base_p[hi_i]) + hub_couple[hi_i] * (X[:, macro_bins[0]] - hub_base_p[0]))
        X[:, macro_bins[hi_i]] = (rng.random(n_truth) < p_h).astype(np.float32)

    # Macro continuous index: heavy-tailed + strong discrete regime shift
    macro_lat = (
        5.0
        - 1.9 * X[:, macro_bins[0]]
        + (1.2 * X[:, macro_bins[1]] if n_hubs > 1 else 0.0)
        + 1.15 * _student_t(rng, n_truth, df=5.0)
    )
    X[:, macro_idx] = np.clip(macro_lat, 0.05, 9.95).astype(np.float32)
    macro_idx_std = ((X[:, macro_idx] - X[:, macro_idx].mean()) / (X[:, macro_idx].std() + 1e-6)).astype(np.float32)

    # Layer 1 draws per sector
    nr_map = {grp[0]: (grp, exh) for grp, exh in negrisk_groups}
    # Map sector -> its blocks
    sec_nr = {s: [] for s in range(n_sectors)}
    for grp, exh in negrisk_groups:
        sec_nr[sector_id[grp[0]]].append((grp, exh))
    sec_lad = {s: [] for s in range(n_sectors)}
    for lad in ladders:
        sec_lad[sector_id[lad[0]]].append(lad)
    sec_fun = {s: [] for s in range(n_sectors)}
    for fun in funnels:
        sec_fun[sector_id[fun[0]]].append(fun)
    sec_locks = {s: [] for s in range(n_sectors)}
    for b_i, c_i, tau in locks:
        sec_locks[sector_id[c_i]].append((b_i, c_i, tau))

    for s in range(n_sectors):
        cat = sector_catalysts[s]
        base, w_m, w_b = cat_params[s]
        lin = np.full(n_truth, base, dtype=np.float32)
        for p_idx, w in zip(sector_macro_parents[s], w_m):
            lin += w * (X[:, p_idx] - 0.2)
        if s not in isolated_sectors:
            lin += float(rng.choice([-1.0, 1.0]) * rng.uniform(0.35, 0.75)) * macro_idx_std
        if sector_bridge_parent[s] is not None:
            lin += w_b * (X[:, sector_catalysts[sector_bridge_parent[s]]] - 0.4)
        X[:, cat] = (rng.random(n_truth) < expit(lin)).astype(np.float32)

        # Continuous sector index + exact threshold locks
        for c_idx in sector_conts[s]:
            lo, hi = cont_bounds[c_idx]
            z_c = (
                float(rng.normal(0.0, 0.25))
                + float(rng.choice([-1.0, 1.0]) * rng.uniform(0.9, 1.5)) * (X[:, cat] - 0.5)
                + (
                    float(rng.choice([-1.0, 1.0]) * rng.uniform(0.4, 0.8)) * macro_idx_std
                    if s not in isolated_sectors
                    else 0.0
                )
                + 0.75 * _student_t(rng, n_truth, df=5.0)
            )
            u_c = expit(0.75 * z_c)
            X[:, c_idx] = (lo + (hi - lo) * np.clip(u_c, 0.005, 0.995)).astype(np.float32)
        for b_i, c_i, tau in sec_locks[s]:
            X[:, b_i] = (X[:, c_i] > tau).astype(np.float32)

        # NegRisk multi-outcome exclusive races
        for grp, exh in sec_nr[s]:
            k = len(grp)
            # Candidate utilities driven by sector catalyst + idiosyncratic Gumbel/normal
            base_u = rng.normal(0.0, 0.85, size=k).astype(np.float32)
            cat_w = rng.normal(0.0, 1.15, size=k).astype(np.float32)
            scores = (
                base_u[None, :]
                + cat_w[None, :] * (X[:, cat : cat + 1] - 0.5)
                + rng.gumbel(0.0, 1.0, size=(n_truth, k)).astype(np.float32)
            )
            if not exh:
                other = (
                    float(rng.normal(-0.3, 0.4))
                    + rng.gumbel(0.0, 1.0, size=(n_truth, 1)).astype(np.float32)
                )
                all_s = np.concatenate([scores, other], axis=1)
                win = np.argmax(all_s, axis=1)
            else:
                win = np.argmax(scores, axis=1)
            for j, vi in enumerate(grp):
                X[:, vi] = (win == j).astype(np.float32)

        # Monotonic strike / deadline ladders (one heavy-tailed peak/speed latent)
        for lad in sec_lad[s]:
            z_l = (
                float(rng.choice([-1.0, 1.0]) * rng.uniform(1.0, 1.6)) * (X[:, cat] - 0.5)
                + (
                    float(rng.uniform(-0.7, 0.7)) * macro_idx_std
                    if s not in isolated_sectors
                    else 0.0
                )
                + 0.95 * _student_t(rng, n_truth, df=5.0)
            )
            # Rung thresholds ordered easy -> hard
            qs = np.sort(rng.uniform(0.25, 0.92, size=len(lad)))
            taus = np.quantile(z_l, qs)
            for j, vi in enumerate(lad):
                X[:, vi] = (z_l > taus[j]).astype(np.float32)

        # 3-stage prerequisite funnel: stage3 => stage2 => stage1
        for fun in sec_fun[s]:
            p1 = expit(
                float(rng.normal(-0.1, 0.4))
                + float(rng.choice([-1.0, 1.0]) * rng.uniform(0.8, 1.4)) * (X[:, cat] - 0.5)
            )
            s1 = (rng.random(n_truth) < p1).astype(np.float32)
            p2 = expit(
                float(rng.normal(-0.6, 0.4))
                + float(rng.uniform(0.5, 1.1)) * (X[:, cat] - 0.5)
            )
            s2 = s1 * (rng.random(n_truth) < p2).astype(np.float32)
            p3 = expit(float(rng.normal(-0.8, 0.4)))
            s3 = s2 * (rng.random(n_truth) < p3).astype(np.float32)
            X[:, fun[0]], X[:, fun[1]], X[:, fun[2]] = s1, s2, s3

        # Standalone skewed binary markets
        for sb in sector_standalone[s]:
            b0 = float(rng.normal(-1.4, 1.2))  # skewed toward NO (many longshots)
            w_c = float(rng.choice([-1.0, 1.0]) * rng.uniform(0.9, 1.8))
            w_m = (
                float(rng.choice([-1.0, 1.0]) * rng.uniform(0.4, 0.9))
                if (s not in isolated_sectors and sector_macro_parents[s])
                else 0.0
            )
            lin_sb = b0 + w_c * (X[:, cat] - 0.5)
            if w_m != 0.0:
                lin_sb += w_m * (X[:, sector_macro_parents[s][0]] - 0.2)
            X[:, sb] = (rng.random(n_truth) < expit(lin_sb)).astype(np.float32)

    # ---- Compute exact ground-truth moments & probabilities ----
    true_mean = X.mean(axis=0).astype(np.float64)
    bin_indices = [i for i in range(D) if is_binary[i]]
    cont_indices = [i for i in range(D) if not is_binary[i]]
    # Pairwise P(X_i=1, X_j=1) for binaries
    B_all = X[:, bin_indices]
    P2_bin = (B_all.T @ B_all) / n_truth
    bin_pos = {vi: k for k, vi in enumerate(bin_indices)}

    def p_bin(i: int) -> float:
        return float(true_mean[i])

    def p_cond_bin(a: int, b: int, b_val: bool = True) -> float:
        pa, pb = p_bin(a), p_bin(b)
        pab = float(P2_bin[bin_pos[a], bin_pos[b]])
        if b_val:
            return pab / max(pb, 1e-8)
        return (pa - pab) / max(1.0 - pb, 1e-8)

    # Normalized correlation matrix over all variables
    Xc = X - true_mean[None, :]
    sd_x = np.maximum(X.std(axis=0), 1e-6)
    Xn = Xc / sd_x[None, :]
    corr_mat = (Xn.T @ Xn) / n_truth

    # ---- Build realistic Polymarket estimates ----
    def eq_p(vi: int, val: bool = True) -> EqualityProposition:
        return EqualityProposition(variable=var_names[vi], value=val)

    def ineq_p(ci: int, tau: float, gt: bool = True) -> InequalityProposition:
        return InequalityProposition(variable=var_names[ci], threshold=tau, is_lower_bound=gt)

    def clip_p(p: float, lo: float = 0.003) -> float:
        return float(np.clip(p, lo, 1.0 - lo))

    def noisy_p(p: float, sd: float, longshot: bool = False) -> float:
        l = logit(clip_p(p, 1e-4)) + float(rng.normal(0.0, sd))
        if longshot and p < 0.12:
            # Realistic Polymarket longshot overpricing (+0.30 logit bias)
            l += float(rng.uniform(0.20, 0.45))
        return clip_p(float(expit(l)))

    estimates: list = []
    noisy_price: dict[int, float] = {}
    priced_bins: list[int] = []
    unpriced_bins: list[int] = []

    # Hold out ~12% of non-hub binary markets as UNPRICED (must be inferred from links!)
    non_hub_bins = [i for i in bin_indices if sector_id[i] >= 0]
    unpriced_set = set(
        int(x) for x in rng.choice(non_hub_bins, size=max(3, int(0.12 * len(non_hub_bins))), replace=False)
    )

    # Marginal prices for binary markets
    negrisk_member = {vi for grp, _ in negrisk_groups for vi in grp}
    for vi in bin_indices:
        if vi in unpriced_set:
            unpriced_bins.append(vi)
            continue
        priced_bins.append(vi)
        # Catalysts & hubs are liquid (tight sd); others mix liquid & illiquid
        is_liquid = (sector_id[vi] < 0) or (vi in sector_catalysts) or (rng.random() < 0.45)
        if is_liquid:
            sd = float(rng.uniform(0.06, 0.14))
            obs = noisy_p(p_bin(vi), sd, longshot=False)
        else:
            sd = float(rng.uniform(0.22, 0.40))
            obs = noisy_p(p_bin(vi), sd, longshot=True)
        # Slight positive overround on NegRisk outcomes
        if vi in negrisk_member:
            obs = clip_p(obs * float(rng.uniform(1.01, 1.05)))
        noisy_price[vi] = obs
        estimates.append(
            ProbabilityEstimate(id=f"mkt_{vi}", proposition=eq_p(vi), probability=obs, sd=sd)
        )

    # Marginal expectations for continuous indices (coarse macro consensus)
    for ci in cont_indices:
        lo, hi = cont_bounds[ci]
        span = hi - lo
        sd_e = float(0.06 * span)
        mu_obs = float(np.clip(true_mean[ci] + rng.normal(0.0, sd_e), lo + 0.03 * span, hi - 0.03 * span))
        estimates.append(
            ExpectationEstimate(id=f"exp_{ci}", variable=var_names[ci], expected_value=mu_obs, sd=sd_e)
        )

    # Structural constraints (Polymarket logical / arbitrage rules)
    structural_pairs: set[frozenset[int]] = set()
    for lad in ladders:
        # lad[0]=easy, lad[1]=med, lad[2]=hard: P(easy | med) >= 0.995, P(med | hard) >= 0.995
        for j in range(len(lad) - 1):
            easy, hard = lad[j], lad[j + 1]
            estimates.append(
                ConditionalProbabilityEstimate(
                    id=f"lad_{easy}_{hard}",
                    proposition=eq_p(easy),
                    conditions=[eq_p(hard)],
                    probability=0.995,
                    relation="ge",
                    sd=0.35,
                )
            )
            structural_pairs.add(frozenset((easy, hard)))

    for fun in funnels:
        for j in range(len(fun) - 1):
            prev_s, next_s = fun[j], fun[j + 1]
            estimates.append(
                ConditionalProbabilityEstimate(
                    id=f"fun_{prev_s}_{next_s}",
                    proposition=eq_p(prev_s),
                    conditions=[eq_p(next_s)],
                    probability=0.995,
                    relation="ge",
                    sd=0.35,
                )
            )
            structural_pairs.add(frozenset((prev_s, next_s)))

    for grp, exh in negrisk_groups:
        for i_k, a in enumerate(grp):
            for b in grp[i_k + 1 :]:
                estimates.append(
                    ConditionalProbabilityEstimate(
                        id=f"nr_{a}_{b}",
                        proposition=eq_p(a),
                        conditions=[eq_p(b)],
                        probability=0.005,
                        relation="le",
                        sd=0.35,
                    )
                )
                structural_pairs.add(frozenset((a, b)))
        if exh:
            expr = " + ".join(var_names[vi] for vi in grp)
            estimates.append(
                ExpectationEstimate(id=f"nrexh_{grp[0]}", variable=expr, expected_value=1.0, sd=0.05)
            )

    for b_i, c_i, tau in locks:
        # Hard binary-on-continuous threshold lock via two sharp one-sided conditionals
        # (works cleanly for both smooth HMC and exact hard-indicator mixed!)
        estimates.append(
            ConditionalProbabilityEstimate(
                id=f"lck_hi_{b_i}_{c_i}",
                proposition=eq_p(b_i, True),
                conditions=[ineq_p(c_i, tau, gt=True)],
                probability=0.99,
                relation="ge",
                sd=0.30,
            )
        )
        estimates.append(
            ConditionalProbabilityEstimate(
                id=f"lck_lo_{b_i}_{c_i}",
                proposition=eq_p(b_i, True),
                conditions=[ineq_p(c_i, tau, gt=False)],
                probability=0.01,
                relation="le",
                sd=0.30,
            )
        )
        structural_pairs.add(frozenset((b_i, c_i)))

    # Ensure every UNPRICED binary market gets 2 informative links to priced neighbors
    stated_pairs: set[tuple[int, int]] = set()
    link_id = 0

    def add_cond_link(
        a: int, b: int, *, b_val: bool = True, outlier: bool = False, one_sided: bool = False
    ):
        nonlocal link_id
        sd = float(rng.uniform(0.30, 0.50))
        p_true = p_cond_bin(a, b, b_val)
        if outlier:
            p_obs = clip_p(float(expit(rng.normal(0.0, 1.6))))
            rel = "eq"
        elif one_sided:
            if p_true > 0.55:
                rel = "ge"
                p_obs = clip_p(p_true - float(rng.uniform(0.05, 0.14)))
            else:
                rel = "le"
                p_obs = clip_p(p_true + float(rng.uniform(0.05, 0.14)))
        else:
            rel = "eq"
            p_obs = noisy_p(p_true, sd)
        estimates.append(
            ConditionalProbabilityEstimate(
                id=f"lnk_{link_id}",
                proposition=eq_p(a),
                conditions=[eq_p(b, b_val)],
                probability=p_obs,
                relation=rel,
                sd=sd,
            )
        )
        link_id += 1
        stated_pairs.add((a, b))

    for uv in unpriced_bins:
        s = sector_id[uv]
        cat = sector_catalysts[s]
        # Connect to sector catalyst (both cat=True and cat=False if cat != uv)
        if cat != uv and p_bin(cat) > 0.05 and p_bin(cat) < 0.95:
            add_cond_link(uv, cat, b_val=True)
            add_cond_link(uv, cat, b_val=False)
        else:
            # uv IS the catalyst -> connect to macro parent or priced sector member
            peers = [i for i in bin_indices if sector_id[i] == s and i != uv and i not in unpriced_set]
            for par in (sector_macro_parents[s][:1] + peers[:2])[:2]:
                if p_bin(par) > 0.05:
                    add_cond_link(uv, par, b_val=True)
                    add_cond_link(uv, par, b_val=False)

    # Analyst / LLM soft links (~0.95 * n_vars links: within-sector, macro->sector, bridges)
    target_links = int(0.95 * D)
    attempts = 0
    while link_id < target_links and attempts < target_links * 8:
        attempts += 1
        u_type = rng.random()
        s = int(rng.integers(0, n_sectors))
        s_bins = [i for i in bin_indices if sector_id[i] == s]
        if len(s_bins) < 2:
            continue

        # 1. Macro -> sector or cross-sector bridge link (~25%)
        if u_type < 0.25 and s not in isolated_sectors:
            parents = list(sector_macro_parents[s])
            if sector_bridge_parent[s] is not None:
                parents.append(sector_catalysts[sector_bridge_parent[s]])
            if not parents:
                continue
            b = int(rng.choice(parents))
            a = int(rng.choice(s_bins))
            if a == b or frozenset((a, b)) in structural_pairs or p_bin(b) < 0.04:
                continue
            bad = rng.random() < 0.06
            # Occasionally emit a 2-condition conjunction (hub & catalyst)
            cat = sector_catalysts[s]
            if rng.random() < 0.35 and a != cat and b != cat:
                mask = (X[:, b] > 0.5) & (X[:, cat] > 0.5)
                if mask.sum() > 1500:
                    p_t = float(X[mask, a].mean())
                    sd = 0.45
                    p_o = clip_p(float(expit(rng.normal(0.0, 1.5)))) if bad else noisy_p(p_t, sd)
                    estimates.append(
                        ConditionalProbabilityEstimate(
                            id=f"lnk2_{link_id}",
                            proposition=eq_p(a),
                            conditions=[eq_p(b), eq_p(cat)],
                            probability=p_o,
                            sd=sd,
                        )
                    )
                    link_id += 1
                    stated_pairs.add((a, b))
                    continue
            add_cond_link(a, b, b_val=(rng.random() > 0.2), outlier=bad, one_sided=(rng.random() < 0.15))

        # 2. Correlation estimate (~14%)
        elif u_type < 0.39:
            pool = s_bins + sector_conts[s] + (sector_macro_parents[s] if s not in isolated_sectors else [])
            if len(pool) < 2:
                continue
            a, b = (int(x) for x in rng.choice(pool, size=2, replace=False))
            if frozenset((a, b)) in structural_pairs:
                continue
            bad = rng.random() < 0.06
            r_true = float(corr_mat[a, b])
            r_obs = float(np.clip(rng.uniform(-0.7, 0.7) if bad else r_true + rng.normal(0.0, 0.08), -0.92, 0.92))
            estimates.append(
                CorrelationEstimate(
                    id=f"corr_{link_id}",
                    variable_a=var_names[a],
                    variable_b=var_names[b],
                    correlation=r_obs,
                    sd=0.14,
                )
            )
            link_id += 1
            if is_binary[a] and is_binary[b]:
                stated_pairs.add((a, b))

        # 3. Conditional expectation E[cont_idx | binary] (~12%)
        elif u_type < 0.51 and (sector_conts[s] or s not in isolated_sectors):
            c_pool = sector_conts[s] + ([macro_idx] if s not in isolated_sectors else [])
            ci = int(rng.choice(c_pool))
            b_pool = [i for i in s_bins if frozenset((i, ci)) not in structural_pairs and p_bin(i) > 0.05]
            if not b_pool:
                continue
            b = int(rng.choice(b_pool))
            mask = X[:, b] > 0.5
            lo, hi = cont_bounds[ci]
            span = hi - lo
            w = 0.07 * span
            bad = rng.random() < 0.06
            mu = float(rng.uniform(lo + 0.1 * span, hi - 0.1 * span)) if bad else float(X[mask, ci].mean() + rng.normal(0.0, w))
            mu = float(np.clip(mu, lo + 0.03 * span, hi - 0.03 * span))
            estimates.append(
                ConditionalExpectationEstimate(
                    id=f"cexp_{link_id}",
                    variable=var_names[ci],
                    conditions=[eq_p(b)],
                    expected_value=mu,
                    sd=w,
                )
            )
            link_id += 1

        # 4. Within-sector pairwise conditional (~49%)
        else:
            a, b = (int(x) for x in rng.choice(s_bins, size=2, replace=False))
            if frozenset((a, b)) in structural_pairs or p_bin(b) < 0.04 or p_bin(b) > 0.96:
                continue
            bad = rng.random() < 0.06
            add_cond_link(a, b, b_val=(rng.random() > 0.2), outlier=bad, one_sided=(rng.random() < 0.18))

    # ---- Build held-out evaluation query suites ----
    stated_undir = {frozenset((a, b)) for a, b in stated_pairs} | structural_pairs

    # 1. Stated conditional queries
    stated_q = []
    for a, b in sorted(stated_pairs):
        if is_binary[a] and is_binary[b] and p_bin(b) > 0.02 and p_bin(a) > 0.005:
            stated_q.append((a, [b], p_cond_bin(a, b, True)))

    # 2. Unstated same-sector 2-hop pairs (never directly linked!)
    unstated_cands = []
    for s in range(n_sectors):
        s_bins = [i for i in bin_indices if sector_id[i] == s]
        for a in s_bins:
            for b in s_bins:
                if a == b or frozenset((a, b)) in stated_undir:
                    continue
                if p_bin(b) > 0.03 and p_bin(a) > 0.005:
                    unstated_cands.append((a, [b], p_cond_bin(a, b, True)))
    rng.shuffle(unstated_cands)
    unstated_q = unstated_cands[: min(1500, len(unstated_cands))]

    # 3. Rare 2-condition regime-shock conjunctions (P(cond) in [0.01, 0.14])
    shock_q = []
    for s in range(n_sectors):
        if s in isolated_sectors or not sector_macro_parents[s]:
            continue
        hub = sector_macro_parents[s][0]
        cat = sector_catalysts[s]
        mask = (X[:, hub] > 0.5) & (X[:, cat] > 0.5)
        p_c = float(mask.mean())
        if 0.01 <= p_c <= 0.18:
            for a in [i for i in bin_indices if sector_id[i] == s and i != cat]:
                if p_bin(a) > 0.01:
                    shock_q.append((a, [hub, cat], float(X[mask, a].mean())))
    # Also test (hub=1, non-cat member=1) shocks
    for s in range(n_sectors):
        if s in isolated_sectors or not sector_macro_parents[s]:
            continue
        hub = sector_macro_parents[s][0]
        s_bins = [i for i in bin_indices if sector_id[i] == s and i != sector_catalysts[s]]
        if len(s_bins) >= 2:
            b = s_bins[0]
            mask = (X[:, hub] > 0.5) & (X[:, b] > 0.5)
            if 0.01 <= float(mask.mean()) <= 0.15:
                for a in s_bins[1:4]:
                    shock_q.append((a, [hub, b], float(X[mask, a].mean())))

    # 4. Truly independent cross-sector pairs (isolated sector vs macro / other sectors)
    indep_pairs = []
    iso_bins = [i for i in bin_indices if sector_id[i] in isolated_sectors]
    other_bins = [i for i in bin_indices if sector_id[i] not in isolated_sectors]
    for a in iso_bins:
        for b in other_bins:
            if p_bin(b) > 0.08 and p_bin(b) < 0.92 and p_bin(a) > 0.02:
                indep_pairs.append((a, b, p_bin(a)))
    rng.shuffle(indep_pairs)
    indep_pairs = indep_pairs[: min(1000, len(indep_pairs))]

    meta = {
        "n_vars": D,
        "n_bin": int(is_binary_arr.sum()),
        "n_cont": int((~is_binary_arr).sum()),
        "n_sectors": n_sectors,
        "n_isolated": len(isolated_sectors),
        "n_estimates": len(estimates),
        "n_priced_bin": len(priced_bins),
        "n_unpriced_bin": len(unpriced_bins),
        "n_ladders": len(ladders),
        "n_negrisk": len(negrisk_groups),
        "n_funnels": len(funnels),
        "n_locks": len(locks),
        "n_stated_q": len(stated_q),
        "n_unstated_q": len(unstated_q),
        "n_shock_q": len(shock_q),
        "n_indep_q": len(indep_pairs),
    }

    return PolymarketExchange(
        n_vars=D,
        variables=variables,
        estimates=estimates,
        var_names=var_names,
        is_binary=is_binary_arr,
        sector_id=sector_arr,
        isolated_sectors=isolated_sectors,
        ladders=ladders,
        negrisk_groups=negrisk_groups,
        funnels=funnels,
        locks=locks,
        priced_bins=priced_bins,
        unpriced_bins=unpriced_bins,
        noisy_price=noisy_price,
        stated_queries=stated_q,
        unstated_queries=unstated_q,
        shock_queries=shock_q,
        indep_pairs=indep_pairs,
        true_marginals=true_mean,
        meta=meta,
    )


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------
def _bernoulli_kl(t: np.ndarray, p: np.ndarray, eps: float = 1e-4) -> np.ndarray:
    t = np.clip(t, 1e-9, 1.0 - 1e-9)
    p = np.clip(p, eps, 1.0 - eps)
    return t * np.log(t / p) + (1.0 - t) * np.log((1.0 - t) / (1.0 - p))


def score_exchange(ex: PolymarketExchange, X: Optional[np.ndarray]) -> dict:
    """Score sample matrix ``X`` (or ``None`` for the prices-only null baseline)."""
    if X is None:
        # Null baseline: trust noisy prices on priced markets, predict 0.30 prior on unpriced,
        # ignore all conditioning / links.
        p_hat = np.full(ex.n_vars, 0.30, dtype=np.float64)
        for vi, pv in ex.noisy_price.items():
            p_hat[vi] = pv

        def eval_q_null(qs):
            if not qs:
                return float("nan")
            t = np.array([q[2] for q in qs])
            p = np.array([p_hat[q[0]] for q in qs])
            return 1e3 * float(_bernoulli_kl(t, p).mean())

        t_pr = ex.true_marginals[ex.priced_bins]
        p_pr = p_hat[ex.priced_bins]
        t_un = ex.true_marginals[ex.unpriced_bins]
        p_un = p_hat[ex.unpriced_bins]
        return {
            "marg_kl": 1e3 * float(_bernoulli_kl(t_pr, p_pr).mean()),
            "unpr_kl": 1e3 * float(_bernoulli_kl(t_un, p_un).mean()),
            "unpr_mae": float(np.abs(t_un - p_un).mean()),
            "stat_kl": eval_q_null(ex.stated_queries),
            "unst_kl": eval_q_null(ex.unstated_queries),
            "shck_kl": eval_q_null(ex.shock_queries),
            "indep_mae": 0.0,  # independent prices trivially have zero cross dependence
            "arb_lad": float("nan"),
            "arb_nr": float("nan"),
            "arb_lck": float("nan"),
        }

    B = (X > 0.5)  # valid for binary columns
    p1 = B.mean(axis=0)

    def eval_q(qs):
        if not qs:
            return float("nan")
        ts, ps = [], []
        for a, conds, t_val in qs:
            if len(conds) == 1:
                m = B[:, conds[0]]
            else:
                m = B[:, conds[0]] & B[:, conds[1]]
            cnt = int(m.sum())
            # Laplace shrinkage toward marginal p1[a] with pseudo-count 1 to avoid 0/0
            p_est = (float((m & B[:, a]).sum()) + float(p1[a])) / (cnt + 1.0)
            ts.append(t_val)
            ps.append(p_est)
        return 1e3 * float(_bernoulli_kl(np.array(ts), np.array(ps)).mean())

    t_pr = ex.true_marginals[ex.priced_bins]
    p_pr = p1[ex.priced_bins]
    t_un = ex.true_marginals[ex.unpriced_bins]
    p_un = p1[ex.unpriced_bins]

    # Spurious dependence on genuinely independent pairs: |P_model(a|b) - P_model(a)|
    indep_errs = []
    for a, b, _ in ex.indep_pairs:
        m = B[:, b]
        cnt = int(m.sum())
        if cnt >= 20:
            p_ab = float((m & B[:, a]).sum()) / cnt
            indep_errs.append(abs(p_ab - float(p1[a])))

    # Arbitrage violations
    lad_v = []
    for lad in ex.ladders:
        for j in range(len(lad) - 1):
            lad_v.append(float((B[:, lad[j + 1]] & (~B[:, lad[j]])).mean()))
    for fun in ex.funnels:
        for j in range(len(fun) - 1):
            lad_v.append(float((B[:, fun[j + 1]] & (~B[:, fun[j]])).mean()))

    nr_v = []
    for grp, _ in ex.negrisk_groups:
        s_cnt = B[:, grp].sum(axis=1)
        nr_v.append(float((s_cnt > 1).mean()))

    lck_v = []
    for b_i, c_i, tau in ex.locks:
        mismatch = B[:, b_i] != (X[:, c_i] > tau)
        lck_v.append(float(mismatch.mean()))

    return {
        "marg_kl": 1e3 * float(_bernoulli_kl(t_pr, p_pr).mean()),
        "unpr_kl": 1e3 * float(_bernoulli_kl(t_un, p_un).mean()),
        "unpr_mae": float(np.abs(t_un - p_un).mean()),
        "stat_kl": eval_q(ex.stated_queries),
        "unst_kl": eval_q(ex.unstated_queries),
        "shck_kl": eval_q(ex.shock_queries),
        "indep_mae": float(np.mean(indep_errs)) if indep_errs else float("nan"),
        "arb_lad": float(np.mean(lad_v)) if lad_v else 0.0,
        "arb_nr": float(np.mean(nr_v)) if nr_v else 0.0,
        "arb_lck": float(np.mean(lck_v)) if lck_v else 0.0,
    }


def _mixing_metrics(X: np.ndarray, n_chains: int, sample_sec: float) -> dict:
    n_draws = X.shape[0] // n_chains
    if n_draws < 2:
        return {"ac1_med": float("nan"), "ac1_max": float("nan"), "ess_per_sec": 0.0}
    traj = X[: n_draws * n_chains].reshape(n_draws, n_chains, X.shape[1])
    x0 = traj[:-1].reshape(-1, X.shape[1])
    x1 = traj[1:].reshape(-1, X.shape[1])
    m0, m1 = x0.mean(axis=0), x1.mean(axis=0)
    s0, s1 = x0.std(axis=0), x1.std(axis=0)
    valid = (s0 > 1e-6) & (s1 > 1e-6)
    ac1 = np.zeros(X.shape[1], dtype=np.float64)
    if valid.any():
        ac1[valid] = ((x0[:, valid] - m0[valid]) * (x1[:, valid] - m1[valid])).mean(axis=0) / (
            s0[valid] * s1[valid]
        )
    ac1 = np.clip(ac1, -0.99, 0.999)
    av = ac1[valid] if valid.any() else np.zeros(1)
    ac1_med = float(np.median(av))
    ac1_max = float(np.max(av))
    tau = (1.0 + max(ac1_max, 0.0)) / max(1.0 - max(ac1_max, 0.0), 1e-3)
    ess = float(X.shape[0]) / tau
    return {"ac1_med": ac1_med, "ac1_max": ac1_max, "ess_per_sec": ess / max(sample_sec, 1e-6)}


def _report_metrics(info: dict, X: np.ndarray) -> dict:
    rows = evaluate_report_rows(info["builder"]._report_rows, X)
    rels = []
    for r in rows:
        err = abs(r["error"])
        if r.get("kind") in ("expect_nll", "cond_expect_nll", "expect_eq"):
            rels.append(err / max(abs(r["target"]), 1.0))
        else:
            rels.append(err)
    rels = np.asarray(rels, dtype=np.float64) if rels else np.zeros(1)
    return {"rep_med": float(np.median(rels)), "rep_p90": float(np.quantile(rels, 0.90))}


# ---------------------------------------------------------------------------
# Pre-upgrade HEAD baseline + Neural EBM adapters
# ---------------------------------------------------------------------------
_HEAD_FIT_TERMS = None


def _get_head_fit_terms():
    global _HEAD_FIT_TERMS
    if _HEAD_FIT_TERMS is not None:
        return _HEAD_FIT_TERMS

    mcmc_src = subprocess.check_output(
        ["git", "show", "HEAD:calibrated_response/maxent_smm/mcmc.py"], text=True
    )
    ts_src = subprocess.check_output(
        ["git", "show", "HEAD:calibrated_response/maxent_smm/term_solver.py"], text=True
    )

    head_mcmc = types.ModuleType("_head_mcmc")
    sys.modules["_head_mcmc"] = head_mcmc
    exec(compile(mcmc_src, "<HEAD:mcmc.py>", "exec"), head_mcmc.__dict__)

    head_ts = types.ModuleType("_head_term_solver")
    sys.modules["_head_term_solver"] = head_ts
    orig_mcmc = sys.modules.get("calibrated_response.maxent_smm.mcmc")
    sys.modules["calibrated_response.maxent_smm.mcmc"] = head_mcmc
    try:
        exec(compile(ts_src, "<HEAD:term_solver.py>", "exec"), head_ts.__dict__)
    finally:
        if orig_mcmc is not None:
            sys.modules["calibrated_response.maxent_smm.mcmc"] = orig_mcmc
        else:
            sys.modules.pop("calibrated_response.maxent_smm.mcmc", None)

    _HEAD_FIT_TERMS = head_ts.fit_terms
    return _HEAD_FIT_TERMS


def _fit_neural_ebm(
    variables,
    estimates,
    *,
    hidden_sizes: list[int],
    n_freqs: int = 4,
    sampler: str = "mixed",
    steps: int = 400,
    n_chains: int = 1024,
    mcmc_steps: int = 3,
    lr: float = 3e-3,
    entropy_reg: float = 1.0,
    grad_clip: float = 5.0,
    seed: int = 0,
):
    use_mixed = sampler == "mixed"
    b, terms, _ = compile_estimates(variables, estimates, st_indicators=use_mixed)
    lower = np.asarray(b.model.lower, np.float32)
    span = np.asarray(b.model.span, np.float32)
    n_vars = len(lower)
    is_bin = [isinstance(v, BinaryVariable) for v in variables]

    tn = rescale_terms(terms, lower, span)
    H, Phi = stack_terms(tn)

    model = NeuralEnergyModel(n_vars=n_vars, hidden_sizes=hidden_sizes, n_freqs=n_freqs)
    energy_fn = model.energy_fn_flat
    theta = model.pack_params(model.init_params(jax.random.PRNGKey(seed)))
    n_params = int(theta.shape[0])

    kernel = (
        make_mixed_kernel(energy_fn, is_bin)
        if use_mixed
        else make_hmc_kernel(energy_fn, step_size=0.02, num_leapfrog=8)
    )
    state = kernel.init(n_chains, n_vars, jax.random.PRNGKey(seed))
    grad_fn = build_term_grad(energy_fn, tn)
    ent_grad_fn = build_entropy_grad(energy_fn) if entropy_reg else None
    penalty_fn = jax.jit(lambda st: Phi(jnp.mean(H(st), axis=0), st.shape[0]))

    lr_sched = optax.cosine_decay_schedule(float(lr), max(steps, 1))
    opt = optax.adam(lr_sched, b1=0.0, b2=0.95)
    opt_state = opt.init(theta)
    max_gnorm = float(grad_clip) * float(np.sqrt(n_params))

    history = {"penalty": [], "accept_rate": []}
    for _ in range(steps):
        state = kernel.step(theta, state, mcmc_steps, True)
        log_w = getattr(state, "log_w", None)
        g = grad_fn(theta, state.states, log_w=log_w)
        if ent_grad_fn is not None:
            g = g - entropy_reg * ent_grad_fn(theta, state.states, log_w=log_w)
        gn = jnp.linalg.norm(g)
        g = jnp.where(gn > max_gnorm, g * (max_gnorm / jnp.maximum(gn, 1e-8)), g)
        updates, opt_state = opt.update(g, opt_state, theta)
        theta = optax.apply_updates(theta, updates)
        history["penalty"].append(float(penalty_fn(state.states)))
        history["accept_rate"].append(float(state.accept_rate))

    def sample(n: int, *, n_warmup: int = 200, thin: int = 3, seed: int = seed + 1):
        s = kernel.init(n_chains, n_vars, jax.random.PRNGKey(seed))
        if kernel.warmup is not None:
            s = kernel.warmup(theta, s, n_warmup)
        else:
            for _ in range(n_warmup):
                s = kernel.step(theta, s, 1, True)
        out = []
        while sum(len(o) for o in out) < n:
            s = kernel.step(theta, s, thin, False)
            out.append(np.asarray(s.states))
        u = np.concatenate(out, axis=0)[:n]
        return lower + span * u

    return theta, {
        "builder": b,
        "sample": sample,
        "history": history,
        "n_params": n_params,
        "basis_rank": n_params,
    }


# ---------------------------------------------------------------------------
# Runner & table printer
# ---------------------------------------------------------------------------
def run_one(
    ex: PolymarketExchange,
    approach: str,
    *,
    steps: int,
    n_chains: int,
    mcmc_steps: int,
    n_eval: int,
    seed: int,
) -> dict:
    if approach == "prices_only":
        sc = score_exchange(ex, None)
        return {
            "n_vars": ex.n_vars,
            "approach": approach,
            **sc,
            "fit_sec": 0.0,
            "sample_sec": 0.0,
            "n_params": 0,
            "basis_rank": 0,
            "ac1_med": float("nan"),
            "ac1_max": float("nan"),
            "ess_per_sec": float("nan"),
            "rep_med": float("nan"),
            "rep_p90": float("nan"),
        }

    t0 = time.time()
    if approach == "orig_ebm":
        _, info = _get_head_fit_terms()(
            ex.variables, ex.estimates,
            steps=steps, n_chains=n_chains, mcmc_steps=mcmc_steps, seed=seed,
        )
    elif approach == "hmc":
        _, info = fit_terms(
            ex.variables, ex.estimates,
            steps=steps, n_chains=n_chains, mcmc_steps=mcmc_steps,
            sampler="hmc", seed=seed,
        )
    elif approach == "mixed_fast":
        _, info = fit_terms(
            ex.variables, ex.estimates,
            steps=steps, n_chains=n_chains, mcmc_steps=mcmc_steps,
            sampler="mixed", pool_sweeps=False, seed=seed,
        )
    elif approach == "mixed":
        _, info = fit_terms(
            ex.variables, ex.estimates,
            steps=steps, n_chains=n_chains, mcmc_steps=mcmc_steps,
            sampler="mixed", pool_sweeps=True, seed=seed,
        )
    elif approach == "neural_32":
        _, info = _fit_neural_ebm(
            ex.variables, ex.estimates,
            hidden_sizes=[32], n_freqs=4, sampler="mixed",
            steps=steps, n_chains=n_chains, mcmc_steps=mcmc_steps, seed=seed,
        )
    elif approach == "neural_64x32":
        _, info = _fit_neural_ebm(
            ex.variables, ex.estimates,
            hidden_sizes=[64, 32], n_freqs=4, sampler="mixed",
            steps=steps, n_chains=n_chains, mcmc_steps=mcmc_steps, seed=seed,
        )
    elif approach == "neural_hmc":
        _, info = _fit_neural_ebm(
            ex.variables, ex.estimates,
            hidden_sizes=[64, 32], n_freqs=4, sampler="hmc",
            steps=steps, n_chains=n_chains, mcmc_steps=mcmc_steps, seed=seed,
        )
    else:
        raise ValueError(f"unknown approach {approach!r}")
    fit_sec = time.time() - t0

    t1 = time.time()
    X = info["sample"](n_eval, n_warmup=200, thin=3, seed=seed + 100)
    sample_sec = time.time() - t1

    sc = score_exchange(ex, X)
    mix = _mixing_metrics(X, n_chains, sample_sec)
    rep = _report_metrics(info, X)

    return {
        "n_vars": ex.n_vars,
        "approach": approach,
        **sc,
        "fit_sec": fit_sec,
        "sample_sec": sample_sec,
        "n_params": int(info.get("n_params", 0)),
        "basis_rank": int(info.get("basis_rank", info.get("n_params", 0))),
        **mix,
        **rep,
    }


def print_table(rows: list[dict], title: str):
    print("\n" + "=" * 148)
    print(f"INDEPENDENT POLYMARKET CAUSAL DAG BENCHMARK — {title}")
    print("KL in millinats (lower=better) | Unpr=unpriced market inference | Indep=|P(A|B)-P(A)| | Arb=Lad/NegRisk/Lock viol")
    print("=" * 148)
    hdr = (
        f"{'D':>3} | {'Approach':<12} | {'K/r':>9} | {'Fit/Smp':>11} | "
        f"{'Marg':>5} {'Unpr':>5} {'Stat':>5} {'Unst':>5} {'Shck':>5} | "
        f"{'Indep':>5} | {'Lad/NR/Lck':>17} | {'RepM/P90':>11} | {'AC1m/M':>10} | {'ESS/s':>6}"
    )
    print(hdr)
    print("-" * 148)
    for r in rows:
        kr = f"{r['n_params']}/{r['basis_rank']}" if r["n_params"] else "—"
        fs = f"{r['fit_sec']:4.0f}/{r['sample_sec']:3.0f}s" if r["fit_sec"] > 0 else "—"
        arb = (
            f"{r['arb_lad']:.3f}/{r['arb_nr']:.3f}/{r['arb_lck']:.3f}"
            if np.isfinite(r["arb_lad"])
            else "—"
        )
        rp = f"{r['rep_med']:.3f}/{r['rep_p90']:.3f}" if np.isfinite(r["rep_med"]) else "—"
        ac = f"{r['ac1_med']:.2f}/{r['ac1_max']:.2f}" if np.isfinite(r["ac1_max"]) else "—"
        es = f"{r['ess_per_sec']:6.0f}" if np.isfinite(r["ess_per_sec"]) else "     —"
        print(
            f"{r['n_vars']:>3} | {r['approach']:<12} | {kr:>9} | {fs:>11} | "
            f"{r['marg_kl']:5.1f} {r['unpr_kl']:5.1f} {r['stat_kl']:5.1f} "
            f"{r['unst_kl']:5.1f} {r['shck_kl']:5.1f} | "
            f"{r['indep_mae']:5.3f} | {arb:>17} | {rp:>11} | {ac:>10} | {es}"
        )
    print("=" * 148)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sizes", type=int, nargs="+", default=[50, 100, 200])
    ap.add_argument(
        "--approaches",
        nargs="+",
        default=["prices_only", "orig_ebm", "hmc", "mixed_fast", "mixed"],
    )
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--n-chains", type=int, default=1024)
    ap.add_argument("--mcmc-steps", type=int, default=3)
    ap.add_argument("--n-eval", type=int, default=16384)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tag", default="poly_dag")
    args = ap.parse_args()

    rows = []
    for n in args.sizes:
        t_gen = time.time()
        ex = build_polymarket_exchange(n_vars=n, seed=args.seed)
        print(
            f"\n[Polymarket DAG D={ex.n_vars}] gen={time.time()-t_gen:.1f}s | {ex.meta}",
            flush=True,
        )
        for app in args.approaches:
            print(f"  -> D={ex.n_vars} {app} ...", flush=True)
            r = run_one(
                ex, app,
                steps=args.steps,
                n_chains=args.n_chains,
                mcmc_steps=args.mcmc_steps,
                n_eval=args.n_eval,
                seed=args.seed,
            )
            rows.append(r)
            print(
                f"     fit={r['fit_sec']:.1f}s smp={r['sample_sec']:.1f}s | "
                f"KL(M/U/St/Us/Sh)={r['marg_kl']:.1f}/{r['unpr_kl']:.1f}/{r['stat_kl']:.1f}/"
                f"{r['unst_kl']:.1f}/{r['shck_kl']:.1f} Indep={r['indep_mae']:.3f} "
                f"Arb={r['arb_lad']:.3f}/{r['arb_nr']:.3f}/{r['arb_lck']:.3f} "
                f"AC1={r['ac1_med']:.2f}/{r['ac1_max']:.2f}",
                flush=True,
            )

    print_table(rows, f"{args.tag} (steps={args.steps}, chains={args.n_chains}, seed={args.seed})")
    out_path = OUT_DIR / f"{args.tag}.json"
    with open(out_path, "w") as f:
        json.dump(rows, f, indent=2)
    print(f"Saved -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
