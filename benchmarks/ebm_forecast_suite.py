"""Two-tier benchmark suite for energy models (`maxent_smm`) on 1.b forecasting problems.

Tier 1 (`--mode litmus`, ~20-35s total) — rapid iteration litmus tests:
  L1: spacex_ipo      (D=9: 8b/1c, E=23)  — real SpaceX-IPO forecast, EXACT 2^8 x 1D quad truth!
  L2: synth_market    (D=8: 4b/4c, E=28)  — synthetic mixed causal prediction market, exact p* truth!
  L3: v2_dexusuk      (D=8: 4b/4c, E=64)  — real dense v2 Metaculus elicitation (~140 features!)
  L4a: p1b_tight      (D=3, E=3)          — 3-decimal precision guard (exact quad)
  L4b: p4_asym_bimod  (D=2, E=3)          — asymmetric bimodal barrier & changing-E lag guard (exact)
  L4c: prereq_m4      (D=5: 5b, E=8)      — m=4 prerequisite rare-corner guard (exact 2^5 enum)

Tier 2 (`--mode validate`, ~3-4m) — full validation pass on winning candidates:
  - Higher chains/steps & 3 seeds on L1, L2
  - 4 diverse real v2 Metaculus problems (DEXUSUK, IIgUPUpq6E, GASREGW, 40864)
  - All exact guards (P1b, P4, prereq_m4) at high precision
  - P5: 100-variable ring scaling guard (exact 2x2 transfer matrix)

Usage:
    uv run python benchmarks/ebm_forecast_suite.py --mode litmus
    uv run python benchmarks/ebm_forecast_suite.py --mode litmus --only spacex_ipo synth_market
    uv run python benchmarks/ebm_forecast_suite.py --mode validate
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Callable, Optional

import jax
import jax.numpy as jnp
import numpy as np
from pydantic import TypeAdapter
from scipy.optimize import minimize

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmarks.ebm_ablation import (
    build_p1, build_p4_asymmetric, build_p5_ring_100,
    measure_sampling_and_autocorr,
)
from calibrated_response.maxent_smm.term_gradient import stack_terms
from calibrated_response.maxent_smm.term_solver import (
    compile_estimates, constraint_report, fit_terms, rescale_terms,
)
from calibrated_response.models.natural_response import parse_natural_syntax as est
from calibrated_response.models.query import (
    ConditionalExpectationEstimate, ConditionalProbabilityEstimate,
    CorrelationEstimate, EqualityProposition, EquationEstimate, EstimateUnion,
    ExpectationEstimate, InequalityProposition, ProbabilityEstimate,
)
from calibrated_response.models.variable import BinaryVariable, ContinuousVariable

OUT_DIR = Path(__file__).resolve().parent / "results" / "ebm_forecast_suite"
OUT_DIR.mkdir(parents=True, exist_ok=True)
V2_CACHE = ROOT / "metaculus" / "caches" / "v2" / "llm_cache_v2.json"

_EST_ADAPTER = TypeAdapter(EstimateUnion)
_VAR_CLASSES = {"BinaryVariable": BinaryVariable, "ContinuousVariable": ContinuousVariable}


def _v(name: str, lo: float = 0.0, hi: float = 1.0) -> ContinuousVariable:
    return ContinuousVariable(name=name, description=name, lower_bound=lo, upper_bound=hi, unit="u")


def _b(name: str) -> BinaryVariable:
    return BinaryVariable(name=name, description=name)


# ===========================================================================
# L1: SpaceX IPO Causal Pipeline (8 binary + 1 continuous, EXACT 2^8 x 1D quad)
# ===========================================================================
def build_spacex_ipo(litmus: bool = True):
    """Ported from benchmarks/colab_spacex_ipo_forecast.ipynb with exact ground truth."""
    V = [
        _b("musk_intent"),
        _b("market_window"),
        _b("starship_setback"),
        _b("board_decision"),
        _b("s1_filed"),
        _b("ipo_by_aug"),
        _b("ipo_by_eoy"),
        _b("starlink_only"),
        _v("valuation_b", 100.0, 1200.0),
    ]
    E = [
        est("P(musk_intent = True) = 0.45 ~ 0.8"),
        est("P(market_window = True) = 0.70 ~ 1.0"),
        est("P(starship_setback = True) = 0.35 ~ 1.0"),
        est("P(board_decision = True | musk_intent = True) = 0.55 ~ 0.8"),
        est("P(board_decision = True | musk_intent = False) = 0.02 ~ 0.7"),
        est("P(s1_filed = True | board_decision = True) = 0.55 ~ 0.8"),
        est("P(s1_filed = True | board_decision = False) = 0.01 ~ 0.7"),
        est("P(ipo_by_aug = True | s1_filed = True) = 0.25 ~ 0.8"),
        est("P(ipo_by_aug = True | s1_filed = False) = 0.005 ~ 0.7"),
        est("P(ipo_by_eoy = True | s1_filed = True) = 0.75 ~ 0.8"),
        est("P(ipo_by_eoy = True | s1_filed = False, musk_intent = True) = 0.15 ~ 1.0"),
        est("P(ipo_by_eoy = True | musk_intent = False) = 0.01 ~ 0.7"),
        est("P(ipo_by_eoy = True | ipo_by_aug = True) = 0.99 ~ 0.4"),
        est("P(ipo_by_eoy = True | market_window = False) = 0.04 ~ 0.9"),
        est("P(ipo_by_eoy = True | starship_setback = True) = 0.08 ~ 1.0"),
        est("P(ipo_by_aug = True) = 0.06 ~ 0.7"),
        est("P(ipo_by_eoy = True) = 0.22 ~ 0.8"),
        est("P(s1_filed = True) = 0.20 ~ 1.0"),
        est("P(starlink_only = True | ipo_by_eoy = True) = 0.75 ~ 0.7"),
        est("E[valuation_b | ipo_by_eoy = True] = 550 ~ 150"),
        est("P(valuation_b > 400 | ipo_by_eoy = True) = 0.75 ~ 0.8"),
        est("P(valuation_b > 800 | ipo_by_eoy = True) = 0.15 ~ 0.9"),
        est("E[valuation_b | ipo_by_eoy = False] = 420 ~ 80"),
    ]

    # Exact reference on hard binary corners {0.25, 0.75}^8 x 80-bin continuous grid
    b_ref, terms_ref, _ = compile_estimates(V, E, st_indicators=True)
    lower = np.asarray(b_ref.model.lower, np.float32)
    span = np.asarray(b_ref.model.span, np.float32)
    tn_ref = rescale_terms(terms_ref, lower, span)
    H_ref, Phi_ref = stack_terms(tn_ref)

    M_v = 80
    corners = np.array(
        [[(idx >> bit) & 1 for bit in range(8)] for idx in range(256)],
        dtype=np.float32,
    )
    # Place binary coords at 0.25 / 0.75 so hard (x > 0.5) matches {0, 1} cleanly
    corners_u = np.where(corners > 0.5, 0.75, 0.25)
    v_grid = ((np.arange(M_v, dtype=np.float32) + 0.5) / M_v)
    # Build (256 * M_v, 9) grid
    pts_b = np.repeat(corners_u, M_v, axis=0)
    pts_v = np.tile(v_grid, 256)[:, None]
    pts = np.concatenate([pts_b, pts_v], axis=1)  # (20480, 9)
    n_grid = pts.shape[0]
    w_unif = np.full(n_grid, 1.0 / n_grid, dtype=np.float64)

    hp = np.asarray(H_ref(jnp.asarray(pts, jnp.float32)), dtype=np.float64)  # (20480, K)
    # Normalize features for BFGS conditioning, then unscale back to raw theta
    hp_sd = np.std(hp, axis=0)
    hp_sd = np.where(hp_sd > 1e-8, hp_sd, 1.0)
    hp_n = hp / hp_sd

    phi_vg = jax.jit(jax.value_and_grad(lambda m: Phi_ref(m, 1_000_000)))
    val_orig = 100.0 + 1100.0 * pts[:, 8].astype(np.float64)
    b_mat = (pts[:, :8] > 0.5).astype(np.float64)

    def _metrics_from_weights(p: np.ndarray) -> dict[str, float]:
        p_s1 = float(p @ b_mat[:, 4])
        p_aug = float(p @ b_mat[:, 5])
        p_eoy = float(p @ b_mat[:, 6])
        p_eoy_s1 = float(p @ (b_mat[:, 6] * b_mat[:, 4])) / max(p_s1, 1e-12)
        p_aug_nos1 = float(p @ (b_mat[:, 5] * (1.0 - b_mat[:, 4]))) / max(1.0 - p_s1, 1e-12)
        p_eoy_aug = float(p @ (b_mat[:, 6] * b_mat[:, 5])) / max(p_aug, 1e-12)
        e_val_ipo = float(p @ (val_orig * b_mat[:, 6])) / max(p_eoy, 1e-12)
        e_val_no = float(p @ (val_orig * (1.0 - b_mat[:, 6]))) / max(1.0 - p_eoy, 1e-12)
        return {
            "P(s1)": p_s1,
            "P(aug)": p_aug,
            "P(eoy)": p_eoy,
            "P(eoy|s1)": p_eoy_s1,
            "P(aug|!s1)": p_aug_nos1,
            "P(eoy|aug)": p_eoy_aug,
            "E[val|ipo]/1k": e_val_ipo / 1000.0,
            "E[val|!ipo]/1k": e_val_no / 1000.0,
        }

    def eval_exact_norm(th_n: np.ndarray):
        e = hp_n @ th_n
        e -= e.min()
        p = np.exp(-e)
        p /= p.sum()
        ent = -float(np.sum(p * np.log(np.maximum(p * n_grid, 1e-300))))
        m = p @ hp
        pv, dm = phi_vg(jnp.asarray(m, jnp.float32))
        dm = np.asarray(dm, dtype=np.float64)
        loss = float(pv) - ent
        # grad wrt th_n: Cov_p(hp_n, hp_n @ th_n - hp @ dm) = Cov_p(hp_n, hp_n @ (th_n - hp_sd * dm))
        v = th_n - hp_sd * dm
        ev = hp_n @ v
        ev_c = ev - float(p @ ev)
        # (p * ev_c) @ hp_n  (since ev_c is zero-mean under p)
        grad = (p * ev_c) @ hp_n
        return loss, grad

    res = minimize(
        eval_exact_norm,
        np.zeros(hp.shape[1], dtype=np.float64),
        jac=True, method="L-BFGS-B",
        options={"ftol": 1e-12, "gtol": 1e-7, "maxiter": 400},
    )
    th_star_u = res.x / hp_sd

    def eval_exact(th_u: np.ndarray):
        th_u = np.asarray(th_u, dtype=np.float64)
        e = hp @ th_u
        e -= e.min()
        p = np.exp(-e)
        p /= p.sum()
        ent = -float(np.sum(p * np.log(np.maximum(p * n_grid, 1e-300))))
        m = p @ hp
        pv, _ = phi_vg(jnp.asarray(m, jnp.float32))
        return float(pv) - ent, float(pv), _metrics_from_weights(p)

    loss_star, phi_star, exact_metrics = eval_exact(th_star_u)

    def sample_metrics(X: np.ndarray) -> dict[str, float]:
        s1 = X[:, 4] > 0.5
        aug = X[:, 5] > 0.5
        eoy = X[:, 6] > 0.5
        val = X[:, 8]
        return {
            "P(s1)": float(s1.mean()),
            "P(aug)": float(aug.mean()),
            "P(eoy)": float(eoy.mean()),
            "P(eoy|s1)": float(eoy[s1].mean()) if s1.any() else 0.0,
            "P(aug|!s1)": float(aug[~s1].mean()) if (~s1).any() else 0.0,
            "P(eoy|aug)": float(eoy[aug].mean()) if aug.any() else 0.0,
            "E[val|ipo]/1k": float(val[eoy].mean() / 1000.0) if eoy.any() else 0.0,
            "E[val|!ipo]/1k": float(val[~eoy].mean() / 1000.0) if (~eoy).any() else 0.0,
        }

    return {
        "key": "spacex_ipo",
        "title": "L1: SpaceX IPO Causal Pipeline (8b/1c, E=23, Exact Quad)",
        "V": V, "E": E, "bkw": {},
        "eval_exact": eval_exact,
        "loss_star": loss_star, "phi_star": phi_star,
        "exact_metrics": exact_metrics,
        "sample_metrics": sample_metrics,
        "steps": 400 if litmus else 800,
        "n_chains": 1024 if litmus else 4096,
        "lr": 0.05,
        "n_eval": 60_000 if litmus else 200_000,
    }


# ===========================================================================
# L2: Synthetic Single-Question Prediction Market (Known Generative World p*)
# ===========================================================================
def build_synth_market(world_seed: int = 0, litmus: bool = True):
    """Realistic 1.b mixed binary+continuous forecasting market from a known DAG p*.

    Variables (D=8: 4 binary, 4 continuous):
      Binaries:   supply_shock (rare ~10%), policy_pivot (~35%), catalyst (~45%), target
      Continuous: demand_idx [0,100], capacity_idx [0,100], gap [-80,80], price_move [-15,25]

    Estimates (~28): noisy v2-style bag (driver marginals, structural equation
    gap = demand - capacity, two-leg shock/pivot/catalyst conditionals, one-sided
    correlation bounds, rare tail ceilings, threshold linkage to target).
    Held-out (unquoted!): P(target), P(target | supply_shock & policy_pivot),
    P(price_move > 8 | supply_shock), and 80% interval calibration on price_move.
    """
    V = [
        _b("supply_shock"),
        _b("policy_pivot"),
        _b("catalyst"),
        _b("target"),
        _v("demand_idx", 0.0, 100.0),
        _v("capacity_idx", 0.0, 100.0),
        _v("gap", -80.0, 80.0),
        _v("price_move", -15.0, 25.0),
    ]

    # Sample 400k exact draws from true generative DAG p*
    rng = np.random.default_rng(1000 + world_seed)
    N = 400_000
    macro = rng.normal(0.0, 1.0, N)
    shock = (rng.uniform(size=N) < 0.10).astype(np.float64)
    p_piv = 1.0 / (1.0 + np.exp(-(-0.8 + 0.85 * macro + 1.4 * shock)))
    pivot = (rng.uniform(size=N) < p_piv).astype(np.float64)
    catalyst = (rng.uniform(size=N) < 0.45).astype(np.float64)

    demand = np.clip(50.0 + 10.0 * macro + 7.0 * pivot + 5.0 * catalyst + rng.normal(0.0, 5.0, N), 0.0, 100.0)
    capacity = np.clip(49.0 - 15.0 * shock + rng.normal(0.0, 5.0, N), 0.0, 100.0)
    gap = np.clip(demand - capacity + rng.normal(0.0, 2.0, N), -80.0, 80.0)
    price = np.clip(0.18 * gap + 4.5 * shock + 1.5 * catalyst + rng.normal(0.0, 2.2, N), -15.0, 25.0)
    p_tgt = 1.0 / (1.0 + np.exp(-1.6 * (price - 3.5)))
    target = (rng.uniform(size=N) < p_tgt).astype(np.float64)

    # Helpers to compute exact p* stats + realistic elicitation noise
    erng = np.random.default_rng(2000 + world_seed)

    def _noisy_p(p_true: float, logit_sd: float) -> float:
        p_c = float(np.clip(p_true, 1e-3, 1.0 - 1e-3))
        lo = np.log(p_c / (1.0 - p_c)) + erng.normal(0.0, 0.35 * logit_sd)
        return float(np.clip(1.0 / (1.0 + np.exp(-lo)), 0.01, 0.99))

    def _noisy_e(e_true: float, sd: float) -> float:
        return float(e_true + erng.normal(0.0, 0.35 * sd))

    sh_m, pi_m, ca_m = shock > 0.5, pivot > 0.5, catalyst > 0.5
    both_sp = sh_m & pi_m

    # True held-out quantities (NEVER directly elicited!)
    q10_true, q90_true = float(np.quantile(price, 0.10)), float(np.quantile(price, 0.90))
    true_heldout = {
        "P(target)": float(target.mean()),
        "P(tgt|sh&piv)": float(target[both_sp].mean()),
        "P(pm>8|sh)": float((price[sh_m] > 8.0).mean()),
        "E[pm]/20": float(price.mean() / 20.0),
        "Corr(dem,pm)": float(np.corrcoef(demand, price)[0, 1]),
        "q10_pm": q10_true,
        "q90_pm": q90_true,
    }

    # Build realistic v2-style estimate bag (note: P(target) is HELD OUT!)
    E = [
        # Driver marginals
        est(f"P(supply_shock = True) = {_noisy_p(shock.mean(), 0.4):.3f} ~ 0.4"),
        est(f"P(policy_pivot = True) = {_noisy_p(pivot.mean(), 0.4):.3f} ~ 0.4"),
        est(f"P(catalyst = True) = {_noisy_p(catalyst.mean(), 0.4):.3f} ~ 0.4"),
        est(f"E[demand_idx] = {_noisy_e(demand.mean(), 3.0):.1f} ~ 3.0"),
        est(f"E[capacity_idx] = {_noisy_e(capacity.mean(), 3.0):.1f} ~ 3.0"),
        # Structural equation
        EquationEstimate(id="eq_gap", lhs="gap", rhs="demand_idx - capacity_idx", noise_sd=2.0),
        # Threshold linkage between continuous outcome and binary target (one-sided, like DEXUSUK)
        est("P(target = True | price_move > 5.0) > 0.90 ~ 0.5"),
        est("P(target = True | price_move < 2.0) < 0.10 ~ 0.5"),
        # Two-leg case-coverage conditionals (shocks & drivers)
        est(f"P(target = True | supply_shock = True) = {_noisy_p(target[sh_m].mean(), 0.5):.3f} ~ 0.5"),
        est(f"P(target = True | supply_shock = False) = {_noisy_p(target[~sh_m].mean(), 0.4):.3f} ~ 0.4"),
        est(f"E[price_move | supply_shock = True] = {_noisy_e(price[sh_m].mean(), 1.5):.2f} ~ 1.5"),
        est(f"E[price_move | supply_shock = False] = {_noisy_e(price[~sh_m].mean(), 0.8):.2f} ~ 0.8"),
        est(f"E[capacity_idx | supply_shock = True] = {_noisy_e(capacity[sh_m].mean(), 2.5):.1f} ~ 2.5"),
        est(f"E[capacity_idx | supply_shock = False] = {_noisy_e(capacity[~sh_m].mean(), 2.0):.1f} ~ 2.0"),
        est(f"P(target = True | policy_pivot = True) = {_noisy_p(target[pi_m].mean(), 0.4):.3f} ~ 0.4"),
        est(f"P(target = True | policy_pivot = False) = {_noisy_p(target[~pi_m].mean(), 0.4):.3f} ~ 0.4"),
        est(f"E[demand_idx | policy_pivot = True] = {_noisy_e(demand[pi_m].mean(), 2.5):.1f} ~ 2.5"),
        est(f"E[demand_idx | policy_pivot = False] = {_noisy_e(demand[~pi_m].mean(), 2.5):.1f} ~ 2.5"),
        est(f"P(target = True | catalyst = True) = {_noisy_p(target[ca_m].mean(), 0.4):.3f} ~ 0.4"),
        est(f"P(target = True | catalyst = False) = {_noisy_p(target[~ca_m].mean(), 0.4):.3f} ~ 0.4"),
        est(f"E[price_move | catalyst = True] = {_noisy_e(price[ca_m].mean(), 1.0):.2f} ~ 1.0"),
        est(f"E[price_move | catalyst = False] = {_noisy_e(price[~ca_m].mean(), 1.0):.2f} ~ 1.0"),
        # Driver-driver overlap + Tier 1 one-sided correlations & tails
        est(f"P(policy_pivot = True | supply_shock = True) = {_noisy_p(pivot[sh_m].mean(), 0.5):.3f} ~ 0.5"),
        est("Corr(gap, price_move) > 0.60 ~ 0.25"),
        est("Corr(demand_idx, price_move) > 0.40 ~ 0.25"),
        est("Corr(capacity_idx, price_move) < -0.25 ~ 0.25"),
        est(f"P(price_move > 10.0) < {min(0.95, float((price > 10.0).mean()) + 0.03):.3f} ~ 0.6"),
        est(f"P(price_move < -5.0) < {min(0.95, float((price < -5.0).mean()) + 0.03):.3f} ~ 0.6"),
    ]

    def sample_metrics(X: np.ndarray) -> dict[str, float]:
        sh = X[:, 0] > 0.5
        pi = X[:, 1] > 0.5
        tg = X[:, 3] > 0.5
        dem = X[:, 4]
        pm = X[:, 7]
        bsp = sh & pi
        # True p* samples covered by fitted 80% interval on price_move
        fq10, fq90 = float(np.quantile(pm, 0.10)), float(np.quantile(pm, 0.90))
        cov80 = float(((price >= fq10) & (price <= fq90)).mean())
        return {
            "P(target)": float(tg.mean()),
            "P(tgt|sh&piv)": float(tg[bsp].mean()) if bsp.any() else 0.0,
            "P(pm>8|sh)": float((pm[sh] > 8.0).mean()) if sh.any() else 0.0,
            "E[pm]/20": float(pm.mean() / 20.0),
            "Corr(dem,pm)": float(np.corrcoef(dem, pm)[0, 1]),
            "cov80_pm": cov80,
        }

    return {
        "key": f"synth_market" if world_seed == 0 else f"synth_market_w{world_seed}",
        "title": f"L2: Synthetic Causal Prediction Market (4b/4c, E={len(E)}, w={world_seed})",
        "V": V, "E": E, "bkw": {},
        "eval_exact": None,
        "true_heldout": true_heldout,
        "sample_metrics": sample_metrics,
        "steps": 400 if litmus else 800,
        "n_chains": 1024 if litmus else 4096,
        "lr": 0.05,
        "n_eval": 60_000 if litmus else 200_000,
    }


# ===========================================================================
# L3: Real v2 Metaculus Elicitations (from metaculus/caches/v2/llm_cache_v2.json)
# ===========================================================================
def build_v2_problem(cache_key: str, short_name: str, litmus: bool = True):
    with open(V2_CACHE) as f:
        cache = json.load(f)
    entry = cache[cache_key]
    V = []
    for d in entry["variables"]:
        d = dict(d)
        cls = _VAR_CLASSES[d.pop("__class__")]
        V.append(cls.model_validate(d))
    E = [_EST_ADAPTER.validate_python(d) for d in entry["estimates"]]
    tgt_idx = next(i for i, v in enumerate(V) if v.name == "target")

    def sample_metrics(X: np.ndarray) -> dict[str, float]:
        return {"P(target)": float((X[:, tgt_idx] > 0.5).mean())}

    return {
        "key": short_name,
        "title": f"L3: Real v2 Forecast {short_name} (D={len(V)}, E={len(E)})",
        "V": V, "E": E, "bkw": {},
        "eval_exact": None,
        "sample_metrics": sample_metrics,
        "steps": 400 if litmus else 800,
        "n_chains": 1024 if litmus else 4096,
        "lr": 0.05,
        "n_eval": 40_000 if litmus else 120_000,
    }


# ===========================================================================
# L4c: Prerequisite Rare-Corner Guard (m=4 prerequisites, exact 2^5 enum)
# ===========================================================================
def build_prereq_m4(litmus: bool = True):
    """e with 4 prerequisites a0..a3: P(a_i)=0.7, P(e | not a_i) < 0.01.
    Exact maxent answer has P(e | all a_i) ~ 0.50 (exact via 2^5 enumeration).
    """
    m_pre = 4
    V = [_b(f"a{i}") for i in range(m_pre)] + [_b("e")]
    E = [est(f"P(a{i} = True) = 0.7 ~ 0.4") for i in range(m_pre)]
    E += [est(f"P(e = True | a{i} = False) < 0.01 ~ 0.3") for i in range(m_pre)]

    b_ref, terms_ref, _ = compile_estimates(V, E, st_indicators=True)
    tn_ref = rescale_terms(terms_ref, np.zeros(m_pre + 1, np.float32), np.ones(m_pre + 1, np.float32))
    H_ref, Phi_ref = stack_terms(tn_ref)

    n_states = 1 << (m_pre + 1)
    bits = np.array([[(idx >> k) & 1 for k in range(m_pre + 1)] for idx in range(n_states)], dtype=np.float32)
    pts = np.where(bits > 0.5, 0.75, 0.25)
    hp = np.asarray(H_ref(jnp.asarray(pts, jnp.float32)), dtype=np.float64)
    phi_vg = jax.jit(jax.value_and_grad(lambda mm: Phi_ref(mm, 1_000_000)))
    all_pre = np.all(bits[:, :m_pre] > 0.5, axis=1).astype(np.float64)
    e_bit = (bits[:, m_pre] > 0.5).astype(np.float64)

    def _metrics(p: np.ndarray):
        pc = float(p @ all_pre)
        p_e_c = float(p @ (e_bit * all_pre)) / max(pc, 1e-12)
        p_e_notc = float(p @ (e_bit * (1.0 - all_pre))) / max(1.0 - pc, 1e-12)
        p_a = float(np.mean([p @ bits[:, i] for i in range(m_pre)]))
        return {"P(e|C)": p_e_c, "P(C)": pc, "P(e|!C)": p_e_notc, "mean_P(a)": p_a}

    def eval_opt(th_u: np.ndarray):
        e = hp @ th_u
        e -= e.min()
        p = np.exp(-e)
        p /= p.sum()
        ent = -float(np.sum(p * np.log(np.maximum(p * n_states, 1e-300))))
        m = p @ hp
        pv, dm = phi_vg(jnp.asarray(m, jnp.float32))
        dm = np.asarray(dm, dtype=np.float64)
        ev = hp @ (th_u - dm)
        grad = (p * (ev - float(p @ ev))) @ hp
        return float(pv) - ent, grad

    res = minimize(eval_opt, np.zeros(hp.shape[1]), jac=True, method="BFGS", options={"gtol": 1e-8})

    def eval_exact(th_u: np.ndarray):
        th_u = np.asarray(th_u, dtype=np.float64)
        e = hp @ th_u
        e -= e.min()
        p = np.exp(-e)
        p /= p.sum()
        ent = -float(np.sum(p * np.log(np.maximum(p * n_states, 1e-300))))
        m = p @ hp
        pv, _ = phi_vg(jnp.asarray(m, jnp.float32))
        return float(pv) - ent, float(pv), _metrics(p)

    loss_star, phi_star, exact_metrics = eval_exact(res.x)

    def sample_metrics(X: np.ndarray) -> dict[str, float]:
        a = X[:, :m_pre] > 0.5
        e_arr = X[:, m_pre] > 0.5
        c_mask = np.all(a, axis=1)
        return {
            "P(e|C)": float(e_arr[c_mask].mean()) if c_mask.any() else 0.0,
            "P(C)": float(c_mask.mean()),
            "P(e|!C)": float(e_arr[~c_mask].mean()) if (~c_mask).any() else 0.0,
            "mean_P(a)": float(a.mean()),
        }

    return {
        "key": "prereq_m4",
        "title": "L4c: Prerequisite Rare-Corner (m=4, 5b, Exact 2^5 Enum)",
        "V": V, "E": E, "bkw": {},
        "eval_exact": eval_exact,
        "loss_star": loss_star, "phi_star": phi_star,
        "exact_metrics": exact_metrics,
        "sample_metrics": sample_metrics,
        "steps": 400 if litmus else 800,
        "n_chains": 2048 if litmus else 4096,
        "lr": 0.05,
        "n_eval": 60_000 if litmus else 200_000,
    }


def _adapt_ablation_prob(prob: dict, litmus: bool):
    """Wrap build_p1 / build_p4_asymmetric to match the suite evaluator signature."""
    orig_eval = prob["eval_exact"]
    if orig_eval is not None:
        def wrapped_eval(th_u):
            loss, _, pv, metrics = orig_eval(th_u)
            return loss, pv, metrics
        prob["eval_exact"] = wrapped_eval
    if litmus:
        prob["steps"] = 400
        prob["n_chains"] = 2048
        prob["n_eval"] = 60_000
    return prob


# ===========================================================================
# Runner
# ===========================================================================
def eval_problem(prob: dict, fit_fn: Callable = fit_terms, seed: int = 0,
                 fit_kwargs: Optional[dict] = None) -> dict:
    kw = dict(fit_kwargs or {})
    t0 = time.time()
    _, info = fit_fn(
        prob["V"], prob["E"],
        steps=prob["steps"],
        n_chains=prob["n_chains"],
        lr=prob["lr"],
        seed=seed,
        **prob["bkw"],
        **kw,
    )
    fit_sec = time.time() - t0
    X, samp = measure_sampling_and_autocorr(info, n_total=prob["n_eval"], seed=seed + 101)
    sm = prob["sample_metrics"](X)

    # Constraint report on X directly (zero extra sampling!)
    from calibrated_response.maxent_sampler.distribution_builder import evaluate_report_rows
    rep = evaluate_report_rows(info["builder"]._report_rows, X)
    rel_errs = [abs(r["error_rel"]) for r in rep]
    rep_med = float(np.median(rel_errs)) if rel_errs else 0.0
    rep_p90 = float(np.quantile(rel_errs, 0.90)) if rel_errs else 0.0
    rep_max = float(np.max(rel_errs)) if rel_errs else 0.0
    cond_neffs = [r["n_eff"] for r in info.get("conditional_n_eff", [])]
    min_neff = float(min(cond_neffs)) if cond_neffs else float("nan")

    row = {
        "key": prob["key"],
        "seed": seed,
        "n_vars": len(prob["V"]),
        "n_est": len(prob["E"]),
        "n_params": info["n_params"],
        "fit_sec": fit_sec,
        "sample_sec": samp["sample_sec"],
        "ac1_max": samp["max_lag1_ac"],
        "ess_per_sec": samp["min_ess_per_sec"],
        "rep_med_rel": rep_med,
        "rep_p90_rel": rep_p90,
        "rep_max_rel": rep_max,
        "min_cond_neff": min_neff,
        "final_ss": info["history"]["step_size"][-1],
        "final_acc": info["history"]["accept_rate"][-1],
        "sample_metrics": sm,
    }

    if prob.get("eval_exact") is not None:
        l_fin, _, m_th = prob["eval_exact"](info["theta_unscaled"])
        ex = prob["exact_metrics"]
        row["tot_err"] = max(abs(sm[m] - ex[m]) for m in ex)
        row["opt_err"] = max(abs(m_th[m] - ex[m]) for m in ex)
        row["samp_err"] = max(abs(sm[m] - m_th[m]) for m in ex)
        row["loss_gap"] = max(l_fin - prob["loss_star"], 1e-12)
        row["exact_metrics"] = ex
        row["exact_at_theta"] = m_th
    elif prob.get("true_heldout") is not None:
        th = prob["true_heldout"]
        row["heldout_tgt_err"] = abs(sm["P(target)"] - th["P(target)"])
        row["heldout_max_err"] = max(
            abs(sm[k] - th[k]) for k in ("P(target)", "P(tgt|sh&piv)", "P(pm>8|sh)", "E[pm]/20", "Corr(dem,pm)")
        )
        row["cov80_pm"] = sm["cov80_pm"]
    elif prob["key"] == "p5":
        row["tot_err"] = max(sm["Marg MAE(100)"], sm["Cond MAE(100)"])
        row["marg_mae"] = sm["Marg MAE(100)"]
        row["cond_mae"] = sm["Cond MAE(100)"]

    return row


def get_suite(mode: str, only: Optional[list[str]] = None) -> list[tuple[dict, list[int]]]:
    litmus = (mode == "litmus")
    if litmus:
        items = [
            (build_spacex_ipo(litmus=True), [0]),
            (build_synth_market(world_seed=0, litmus=True), [0]),
            (build_v2_problem("DEXUSUK@2026-06-21", "v2_dexusuk", litmus=True), [0]),
            (_adapt_ablation_prob(build_p1(tight=True), litmus=True), [0]),
            (_adapt_ablation_prob(build_p4_asymmetric(), litmus=True), [0]),
            (build_prereq_m4(litmus=True), [0]),
        ]
    else:
        items = [
            (build_spacex_ipo(litmus=False), [0, 1, 2]),
            (build_synth_market(world_seed=0, litmus=False), [0, 1]),
            (build_synth_market(world_seed=1, litmus=False), [0]),
            (build_v2_problem("DEXUSUK@2026-06-21", "v2_dexusuk", litmus=False), [0]),
            (build_v2_problem("IIgUPUpq6E@2026-04-12", "v2_bin7", litmus=False), [0]),
            (build_v2_problem("GASREGW@2026-02-01", "v2_gasregw", litmus=False), [0]),
            (build_v2_problem("40864@2026-03-01", "v2_40864", litmus=False), [0]),
            (_adapt_ablation_prob(build_p1(tight=True), litmus=False), [0]),
            (_adapt_ablation_prob(build_p4_asymmetric(), litmus=False), [0]),
            (build_prereq_m4(litmus=False), [0]),
            (build_p5_ring_100(), [0]),
        ]
    if only:
        only_set = set(only)
        items = [(p, seeds) for p, seeds in items if p["key"] in only_set]
    return items


def print_table(rows: list[dict], label: str):
    print("\n" + "=" * 116)
    print(f"EBM FORECAST SUITE — {label}")
    print("=" * 116)
    hdr = (
        f"{'Problem':<16} | {'D/K':>7} | {'Fit':>5} | {'PrimaryErr':>18} | "
        f"{'Opt/Smp':>15} | {'RepMed/P90':>11} | {'AC1':>5} | {'ESS/s':>7} | {'ss':>6}"
    )
    print(hdr)
    print("-" * 116)
    for r in rows:
        dk = f"{r['n_vars']}/{r['n_params']}"
        if "opt_err" in r:
            perr = f"tot={r['tot_err']:.4f}"
            os_s = f"{r['opt_err']:.4f}/{r['samp_err']:.4f}"
        elif "heldout_tgt_err" in r:
            perr = f"tgt={r['heldout_tgt_err']:.4f} mx={r['heldout_max_err']:.3f}"
            os_s = f"cov80={r['cov80_pm']:.3f}"
        elif "marg_mae" in r:
            perr = f"M={r['marg_mae']:.4f} C={r['cond_mae']:.4f}"
            os_s = "100-ring"
        else:
            perr = f"P(t)={r['sample_metrics']['P(target)']:.3f}"
            os_s = f"neff={r['min_cond_neff']:.0f}" if np.isfinite(r["min_cond_neff"]) else "—"
        rep_s = f"{r['rep_med_rel']:.3f}/{r['rep_p90_rel']:.3f}"
        print(
            f"{r['key']:<16} | {dk:>7} | {r['fit_sec']:4.1f}s | {perr:>18} | "
            f"{os_s:>15} | {rep_s:>11} | {r['ac1_max']:5.3f} | {r['ess_per_sec']:7.0f} | {r['final_ss']:6.4f}"
        )
    print("=" * 116)
    print(f"Total fit+sample wall time: {sum(r['fit_sec'] + r['sample_sec'] for r in rows):.1f}s")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["litmus", "validate"], default="litmus")
    ap.add_argument("--only", nargs="*", default=None)
    ap.add_argument("--tag", default="baseline")
    ap.add_argument("--sampler", choices=["mixed", "hmc"], default="mixed")
    args = ap.parse_args()

    fit_kw = {"sampler": args.sampler}

    t_all = time.time()
    suite = get_suite(args.mode, args.only)
    rows = []
    for prob, seeds in suite:
        for s in seeds:
            r = eval_problem(prob, seed=s, fit_kwargs=fit_kw)
            rows.append(r)

    print_table(rows, f"{args.tag} ({args.mode}, sampler={args.sampler})")
    print(f"End-to-end wall time (incl. exact ref build): {time.time() - t_all:.1f}s")

    out_path = OUT_DIR / f"{args.tag}_{args.mode}.json"
    with open(out_path, "w") as f:
        json.dump(rows, f, indent=2)
    print(f"Saved results -> {out_path}")


if __name__ == "__main__":
    main()
