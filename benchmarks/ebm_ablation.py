"""Consolidated benchmark gate for maxent_smm (`term_solver.fit_terms`).

Evaluates any solver configuration across 5 problems covering both 2-3D toys
and 100-variable scaling, each pinned against exact ground truth (< 1e-6) and
decomposing total error into optimizer error vs. sampler error:

  P1a — 3-Var Mixed Toy (Soft):  P(a>0.5)=0.8, Corr(a,b)=0.6, E[c]=0.3
  P1b — 3-Var Mixed Toy (Tight): Same with tight sd (target 0.800, 0.600, 0.300)
  P2  — Rare-Slice Conjunction:  P(x>0.5 | rain & hol) = 0.9  (exact 8-octant)
  P4  — Asymmetric Bimodal:      b=a+N(0,0.08), P(mid)=0.02, P(a>0.5)=0.8
  P5  — 100-Variable Ring:       P(Xi>0.5)=0.5, P(Xi>0.5 | X_{i+1}>0.5)<0.3
                                 (exact 2x2 transfer matrix ground truth)

Run:
    uv run python benchmarks/ebm_ablation.py
    uv run python benchmarks/ebm_ablation.py --only p1a p4 p5

Outputs written to benchmarks/results/ebm_baseline/:
  - summary.json
  - baseline_summary.png
  - problem_<key>.png
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import minimize

from calibrated_response.maxent_smm.term_gradient import stack_terms
from calibrated_response.maxent_smm.term_solver import (
    compile_estimates, fit_terms, rescale_terms,
)
from calibrated_response.models.natural_response import parse_natural_syntax as P_dsl
from calibrated_response.models.query import (
    ConditionalProbabilityEstimate, CorrelationEstimate, EqualityProposition,
    EquationEstimate, ExpectationEstimate, InequalityProposition,
    ProbabilityEstimate,
)
from calibrated_response.models.variable import BinaryVariable, ContinuousVariable

OUT_DIR = Path(__file__).resolve().parent / "results" / "ebm_baseline"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def _v(name: str) -> ContinuousVariable:
    return ContinuousVariable(
        name=name, description=name, lower_bound=0.0, upper_bound=1.0, unit="u"
    )


def _b(name: str) -> BinaryVariable:
    return BinaryVariable(name=name, description=name)


# ===========================================================================
# 1. Benchmark Problems with Exact Ground Truth
# ===========================================================================
def build_p1(tight: bool = False):
    """3-var toy: P(a>0.5)=0.8, Corr(a,b)=0.6, E[c]=0.3 (factorized exact quad)."""
    V = [_v("a"), _v("b"), _v("c")]
    E = [
        ProbabilityEstimate(
            id="p_a", probability=0.8,
            proposition=InequalityProposition(
                variable="a", variable_type="continuous",
                threshold=0.5, is_lower_bound=True,
            ),
        ),
        CorrelationEstimate(id="r_ab", variable_a="a", variable_b="b", correlation=0.6),
        ExpectationEstimate(id="e_c", variable="c", expected_value=0.3),
    ]
    bkw = (
        dict(prob_logit_sd=0.01, corr_sd=0.005, value_penalty="square", value_rel_sd=0.005)
        if tight else {}
    )
    _, terms, _ = compile_estimates(V, E, st_indicators=True, **bkw)
    tn = rescale_terms(terms, np.zeros(3, np.float32), np.ones(3, np.float32))
    H, Phi = stack_terms(tn)

    M_ab, M_c = 160, 4000
    g_ab = (np.arange(M_ab) + 0.5) / M_ab
    ga, gb = np.meshgrid(g_ab, g_ab, indexing="ij")
    pts_ab = np.stack([ga.ravel(), gb.ravel(), np.full(M_ab * M_ab, 0.5)], axis=1)
    g_c = (np.arange(M_c) + 0.5) / M_c
    pts_c = np.stack([np.full(M_c, 0.5), np.full(M_c, 0.5), g_c], axis=1)

    hab = np.asarray(H(jnp.asarray(pts_ab, jnp.float32)), dtype=np.float64)
    hc = np.asarray(H(jnp.asarray(pts_c, jnp.float32)), dtype=np.float64)
    k_ab = 6
    phi_vg = jax.jit(jax.value_and_grad(lambda m: Phi(m, 1_000_000)))

    def eval_exact(th_u: np.ndarray):
        th_u = np.asarray(th_u, dtype=np.float64)
        eab = hab[:, :k_ab] @ th_u[:k_ab]
        eab -= eab.min()
        pab = np.exp(-eab)
        pab /= pab.sum()
        ent_ab = -float(np.sum(pab * np.log(np.maximum(pab * (M_ab * M_ab), 1e-300))))

        ec = hc[:, k_ab:] @ th_u[k_ab:]
        ec -= ec.min()
        pc = np.exp(-ec)
        pc /= pc.sum()
        ent_c = -float(np.sum(pc * np.log(np.maximum(pc * M_c, 1e-300))))

        m = np.concatenate([pab @ hab[:, :k_ab], pc @ hc[:, k_ab:]])
        pv, dm = phi_vg(jnp.asarray(m, jnp.float32))
        dm = np.asarray(dm, dtype=np.float64)
        loss = float(pv) - (ent_ab + ent_c)

        hab_c = hab[:, :k_ab] - m[:k_ab]
        hc_c = hc[:, k_ab:] - m[k_ab:]
        grad = np.concatenate([
            (pab * (hab_c @ (th_u[:k_ab] - dm[:k_ab]))) @ hab_c,
            (pc * (hc_c @ (th_u[k_ab:] - dm[k_ab:]))) @ hc_c,
        ])
        pa = float(m[0])
        ma, mb = float(m[1]), float(m[2])
        va = max(float(m[4]) - ma * ma, 1e-30)
        vb = max(float(m[5]) - mb * mb, 1e-30)
        corr_ab = (float(m[3]) - ma * mb) / np.sqrt(va * vb)
        mc = float(pc @ g_c)
        vc = float(pc @ ((g_c - mc) ** 2))
        metrics = {
            "P(a>0.5)": pa,
            "Corr(a,b)": float(corr_ab),
            "E[c]": mc,
            "Var[c]": vc,
            "Corr(a,c)": 0.0,
        }
        return loss, grad, float(pv), metrics

    res = minimize(
        lambda x: eval_exact(x)[:2],
        np.zeros(hab.shape[1], dtype=np.float64),
        jac=True, method="BFGS", options={"gtol": 1e-8, "maxiter": 200},
    )
    th_star = res.x
    loss_star, _, phi_star, exact_metrics = eval_exact(th_star)

    def sample_metrics(X: np.ndarray) -> dict[str, float]:
        return {
            "P(a>0.5)": float((X[:, 0] > 0.5).mean()),
            "Corr(a,b)": float(np.corrcoef(X[:, 0], X[:, 1])[0, 1]),
            "E[c]": float(X[:, 2].mean()),
            "Var[c]": float(X[:, 2].var()),
            "Corr(a,c)": float(np.corrcoef(X[:, 0], X[:, 2])[0, 1]),
        }

    return {
        "key": "p1b" if tight else "p1a",
        "title": f"P1{'b (Tight)' if tight else 'a (Soft)'}: 3-Var Mixed Toy",
        "V": V, "E": E, "bkw": bkw,
        "th_star": th_star, "loss_star": loss_star, "phi_star": phi_star,
        "exact_metrics": exact_metrics, "eval_exact": eval_exact,
        "sample_metrics": sample_metrics,
        "steps": 800, "n_chains": 4096, "lr": 0.05, "n_eval": 409_600,
    }


def build_p2():
    """Rare-slice conjunction: P(x>0.5 | rain AND hol) = 0.9 (exact 8-octant)."""
    V = [_v("x"), _b("rain"), _b("hol")]
    E = [
        ConditionalProbabilityEstimate(
            id="cp",
            proposition=InequalityProposition(
                variable="x", variable_type="continuous",
                threshold=0.5, is_lower_bound=True,
            ),
            conditions=[
                EqualityProposition(variable="rain", variable_type="binary", value=True),
                EqualityProposition(variable="hol", variable_type="binary", value=True),
            ],
            probability=0.9,
        )
    ]
    _, terms, _ = compile_estimates(V, E, st_indicators=True)
    tn = rescale_terms(terms, np.zeros(3, np.float32), np.ones(3, np.float32))
    _, Phi = stack_terms(tn)
    phi_vg = jax.jit(jax.value_and_grad(lambda m: Phi(m, 1_000_000)))

    h_oct = np.array([[1.0, 1.0], [0.0, 1.0], [0.0, 0.0]], dtype=np.float64)
    vol_oct = np.array([1.0 / 8.0, 1.0 / 8.0, 6.0 / 8.0], dtype=np.float64)

    def eval_exact(th_u: np.ndarray):
        th_u = np.asarray(th_u, dtype=np.float64)
        e = h_oct @ th_u
        e -= e.min()
        u = np.exp(-e) * vol_oct
        p = u / u.sum()
        ent = -float(np.sum(p * np.log(np.maximum(p / vol_oct, 1e-300))))
        m = p @ h_oct
        pv, dm = phi_vg(jnp.asarray(m, jnp.float32))
        dm = np.asarray(dm, dtype=np.float64)
        loss = float(pv) - ent
        h_c = h_oct - m
        grad = (p * (h_c @ (th_u - dm))) @ h_c
        metrics = {
            "P(both)": float(m[1]),
            "P(x>.5|both)": float(m[0] / max(m[1], 1e-12)),
            "P(x>.5|only_rain)": 0.5,
            "P(x>.5|only_hol)": 0.5,
        }
        return loss, grad, float(pv), metrics

    res = minimize(
        lambda x: eval_exact(x)[:2],
        np.array([-2.0, 1.8], dtype=np.float64),
        jac=True, method="BFGS", options={"gtol": 1e-9},
    )
    th_star = res.x
    loss_star, _, phi_star, exact_metrics = eval_exact(th_star)

    def sample_metrics(X: np.ndarray) -> dict[str, float]:
        rain, hol = X[:, 1] > 0.5, X[:, 2] > 0.5
        both = rain & hol
        return {
            "P(both)": float(both.mean()),
            "P(x>.5|both)": float((X[both, 0] > 0.5).mean()) if both.any() else 0.0,
            "P(x>.5|only_rain)": float((X[rain & ~hol, 0] > 0.5).mean()) if (rain & ~hol).any() else 0.0,
            "P(x>.5|only_hol)": float((X[hol & ~rain, 0] > 0.5).mean()) if (hol & ~rain).any() else 0.0,
        }

    return {
        "key": "p2",
        "title": "P2: Rare-Slice Conjunction P(x>.5 | rain & hol) = 0.9",
        "V": V, "E": E, "bkw": {},
        "th_star": th_star, "loss_star": loss_star, "phi_star": phi_star,
        "exact_metrics": exact_metrics, "eval_exact": eval_exact,
        "sample_metrics": sample_metrics,
        "steps": 800, "n_chains": 4096, "lr": 0.05, "n_eval": 409_600,
    }


def build_p4_asymmetric():
    """Asymmetric bimodal diagonal islands:
      b = a + N(0, 0.08), P((a-0.5)^2 < 0.0225) = 0.02, AND P(a > 0.5) = 0.8.

    Chains start 50/50 uniform, so the sampler must genuinely transfer 30% of
    mass across the exp(-3.1) moat rather than passing by symmetry.
    """
    V = [_v("a"), _v("b")]
    E = [
        EquationEstimate(id="eq_ab", lhs="b", rhs="a", noise_sd=0.08),
        ProbabilityEstimate(
            id="p_mid", probability=0.02,
            proposition=InequalityProposition(
                variable="(a - 0.5) ** 2", variable_type="continuous",
                threshold=0.0225, is_lower_bound=False,
            ),
        ),
        ProbabilityEstimate(
            id="p_right", probability=0.8,
            proposition=InequalityProposition(
                variable="a", variable_type="continuous",
                threshold=0.5, is_lower_bound=True,
            ),
        ),
    ]
    bkw = dict(eqn_penalty="dist", eqn_conf=10.0)
    _, terms, _ = compile_estimates(V, E, st_indicators=True, **bkw)
    tn = rescale_terms(terms, np.zeros(2, np.float32), np.ones(2, np.float32))
    H, Phi = stack_terms(tn)

    M = 200
    g1 = (np.arange(M) + 0.5) / M
    ga, gb = np.meshgrid(g1, g1, indexing="ij")
    pts = np.stack([ga.ravel(), gb.ravel()], axis=1)
    w2 = np.full(M * M, 1.0 / (M * M))
    hp = np.asarray(H(jnp.asarray(pts, jnp.float32)), dtype=np.float64)
    phi_vg = jax.jit(jax.value_and_grad(lambda m: Phi(m, 1_000_000)))

    def eval_exact(th_u: np.ndarray):
        th_u = np.asarray(th_u, dtype=np.float64)
        e = hp @ th_u
        e -= e.min()
        u = np.exp(-e) * w2
        p = u / u.sum()
        ent = -float(np.sum(p * np.log(np.maximum(p / w2, 1e-300))))
        m = p @ hp
        pv, dm = phi_vg(jnp.asarray(m, jnp.float32))
        dm = np.asarray(dm, dtype=np.float64)
        loss = float(pv) - ent
        h_c = hp - m
        grad = (p * (h_c @ (th_u - dm))) @ h_c
        ma = float(p @ pts[:, 0])
        mb = float(p @ pts[:, 1])
        va = float(p @ ((pts[:, 0] - ma) ** 2))
        vb = float(p @ ((pts[:, 1] - mb) ** 2))
        sd_diff = float(np.sqrt(p @ ((pts[:, 1] - pts[:, 0]) ** 2)))
        p_mid = float(p @ ((np.abs(pts[:, 0] - 0.5) < 0.15).astype(float)))
        p_gt = float(p @ ((pts[:, 0] > 0.5).astype(float)))
        corr_ab = float((p @ ((pts[:, 0] - ma) * (pts[:, 1] - mb))) / np.sqrt(va * vb))
        metrics = {
            "P(a>0.5)": p_gt,
            "E[a]": ma,
            "P(mid)": p_mid,
            "sd(b-a)": sd_diff,
            "Corr(a,b)": corr_ab,
        }
        return loss, grad, float(pv), metrics

    res = minimize(
        lambda x: eval_exact(x)[:2],
        np.array([0.0, 60.0, 3.0, -1.4], dtype=np.float64),
        jac=True, method="L-BFGS-B",
        bounds=[(-50, 50), (-10, 200), (-20, 20), (-20, 20)],
        options={"ftol": 1e-12, "gtol": 1e-8},
    )
    th_star = res.x
    loss_star, _, phi_star, exact_metrics = eval_exact(th_star)

    def sample_metrics(X: np.ndarray) -> dict[str, float]:
        return {
            "P(a>0.5)": float((X[:, 0] > 0.5).mean()),
            "E[a]": float(X[:, 0].mean()),
            "P(mid)": float((np.abs(X[:, 0] - 0.5) < 0.15).mean()),
            "sd(b-a)": float((X[:, 1] - X[:, 0]).std()),
            "Corr(a,b)": float(np.corrcoef(X[:, 0], X[:, 1])[0, 1]),
        }

    return {
        "key": "p4",
        "title": "P4: Asymmetric Bimodal Islands (P(mid)=0.02, P(a>.5)=0.8)",
        "V": V, "E": E, "bkw": bkw,
        "th_star": th_star, "loss_star": loss_star, "phi_star": phi_star,
        "exact_metrics": exact_metrics, "eval_exact": eval_exact,
        "sample_metrics": sample_metrics,
        "steps": 800, "n_chains": 4096, "lr": 0.08, "n_eval": 409_600,
    }


def build_p5_ring_100(D: int = 100):
    """100-variable ring from ebm_scaled.ipynb with exact 2x2 transfer-matrix truth.

    P(X_i > 0.5) = 0.5  and  P(X_i > 0.5 | X_{(i+1)%D} > 0.5) < 0.3  for i=0..D-1.
    """
    V = [_v(f"X{i}") for i in range(D)]
    nl = [f"P(X{i} > 0.5) = 0.5" for i in range(D)]
    nl += [f"P(X{i} > 0.5 | X{(i + 1) % D} > 0.5) < 0.3" for i in range(D)]
    E = [P_dsl(s) for s in nl]

    # Exact 2x2 transfer matrix for translation-invariant E(s) = sum_i (h*s_i + J*s_i*s_{i+1})
    # Continuous base measure on [0,1]^D gives volume 2^{-D} per orthant:
    #   Z_cont(h, J) = 2^{-D} * Tr(T(h, J)^D)
    # Penalties match default prob_logit_sd = 0.3:
    #   prob_nll(t=0.5): k = 1 / (0.3^2 * 0.25) = 44.444444
    #   logit_cond_expect_ineq(t=0.3, le): w = 1 / (2 * 0.3^2) = 5.555556
    k_marg = 1.0 / (0.3 ** 2 * 0.25)
    w_cond = 1.0 / (2.0 * 0.3 ** 2)
    lt_03 = float(np.log(0.3 / 0.7))

    def transfer_moments(h: float, J: float):
        a = 1.0
        b = np.exp(-0.5 * h)
        c = np.exp(-h - J)
        tr = a + c
        disc = np.sqrt((a - c) ** 2 + 4.0 * b * b)
        lam_p = 0.5 * (tr + disc)
        lam_m = 0.5 * (tr - disc)
        # Shift by lam_p for numerical stability at D=100
        ratio_D = (lam_m / lam_p) ** D
        log_Z_disc = D * np.log(lam_p) + np.log1p(ratio_D)
        log_Z_cont = log_Z_disc - D * np.log(2.0)

        # Derivatives via exact eigenvectors of symmetric 2x2 matrix T
        evals, evecs = np.linalg.eigh(np.array([[a, b], [b, c]], dtype=np.float64))
        # evecs[:, k] corresponds to evals[k]; normalize powers by lam_p = evals[1]
        w_eig = (evals / evals[1]) ** D
        w_eig /= w_eig.sum()
        # dT/dh = [[0, -0.5*b], [-0.5*b, -c]], dT/dJ = [[0, 0], [0, -c]]
        dT_dh = np.array([[0.0, -0.5 * b], [-0.5 * b, -c]], dtype=np.float64)
        dT_dJ = np.array([[0.0, 0.0], [0.0, -c]], dtype=np.float64)
        # E[s_i] = -(1/D) d log Z / dh = - sum_k w_k * (v_k^T dT_dh v_k) / evals[k]
        m1 = float(-sum(w_eig[k] * (evecs[:, k] @ dT_dh @ evecs[:, k]) / evals[k] for k in (0, 1)))
        m11 = float(-sum(w_eig[k] * (evecs[:, k] @ dT_dJ @ evecs[:, k]) / evals[k] for k in (0, 1)))

        # Exact 2-step joint P(s_i=1, s_{i+2}=1) = Tr(P1 T^2 P1 T^{D-2}) / Tr(T^D)
        P1 = np.array([[0.0, 0.0], [0.0, 1.0]], dtype=np.float64)
        # In eigenbasis: M = V^T P1 V
        M_p1 = evecs.T @ P1 @ evecs
        lam_ratio = evals / evals[1]
        # sum_{j,k} M_{jk}^2 * lam_j^2 * lam_k^{D-2} / sum_j lam_j^D
        num2 = 0.0
        for j in (0, 1):
            for k in (0, 1):
                num2 += (M_p1[j, k] ** 2) * (lam_ratio[j] ** 2) * (lam_ratio[k] ** (D - 2))
        m101 = float(num2 / np.sum(lam_ratio ** D))
        corr2 = (m101 - m1 * m1) / max(m1 * (1.0 - m1), 1e-12)
        ent = D * (h * m1 + J * m11) + log_Z_cont
        return m1, m11, m11 / max(m1, 1e-12), corr2, ent

    def ring_obj(params):
        h, J = float(params[0]), float(params[1])
        m1, m11, pc, _, ent = transfer_moments(h, J)
        p_c = np.clip(m1, 1e-4, 1.0 - 1e-4)
        phi_m = k_marg * (0.5 * np.log(0.5 / p_c) + 0.5 * np.log(0.5 / (1.0 - p_c)))
        pc_c = np.clip(pc, 1e-4, 1.0 - 1e-4)
        lpc = np.log(pc_c / (1.0 - pc_c))
        phi_c = w_cond * max(0.0, lpc - lt_03) ** 2
        return D * (phi_m + phi_c) - ent

    res = minimize(ring_obj, np.array([-0.5, 1.0]), method="Nelder-Mead",
                   options={"xatol": 1e-10, "fatol": 1e-10, "maxiter": 5000})
    h_star, J_star = float(res.x[0]), float(res.x[1])
    m1_s, m11_s, pc_s, corr2_s, ent_s = transfer_moments(h_star, J_star)
    loss_star = float(ring_obj(res.x))

    exact_metrics = {
        "Marg P(Xi>.5)": m1_s,
        "Cond P(Xi|Xi+1)": pc_s,
        "Corr2(Xi,Xi+2)": corr2_s,
    }

    def sample_metrics(X: np.ndarray) -> dict[str, float]:
        S = (X > 0.5).astype(np.float64)
        p_marg = S.mean(axis=0)
        p_cond = np.array([
            S[S[:, (i + 1) % D] > 0.5, i].mean()
            if (S[:, (i + 1) % D] > 0.5).any() else 0.0
            for i in range(D)
        ])
        corr2 = np.array([
            np.corrcoef(S[:, i], S[:, (i + 2) % D])[0, 1] for i in range(D)
        ])
        return {
            "Marg P(Xi>.5)": float(p_marg.mean()),
            "Cond P(Xi|Xi+1)": float(p_cond.mean()),
            "Corr2(Xi,Xi+2)": float(corr2.mean()),
            # Per-site typical (MAE) and worst-case errors across all 100 sites!
            "Marg MAE(100)": float(np.mean(np.abs(p_marg - m1_s))),
            "Cond MAE(100)": float(np.mean(np.abs(p_cond - pc_s))),
            "Marg MaxErr(100)": float(np.max(np.abs(p_marg - m1_s))),
            "Cond MaxErr(100)": float(np.max(np.abs(p_cond - pc_s))),
        }

    return {
        "key": "p5",
        "title": f"P5: {D}-Variable Ring (Exact 2×2 Transfer Matrix)",
        "V": V, "E": E, "bkw": {},
        "th_star": np.array([h_star, J_star]),
        "loss_star": loss_star, "phi_star": loss_star + ent_s,
        "exact_metrics": exact_metrics,
        "eval_exact": None,  # per-site heterogeneous theta_t doesn't collapse to 2 scalars
        "sample_metrics": sample_metrics,
        "steps": 400, "n_chains": 512, "lr": 0.05, "n_eval": 102_400,
    }


# ===========================================================================
# 2. Evaluation & Plotting
# ===========================================================================
def measure_sampling_and_autocorr(info: dict, n_total: int, n_warmup: int = 200,
                                  thin: int = 3, seed: int = 1):
    n_chains = info["states"].shape[0]
    n_vars = info["states"].shape[1]
    n_draws = max(4, (n_total + n_chains - 1) // n_chains)

    t0 = time.time()
    X = info["sample"](n_draws * n_chains, n_warmup=n_warmup, thin=thin, seed=seed)
    t_samp = time.time() - t0

    D = X.reshape(n_draws, n_chains, n_vars)
    ac1, ess_list = [], []
    for d in range(n_vars):
        r = float(np.corrcoef(D[:-1, :, d].ravel(), D[1:, :, d].ravel())[0, 1])
        ac1.append(r)
        iat = (1.0 + max(r, 0.0)) / max(1.0 - max(r, 0.0), 1e-3)
        ess_list.append(float(X.shape[0] / iat))
    min_ess = min(ess_list)
    return X, {
        "sample_sec": t_samp,
        "max_lag1_ac": max(ac1),
        "median_lag1_ac": float(np.median(ac1)),
        "min_ess": min_ess,
        "min_ess_per_sec": min_ess / max(t_samp, 1e-6),
    }


def plot_problem(prob_res: dict, out_path: Path):
    tr = prob_res["traj"]
    it = np.asarray(tr["iteration"])
    win = 15
    kern = np.ones(win) / win

    has_exact_traj = len(tr.get("exact_iters", [])) > 0
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 8.2))
    fig.suptitle(prob_res["title"], fontsize=13, fontweight="bold")

    # 1. Penalty / Exact Objective Gap
    ax = axes[0, 0]
    if has_exact_traj:
        ax.semilogy(tr["exact_iters"], tr["loss_gap"], color="#2980b9", lw=1.8, label="L(θ_t) − L* (exact)")
        ax.set_ylabel("L(θ_t) − L* (nats)")
        ax.set_title("True Objective Gap (Exact Quadrature)")
    else:
        ax.plot(it, tr["penalty"], color="#2980b9", lw=1.5, label="live penalty Φ(m̂_t)")
        ax.axhline(prob_res["phi_star"], color="crimson", ls="--", lw=1.2, label=f"exact Φ* = {prob_res['phi_star']:.2f}")
        ax.set_ylabel("Penalty Φ(m̂_t)")
        ax.set_title("Live Penalty vs Exact Φ*")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)

    # 2. Exact Moment Error OR Parameter Norm
    ax = axes[0, 1]
    if has_exact_traj:
        ax.semilogy(tr["exact_iters"], np.maximum(tr["max_exact_mom_err"], 1e-5), color="#27ae60", lw=1.8, label="max |m(θ_t) − m*|")
        ax.axhline(1e-3, color="crimson", ls="--", lw=1.2, label="3-decimal target (1e-3)")
        ax.set_ylabel("max |m(θ_t) − m*|")
        ax.set_title("Exact Moment Error Along Trajectory")
    else:
        ax.plot(it, tr["theta_norm"], color="#27ae60", lw=1.8, label="‖θ_unscaled‖₂")
        ax.set_ylabel("‖θ_unscaled‖₂")
        ax.set_title("Parameter Norm Trajectory")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)

    # 3. Step norm & Grad norm
    ax = axes[1, 0]
    upd_s = np.convolve(np.asarray(tr["update_norm"]), kern, mode="valid")
    gn_s = np.convolve(np.asarray(tr["grad_norm"]), kern, mode="valid")
    it_s = it[win // 2 : win // 2 + len(upd_s)]
    ax.semilogy(it_s, np.maximum(upd_s, 1e-6), color="#8e44ad", lw=1.6, label="|Δθ_unscaled| (15-avg)")
    ax.semilogy(it_s, np.maximum(gn_s, 1e-6), color="#e67e22", lw=1.3, alpha=0.8, label="|g| (15-avg)")
    ax.set_xlabel("Iteration")
    ax.set_ylabel("Norm")
    ax.set_title("Step Norm & Gradient Norm")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)

    # 4. HMC Step Size, Accept Rate, LR
    ax = axes[1, 1]
    ax.plot(it, tr["step_size"], color="#2c3e50", lw=1.5, label="HMC step_size ε")
    acc_s = np.convolve(np.asarray(tr["accept_rate"]), kern, mode="valid")
    ax.plot(it_s, acc_s, color="#16a085", lw=1.5, label="Accept rate (15-avg)")
    ax.axhline(0.65, color="#16a085", ls=":", lw=1.0, alpha=0.6)
    ax2 = ax.twinx()
    ax2.plot(it, tr["lr"], color="black", ls="--", lw=1.2, alpha=0.6, label="lr")
    ax2.set_ylabel("Learning rate (dashed)", fontsize=9)
    ax.set_xlabel("Iteration")
    ax.set_ylabel("step_size / accept_rate")
    ax.set_title("HMC Health & LR Schedule")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8, loc="upper right")

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_summary(results: dict, out_path: Path):
    keys = list(results.keys())
    labels = [results[k]["short_label"] for k in keys]
    opt_errs = [results[k].get("opt_err", np.nan) for k in keys]
    samp_errs = [results[k].get("sampler_err", np.nan) for k in keys]
    tot_errs = [results[k]["headline_err"] for k in keys]
    ac1s = [results[k]["sampling"]["max_lag1_ac"] for k in keys]

    fig, axes = plt.subplots(1, 2, figsize=(13.0, 4.8))
    fig.suptitle("Consolidated Baseline Benchmark Gate (Small Toys + Asymmetric Bimodal + 100-Var Ring)",
                 fontsize=12, fontweight="bold")

    x = np.arange(len(keys))
    w = 0.25
    ax = axes[0]
    ax.bar(x - w, tot_errs, width=w, color="#2c3e50", label="Total err (vs exact)")
    ax.bar(x, [e if np.isfinite(e) else 0.0 for e in opt_errs], width=w, color="#e67e22", label="Optimizer err |m(θ)−m*|")
    ax.bar(x + w, [e if np.isfinite(e) else 0.0 for e in samp_errs], width=w, color="#2980b9", label="Sampler err |m̂−m(θ)|")
    ax.axhline(1e-3, color="crimson", ls="--", lw=1.5, label="3-decimal target (1e-3)")
    ax.set_yscale("log")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.5)
    ax.set_ylabel("Max Absolute Error")
    ax.set_title("Error Decomposition: Total = Optimizer + Sampler")
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(fontsize=8)

    ax = axes[1]
    ax.bar(x, ac1s, width=0.45, color="#16a085")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.5)
    ax.set_ylim(0.0, 1.05)
    ax.set_ylabel("Worst-dim Lag-1 Autocorrelation")
    ax.set_title("Sampler Mixing (Lower is Better)")
    ax.grid(True, axis="y", alpha=0.3)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def run(selected: list[str] | None = None):
    builders = {
        "p1a": (lambda: build_p1(tight=False), "P1a: 3-Var\n(Soft)"),
        "p1b": (lambda: build_p1(tight=True), "P1b: 3-Var\n(Tight)"),
        "p2": (build_p2, "P2: Conj\nP(x|R&H)"),
        "p4": (build_p4_asymmetric, "P4: Asym\nBimodal"),
        "p5": (build_p5_ring_100, "P5: 100-Var\nRing"),
    }
    keys = selected if selected else list(builders.keys())

    results = {}
    for k in keys:
        prob = builders[k][0]()
        short_label = builders[k][1]
        print("\n" + "=" * 78)
        print(prob["title"])
        print("  Exact metrics:", {m: round(v, 5) for m, v in prob["exact_metrics"].items()})
        print("  Exact theta* :", np.round(prob["th_star"], 4), f"  L*={prob['loss_star']:.5f}")
        print("=" * 78)

        t0 = time.time()
        _, info = fit_terms(
            prob["V"], prob["E"],
            steps=prob["steps"],
            n_chains=prob["n_chains"],
            lr=prob["lr"],
            seed=0,
            track_theta=(prob["eval_exact"] is not None),
            verbose=(k == "p5"),
            **prob["bkw"],
        )
        fit_sec = time.time() - t0
        hist = info["history"]

        X, samp_diag = measure_sampling_and_autocorr(info, n_total=prob["n_eval"], seed=1)
        s_metrics = prob["sample_metrics"](X)
        errs = {m: s_metrics[m] - prob["exact_metrics"][m] for m in prob["exact_metrics"]}

        # Error decomposition (when exact evaluator exists for arbitrary theta)
        exact_iters, loss_gap, max_exact_mom_err = [], [], []
        opt_err = float("nan")
        sampler_err = float("nan")
        final_loss_gap = float("nan")
        exact_at_final = None
        if prob["eval_exact"] is not None:
            thetas = hist["theta_unscaled"]
            idxs = list(range(0, len(thetas), 10))
            if (len(thetas) - 1) not in idxs:
                idxs.append(len(thetas) - 1)
            for idx in idxs:
                l_t, _, _, m_t = prob["eval_exact"](thetas[idx])
                exact_iters.append(idx + 1)
                loss_gap.append(max(l_t - prob["loss_star"], 1e-12))
                max_exact_mom_err.append(
                    max(abs(m_t[m] - prob["exact_metrics"][m]) for m in prob["exact_metrics"])
                )
            l_fin, _, _, exact_at_final = prob["eval_exact"](info["theta_unscaled"])
            final_loss_gap = max(l_fin - prob["loss_star"], 1e-12)
            opt_err = max(abs(exact_at_final[m] - prob["exact_metrics"][m]) for m in prob["exact_metrics"])
            sampler_err = max(abs(s_metrics[m] - exact_at_final[m]) for m in prob["exact_metrics"])
            headline_err = max(abs(v) for v in errs.values())
        else:
            # For P5 (100-var ring), headline error is max of per-site MAE across the 100 sites
            headline_err = max(s_metrics["Marg MAE(100)"], s_metrics["Cond MAE(100)"])

        prob_res = {
            "key": k,
            "title": prob["title"],
            "short_label": short_label,
            "fit_sec": fit_sec,
            "exact_metrics": prob["exact_metrics"],
            "exact_at_final_theta": exact_at_final,
            "sample_metrics": s_metrics,
            "errors": errs,
            "headline_err": headline_err,
            "opt_err": opt_err,
            "sampler_err": sampler_err,
            "final_loss_gap": final_loss_gap,
            "phi_star": prob["phi_star"],
            "final_step_size": hist["step_size"][-1],
            "final_accept": hist["accept_rate"][-1],
            "sampling": samp_diag,
            "traj": {
                "iteration": hist["iteration"],
                "penalty": hist["penalty"],
                "accept_rate": hist["accept_rate"],
                "step_size": hist["step_size"],
                "lr": hist["lr"],
                "grad_norm": hist["grad_norm"],
                "update_norm": hist["update_norm"],
                "theta_norm": hist["theta_norm"],
                "exact_iters": exact_iters,
                "loss_gap": loss_gap,
                "max_exact_mom_err": max_exact_mom_err,
            },
        }
        results[k] = prob_res
        plot_problem(prob_res, OUT_DIR / f"problem_{k}.png")

        print(
            f"  fit={fit_sec:5.1f}s | samp={samp_diag['sample_sec']:4.1f}s | "
            f"headline_err={headline_err:.5f} | opt_err={opt_err:.5f} | samp_err={sampler_err:.5f} | "
            f"ss={hist['step_size'][-1]:.4f} | ac1_max={samp_diag['max_lag1_ac']:.3f} | "
            f"ESS/s={samp_diag['min_ess_per_sec']:7.0f}"
        )
        print("  Samples:", {m: round(v, 5) for m, v in s_metrics.items()})
        if exact_at_final is not None:
            print("  Exact@θ:", {m: round(v, 5) for m, v in exact_at_final.items()})

    plot_summary(results, OUT_DIR / "baseline_summary.png")
    with open(OUT_DIR / "summary.json", "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved baseline gate plots & summary JSON to {OUT_DIR}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", nargs="*", default=None,
                        choices=["p1a", "p1b", "p2", "p4", "p5"])
    args = parser.parse_args()
    run(args.only)
