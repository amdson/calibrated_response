"""Vectorized O(1)-compile evaluator for ``ConstraintTerm`` lists.

``stack_terms`` concatenates ``E`` separate Python closures for ``H(u)`` and
``Phi(m)``. At small ``E`` (10–30) that compiles in <1s, but at prediction-
exchange scale (``D = 50–200``, ``E = 140–600``), XLA compilation of an
unrolled 500-closure graph scales as ~O(E^2.5) (taking 6–40 minutes while
actual MCMC execution takes seconds).

This module inspects ``DistributionBuilder.constraints`` (without modifying
``maxent_sampler``) and packs all standard indicator / moment / product
statistics into a single vectorized ``(K_vec, M)`` gather+product table and
all standard penalties into grouped vectorized ops — giving constant O(1) XLA
graph size regardless of ``E``.  Any custom expression, equation, or
unrecognized closure automatically falls back to its original ``ConstraintTerm``
closure, and a lightweight build-time check verifies exact numerical parity.
"""

from __future__ import annotations

from typing import Callable, Optional, Sequence

import jax
import jax.numpy as jnp
import numpy as np

from calibrated_response.maxent_sampler.constraint_terms import _EPS, _logit, _var

# Atomic factor modes:
#   0 = raw value x[:, site]
#   1 = straight-through / hard indicator 1[sign * (x[:, site] - thr) > 0]
#   2 = smooth sigmoid indicator sigmoid(sharp * sign * (x[:, site] - thr))
#   3 = constant 1.0 (padding slot)
_MODE_VAL = 0
_MODE_HARD = 1
_MODE_SOFT = 2
_MODE_ONE = 3


def _closure_vars(fn: Callable) -> dict[str, object]:
    code = getattr(fn, "__code__", None)
    closure = getattr(fn, "__closure__", None)
    if code is None or closure is None:
        return {}
    out = {}
    for name, cell in zip(code.co_freevars, closure):
        try:
            out[name] = cell.cell_contents
        except ValueError:
            return {}
    return out


def _extract_atoms(
    fn: Callable, n_vars: int, *, force_hard: bool = False
) -> Optional[list[tuple[int, int, float, float, float]]]:
    """Recognize standard indicator/value/conjunction closures into atomic specs.

    Returns a list of ``(mode, site, threshold, sign, sharpness)`` factors whose
    product equals ``fn(x)``, or ``None`` if ``fn`` is a custom expression.
    """
    cv = _closure_vars(fn)
    if not cv:
        return None

    # straight_through(soft_f, hard_f)
    if "soft_f" in cv and "hard_f" in cv and callable(cv["soft_f"]):
        return _extract_atoms(cv["soft_f"], n_vars, force_hard=True)

    # _and_all(fs)
    if "fs" in cv and isinstance(cv["fs"], (list, tuple)) and len(cv["fs"]) >= 1:
        atoms = []
        for sub in cv["fs"]:
            if not callable(sub):
                return None
            sub_a = _extract_atoms(sub, n_vars, force_hard=force_hard)
            if sub_a is None:
                return None
            atoms.extend(sub_a)
        return atoms

    # soft_gt(site, threshold, sharpness) / soft_lt(site, threshold, sharpness)
    if {"site", "threshold", "sharpness"}.issubset(cv.keys()):
        site = int(cv["site"])
        thr = float(cv["threshold"])
        sharp = float(cv["sharpness"])
        if not (0 <= site < n_vars):
            return None
        probe = np.zeros((2, n_vars), dtype=np.float32)
        probe[0, site] = thr - 1.0 / max(sharp, 1.0)
        probe[1, site] = thr + 1.0 / max(sharp, 1.0)
        try:
            pv = np.asarray(fn(jnp.asarray(probe)), dtype=np.float64)
        except Exception:
            return None
        if pv.shape != (2,):
            return None
        sign = 1.0 if pv[1] > pv[0] else -1.0
        mode = _MODE_HARD if force_hard else _MODE_SOFT
        return [(mode, site, thr, sign, sharp)]

    # _hard_event(idx, threshold, greater)
    if {"idx", "threshold", "greater"}.issubset(cv.keys()):
        site = int(cv["idx"])
        thr = float(cv["threshold"])
        sign = 1.0 if bool(cv["greater"]) else -1.0
        if not (0 <= site < n_vars):
            return None
        return [(_MODE_HARD, site, thr, sign, 80.0)]

    # _moment_events: lambda x: x[:, idx]
    if set(cv.keys()) == {"idx"} and isinstance(cv["idx"], (int, np.integer)):
        site = int(cv["idx"])
        if not (0 <= site < n_vars):
            return None
        probe = np.zeros((2, n_vars), dtype=np.float32)
        probe[0, site] = 0.125
        probe[1, site] = 0.875
        try:
            pv = np.asarray(fn(jnp.asarray(probe)), dtype=np.float64)
        except Exception:
            return None
        if pv.shape == (2,) and abs(pv[0] - 0.125) < 1e-5 and abs(pv[1] - 0.875) < 1e-5:
            return [(_MODE_VAL, site, 0.0, 1.0, 0.0)]

    return None


def _term_stat_atoms(cst: tuple, n_vars: int) -> Optional[list[list[tuple]]]:
    """Return per-statistic-column atom lists for a supported constraint tuple."""
    kind = cst[0]
    if kind in ("expect", "expect_ineq", "logit_expect", "logit_expect_ineq",
                "prob_nll", "prob_ineq_nll"):
        fa = _extract_atoms(cst[1], n_vars)
        return [fa] if fa is not None else None

    if kind in ("expect_nll", "expect_ineq_nll"):
        fa = _extract_atoms(cst[1], n_vars)
        return [fa, fa + fa] if fa is not None else None

    if kind in ("cond_expect", "cond_expect_ineq", "logit_cond_expect",
                "logit_cond_expect_ineq", "cond_prob_nll", "cond_prob_ineq_nll"):
        fa = _extract_atoms(cst[1], n_vars)
        ca = _extract_atoms(cst[2], n_vars)
        return [fa + ca, ca] if (fa is not None and ca is not None) else None

    if kind in ("cond_expect_nll", "cond_expect_ineq_nll"):
        fa = _extract_atoms(cst[1], n_vars)
        ca = _extract_atoms(cst[2], n_vars)
        return [fa + ca, ca, fa + fa + ca] if (fa is not None and ca is not None) else None

    if kind == "cov":
        fa = _extract_atoms(cst[1], n_vars)
        ga = _extract_atoms(cst[2], n_vars)
        return [fa, ga, fa + ga] if (fa is not None and ga is not None) else None

    if kind in ("corr", "corr_ineq"):
        fa = _extract_atoms(cst[1], n_vars)
        ga = _extract_atoms(cst[2], n_vars)
        if fa is None or ga is None:
            return None
        return [fa, ga, fa + ga, fa + fa, ga + ga]

    if kind in ("log_or", "log_or_ineq"):
        fa = _extract_atoms(cst[1], n_vars)
        ga = _extract_atoms(cst[2], n_vars)
        extra = cst[6:] if kind == "log_or_ineq" else cst[5:]
        cond = extra[0] if extra and extra[0] is not None else None
        if fa is None or ga is None:
            return None
        if cond is None:
            return [fa + ga, fa, ga]
        ca = _extract_atoms(cond, n_vars)
        if ca is None:
            return None
        return [fa + ga + ca, fa + ca, ga + ca, ca]

    return None


def compile_fast_terms(
    constraints: Sequence[tuple],
    terms: Sequence,
    lower: np.ndarray,
    span: np.ndarray,
    n_vars: int,
) -> tuple[Callable, Callable]:
    """Build O(1)-compile vectorized ``(H_u, Phi)`` matching ``stack_terms(tn)``.

    ``H_u(u)`` maps normalised states ``u`` of shape ``(C, D)`` -> ``(C, K)``
    in the exact column order of ``terms``.  ``Phi(m, n, beta_t=None)`` maps
    stacked means ``m`` of shape ``(K,)`` -> scalar penalty.
    """
    lower_j = jnp.asarray(lower, dtype=jnp.float32)
    span_j = jnp.asarray(span, dtype=jnp.float32)

    # Filter constraints to match terms (skipping unsupported kinds)
    supported_csts = [c for c in constraints if c[0] not in ("mmd", "onoff")]
    if len(supported_csts) != len(terms):
        # Safety fallback if caller passed mismatched lists
        from calibrated_response.maxent_smm.term_gradient import stack_terms
        return stack_terms(terms)

    # ---- 1. Vectorized H(u) --------------------------------------------
    vec_cols_atoms: list[list[tuple]] = []
    vec_col_targets: list[int] = []
    extra_terms_h: list[tuple[Callable, int, int]] = []  # (t.h, start_col, n_stats)

    col_off = 0
    for cst, t in zip(supported_csts, terms):
        sa = _term_stat_atoms(cst, n_vars)
        if sa is not None and len(sa) == t.n_stats:
            for j, atoms in enumerate(sa):
                vec_cols_atoms.append(atoms)
                vec_col_targets.append(col_off + j)
        else:
            extra_terms_h.append((t.h, col_off, t.n_stats))
        col_off += t.n_stats
    total_k = col_off

    if vec_cols_atoms:
        k_vec = len(vec_cols_atoms)
        m_max = max(len(a) for a in vec_cols_atoms)
        modes_np = np.full((k_vec, m_max), _MODE_ONE, dtype=np.int32)
        sites_np = np.zeros((k_vec, m_max), dtype=np.int32)
        thrs_np = np.zeros((k_vec, m_max), dtype=np.float32)
        signs_np = np.ones((k_vec, m_max), dtype=np.float32)
        sharps_np = np.ones((k_vec, m_max), dtype=np.float32)
        for ci, atoms in enumerate(vec_cols_atoms):
            for mi, (md, st, th, sg, sh) in enumerate(atoms):
                modes_np[ci, mi] = md
                sites_np[ci, mi] = st
                thrs_np[ci, mi] = th
                signs_np[ci, mi] = sg
                sharps_np[ci, mi] = sh

        has_hard = bool(np.any(modes_np == _MODE_HARD))
        has_soft = bool(np.any(modes_np == _MODE_SOFT))
        modes_j = jnp.asarray(modes_np)
        sites_j = jnp.asarray(sites_np)
        thrs_j = jnp.asarray(thrs_np)
        signs_j = jnp.asarray(signs_np)
        sharps_j = jnp.asarray(sharps_np)

        # Build column reorder index so output matches exact term order 0..K-1
        if extra_terms_h:
            src_order = list(vec_col_targets)
            for _, start_c, ns in extra_terms_h:
                src_order.extend(range(start_c, start_c + ns))
            inv_perm = np.empty(total_k, dtype=np.int32)
            for src_i, dst_i in enumerate(src_order):
                inv_perm[dst_i] = src_i
            inv_perm_j = jnp.asarray(inv_perm)
        else:
            inv_perm_j = None

        def _eval_atoms(
            vals: jnp.ndarray,
            m_arr: jnp.ndarray,
            t_arr: jnp.ndarray,
            sg_arr: jnp.ndarray,
            sh_arr: jnp.ndarray,
        ) -> jnp.ndarray:
            z = sg_arr * (vals - t_arr)
            if has_hard and not has_soft:
                ind_h = (z > 0.0).astype(jnp.float32)
                atom = jnp.where(
                    m_arr == _MODE_VAL, vals,
                    jnp.where(m_arr == _MODE_HARD, ind_h, 1.0),
                )
            elif has_soft and not has_hard:
                ind_s = jax.nn.sigmoid(sh_arr * z)
                atom = jnp.where(
                    m_arr == _MODE_VAL, vals,
                    jnp.where(m_arr == _MODE_SOFT, ind_s, 1.0),
                )
            else:
                ind_s = jax.nn.sigmoid(sh_arr * z)
                ind_h = (z > 0.0).astype(jnp.float32)
                ind_st = ind_s + jax.lax.stop_gradient(ind_h - ind_s)
                atom = jnp.where(
                    m_arr == _MODE_VAL, vals,
                    jnp.where(
                        m_arr == _MODE_HARD, ind_st,
                        jnp.where(m_arr == _MODE_SOFT, ind_s, 1.0),
                    ),
                )
            return jnp.prod(atom, axis=-1)

        def _eval_vec(x: jnp.ndarray) -> jnp.ndarray:
            return _eval_atoms(x[:, sites_j], modes_j, thrs_j, signs_j, sharps_j)

        if not extra_terms_h:
            def H_fast(u: jnp.ndarray) -> jnp.ndarray:
                x = lower_j + span_j * u
                return _eval_vec(x)
        else:
            def H_fast(u: jnp.ndarray) -> jnp.ndarray:
                x = lower_j + span_j * u
                hv = _eval_vec(x)
                # Note: extra terms in `terms` are already rescaled (expect u),
                # so pass `u` directly to them.
                he = [fn(u) for fn, _, _ in extra_terms_h]
                cat = jnp.concatenate([hv, *he], axis=-1)
                return cat[:, inv_perm_j]

        # Build sparse O(degree) per-coordinate delta energy factory for large
        # sparse graphs (e.g. D=50..200 Polymarket exchanges) so single-site
        # Gibbs/MH updates only evaluate features touching coordinate d.
        adj_lists: list[list[int]] = [[] for _ in range(n_vars)]
        for ci in range(k_vec):
            touched_d = {
                int(sites_np[ci, mi])
                for mi in range(m_max)
                if modes_np[ci, mi] != _MODE_ONE
            }
            for d_i in touched_d:
                adj_lists[d_i].append(ci)
        deg_max = max((len(lst) for lst in adj_lists), default=0)

        if deg_max > 0 and deg_max < int(0.5 * k_vec) and len(extra_terms_h) <= 12:
            adj_feats_np = np.zeros((n_vars, deg_max), dtype=np.int32)
            adj_mask_np = np.zeros((n_vars, deg_max), dtype=np.float32)
            for d_i, lst in enumerate(adj_lists):
                for j_i, fi in enumerate(lst):
                    adj_feats_np[d_i, j_i] = fi
                    adj_mask_np[d_i, j_i] = 1.0
            adj_feats_j = jnp.asarray(adj_feats_np)
            adj_mask_j = jnp.asarray(adj_mask_np)
            vec_targets_j = jnp.asarray(vec_col_targets, dtype=jnp.int32)

            def _make_coord_delta(scales_opt):
                sc_j = jnp.asarray(scales_opt, jnp.float32) if scales_opt is not None else None

                def coord_delta_fn(theta, u_states, d, u_prop_col):
                    th_s = (theta / sc_j) if sc_j is not None else theta
                    vec_w = th_s[vec_targets_j]
                    f_idx = adj_feats_j[d]                          # (deg_max,)
                    f_msk = adj_mask_j[d]                           # (deg_max,)
                    sub_sites = sites_j[f_idx]                      # (deg_max, M)
                    sub_modes = modes_j[f_idx]
                    sub_thrs = thrs_j[f_idx]
                    sub_signs = signs_j[f_idx]
                    sub_sharps = sharps_j[f_idx]
                    w_d = vec_w[f_idx] * f_msk                      # (deg_max,)

                    u_cur_sub = u_states[:, sub_sites]              # (C, deg_max, M)
                    x_cur_sub = lower_j[sub_sites] + span_j[sub_sites] * u_cur_sub
                    x_prop_d = lower_j[d] + span_j[d] * u_prop_col[:, None, None]
                    x_prop_sub = jnp.where(sub_sites[None, :, :] == d, x_prop_d, x_cur_sub)
                    h_cur = _eval_atoms(x_cur_sub, sub_modes, sub_thrs, sub_signs, sub_sharps)
                    h_prop = _eval_atoms(x_prop_sub, sub_modes, sub_thrs, sub_signs, sub_sharps)
                    dE = (h_prop - h_cur) @ w_d
                    if extra_terms_h:
                        u_prop_full = u_states.at[:, d].set(u_prop_col)
                        for fn_e, start_c, ns in extra_terms_h:
                            w_e = th_s[start_c : start_c + ns]
                            dE = dE + (fn_e(u_prop_full) - fn_e(u_states)) @ w_e
                    return dE

                return coord_delta_fn

            H_fast._make_coord_delta = _make_coord_delta
    else:
        def H_fast(u: jnp.ndarray) -> jnp.ndarray:
            return jnp.concatenate([t.h(u) for t in terms], axis=-1)

    # ---- 2. Vectorized Phi(m, n, beta_t=None) --------------------------
    # Group standard penalty kinds into batched index/parameter arrays.
    g_prob_nll = []          # (i0, t, k, beta)
    g_cprob_nll = []         # (i0, i1, t, k, beta)
    g_exp_sq = []            # (i0, tg, w, dir_sgn: 0=eq, +1=le, -1=ge)
    g_cexp_sq = []           # (i0, i1, tg, w, dir_sgn)
    g_lexp_sq = []           # (i0, lt, w, dir_sgn)
    g_lcexp_sq = []          # (i0, i1, lt, w, dir_sgn)
    g_exp_nll = []           # (i0, i1, tg, k, tau, beta)
    g_cexp_nll = []          # (i0, i1, i2, tg, k, tau, beta)
    g_corr = []              # (i0, i1, i2, i3, i4, tg, w, dir_sgn)
    g_lor = []               # (i0, i1, i2, i3, has_c, tg, w, dir_sgn)
    extra_phis = []          # (t, start, n_stats)

    def _dir_sgn(d: str) -> float:
        return 1.0 if d == "le" else -1.0

    off = 0
    for cst, t in zip(supported_csts, terms):
        k = cst[0]
        if k == "prob_nll":
            tg = float(np.clip(cst[2], 1e-4, 1.0 - 1e-4))
            kk = float(cst[3])
            bt = float(cst[4]) if len(cst) > 4 else 0.0
            g_prob_nll.append((off, tg, kk, bt))
        elif k == "cond_prob_nll":
            tg = float(np.clip(cst[3], 1e-4, 1.0 - 1e-4))
            kk = float(cst[4])
            bt = float(cst[5]) if len(cst) > 5 else 0.0
            g_cprob_nll.append((off, off + 1, tg, kk, bt))
        elif k == "expect":
            w = float(cst[3]) if len(cst) > 3 else 1.0
            g_exp_sq.append((off, float(cst[2]), w, 0.0))
        elif k == "expect_ineq":
            g_exp_sq.append((off, float(cst[2]), float(cst[3]), _dir_sgn(cst[4])))
        elif k == "cond_expect":
            w = float(cst[4]) if len(cst) > 4 else 1.0
            g_cexp_sq.append((off, off + 1, float(cst[3]), w, 0.0))
        elif k == "cond_expect_ineq":
            g_cexp_sq.append((off, off + 1, float(cst[3]), float(cst[4]), _dir_sgn(cst[5])))
        elif k == "logit_expect":
            w = float(cst[3]) if len(cst) > 3 else 1.0
            g_lexp_sq.append((off, float(_logit(cst[2])), w, 0.0))
        elif k == "logit_expect_ineq":
            g_lexp_sq.append((off, float(_logit(cst[2])), float(cst[3]), _dir_sgn(cst[4])))
        elif k == "logit_cond_expect":
            w = float(cst[4]) if len(cst) > 4 else 1.0
            g_lcexp_sq.append((off, off + 1, float(_logit(cst[3])), w, 0.0))
        elif k == "logit_cond_expect_ineq":
            g_lcexp_sq.append((off, off + 1, float(_logit(cst[3])), float(cst[4]), _dir_sgn(cst[5])))
        elif k == "expect_nll":
            tau = float(cst[4]) if len(cst) > 4 else 0.0
            bt = float(cst[5]) if len(cst) > 5 else 0.5
            g_exp_nll.append((off, off + 1, float(cst[2]), float(cst[3]), tau, bt))
        elif k == "cond_expect_nll":
            tau = float(cst[5]) if len(cst) > 5 else 0.0
            bt = float(cst[6]) if len(cst) > 6 else 0.5
            g_cexp_nll.append((off, off + 1, off + 2, float(cst[3]), float(cst[4]), tau, bt))
        elif k in ("corr", "corr_ineq"):
            w = float(cst[4]) if len(cst) > 4 else 1.0
            ds = _dir_sgn(cst[5]) if k == "corr_ineq" else 0.0
            g_corr.append((off, off + 1, off + 2, off + 3, off + 4, float(cst[3]), w, ds))
        elif k in ("log_or", "log_or_ineq"):
            ds = _dir_sgn(cst[5]) if k == "log_or_ineq" else 0.0
            extra = cst[6:] if k == "log_or_ineq" else cst[5:]
            has_c = 1.0 if (extra and extra[0] is not None) else 0.0
            i3 = off + 3 if has_c > 0.5 else off
            g_lor.append((off, off + 1, off + 2, i3, has_c, float(cst[3]), float(cst[4]), ds))
        else:
            extra_phis.append((t, off, t.n_stats))
        off += t.n_stats

    def _pack(rows, int_cols):
        if not rows:
            return None
        arr = list(zip(*rows))
        return tuple(
            jnp.asarray(col, jnp.int32 if i in int_cols else jnp.float32)
            for i, col in enumerate(arr)
        )

    p_pnll = _pack(g_prob_nll, {0})
    p_cpnll = _pack(g_cprob_nll, {0, 1})
    p_esq = _pack(g_exp_sq, {0})
    p_cesq = _pack(g_cexp_sq, {0, 1})
    p_lesq = _pack(g_lexp_sq, {0})
    p_lcesq = _pack(g_lcexp_sq, {0, 1})
    p_enll = _pack(g_exp_nll, {0, 1})
    p_cenll = _pack(g_cexp_nll, {0, 1, 2})
    p_corr = _pack(g_corr, {0, 1, 2, 3, 4})
    p_lor = _pack(g_lor, {0, 1, 2, 3})

    def _sq_or_hinge(resid, ds):
        return jnp.where(ds == 0.0, resid ** 2, jax.nn.relu(ds * resid) ** 2)

    def _bin_kl(p_raw, t, k, beta, beta_t):
        p = jnp.clip(p_raw, 1e-4, 1.0 - 1e-4)
        kl = k * (t * (jnp.log(t) - jnp.log(p))
                  + (1.0 - t) * (jnp.log1p(-t) - jnp.log1p(-p)))
        if beta_t is None:
            return jnp.where(beta == 0.0, kl, jax.lax.stop_gradient(p * (1.0 - p) / k) ** beta * kl)
        return jax.lax.stop_gradient(p * (1.0 - p) / k) ** beta_t * kl

    def Phi_fast(m: jnp.ndarray, n, beta_t=None) -> jnp.ndarray:
        tot = jnp.zeros((), dtype=jnp.float32)
        if p_pnll is not None:
            i0, t, k, bt = p_pnll
            tot = tot + jnp.sum(_bin_kl(m[i0], t, k, bt, beta_t))
        if p_cpnll is not None:
            i0, i1, t, k, bt = p_cpnll
            cm = m[i0] / jnp.maximum(m[i1], 1.0 / n)
            tot = tot + jnp.sum(_bin_kl(cm, t, k, bt, beta_t))
        if p_esq is not None:
            i0, tg, w, ds = p_esq
            tot = tot + jnp.sum(w * _sq_or_hinge(m[i0] - tg, ds))
        if p_cesq is not None:
            i0, i1, tg, w, ds = p_cesq
            cm = m[i0] / jnp.maximum(m[i1], 1.0 / n)
            tot = tot + jnp.sum(w * _sq_or_hinge(cm - tg, ds))
        if p_lesq is not None:
            i0, lt, w, ds = p_lesq
            tot = tot + jnp.sum(w * _sq_or_hinge(_logit(m[i0]) - lt, ds))
        if p_lcesq is not None:
            i0, i1, lt, w, ds = p_lcesq
            cm = m[i0] / jnp.maximum(m[i1], 1.0 / n)
            tot = tot + jnp.sum(w * _sq_or_hinge(_logit(cm) - lt, ds))
        if p_enll is not None:
            i0, i1, tg, k, tau, bt = p_enll
            var = _var(m[i1], m[i0])
            s2 = var / k + tau * tau + 1e-30
            r2 = (m[i0] - tg) ** 2 - var / n
            nll = 0.5 * (r2 / s2 + jnp.log(s2))
            tot = tot + jnp.sum(jax.lax.stop_gradient(s2) ** bt * nll)
        if p_cenll is not None:
            i0, i1, i2, tg, k, tau, bt = p_cenll
            pc = m[i1]
            den = jnp.maximum(pc, 1.0 / n)
            mu = m[i0] / den
            var = jnp.maximum(m[i2] / den - 2.0 * mu * mu + mu * mu * (pc / den), 0.0)
            s2 = var / k + tau * tau + 1e-30
            n_eff = jnp.maximum(n * pc, 1.0)
            r2 = (mu - tg) ** 2 - var / n_eff
            nll = 0.5 * (r2 / s2 + jnp.log(s2))
            tot = tot + jnp.sum(jax.lax.stop_gradient(s2) ** bt * nll)
        if p_corr is not None:
            i0, i1, i2, i3, i4, tg, w, ds = p_corr
            c = m[i2] - m[i0] * m[i1]
            r = c / jnp.sqrt((_var(m[i3], m[i0]) + 1e-30) * (_var(m[i4], m[i1]) + 1e-30))
            tot = tot + jnp.sum(w * _sq_or_hinge(r - tg, ds))
        if p_lor is not None:
            i0, i1, i2, i3, has_c, tg, w, ds = p_lor
            c = jnp.where(has_c > 0.5, m[i3], 1.0)
            c0 = jnp.maximum(m[i0], 0.0) + 0.5 / n
            c1 = jnp.maximum(m[i1] - m[i0], 0.0) + 0.5 / n
            c2 = jnp.maximum(m[i2] - m[i0], 0.0) + 0.5 / n
            c3 = jnp.maximum(c - m[i1] - m[i2] + m[i0], 0.0) + 0.5 / n
            r = jnp.log(c0) + jnp.log(c3) - jnp.log(c1) - jnp.log(c2) - tg
            tot = tot + jnp.sum(w * _sq_or_hinge(r, ds))
        for t, a, sz in extra_phis:
            sl = jax.lax.dynamic_slice(m, (a,), (sz,))
            tot = tot + (t.phi(sl, n, beta_t) if t.takes_beta else t.phi(sl, n))
        return tot

    Phi_fast.n_stats = total_k

    # ---- 3. Lightweight build-time parity verification -----------------
    u_chk = jax.random.uniform(jax.random.PRNGKey(1337), (4, n_vars), dtype=jnp.float32)
    h_fast_chk = np.asarray(H_fast(u_chk), dtype=np.float64)
    h_ref_chk = np.concatenate([np.asarray(t.h(u_chk), dtype=np.float64) for t in terms], axis=-1)
    if h_fast_chk.shape != h_ref_chk.shape or not np.allclose(h_fast_chk, h_ref_chk, atol=1e-4, rtol=1e-4):
        from calibrated_response.maxent_smm.term_gradient import stack_terms
        return stack_terms(terms)

    m_chk = jnp.asarray(np.mean(h_ref_chk, axis=0), dtype=jnp.float32)
    phi_f = float(Phi_fast(m_chk, 4))
    phi_r = sum(float(t.phi(m_chk[a:a + t.n_stats], 4))
                for t, a in zip(terms, np.cumsum([0] + [t.n_stats for t in terms[:-1]])))
    if not np.isfinite(phi_f) or abs(phi_f - phi_r) > 1e-3 * max(1.0, abs(phi_r)):
        from calibrated_response.maxent_smm.term_gradient import stack_terms
        return stack_terms(terms)

    return H_fast, Phi_fast
