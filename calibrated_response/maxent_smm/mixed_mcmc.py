"""Gradient-free mixed binary-continuous EBM sampler (Gibbs + Coord-MH + Collapsed Cluster Flips + DE-XOR).

Operates natively on ``{0, 1}^{D_b} x [0, 1]^{D_c}`` without gradients w.r.t.
``x``, eliminating ``sigmoid(80)`` cliff walls on binary variables and allowing
exact hard indicators (``st_indicators=True``).

When ``energy_fn`` exposes ``_coord_delta_fn(theta, states, d, u_prop_col)``
(provided automatically by :mod:`calibrated_response.maxent_smm.fast_terms` on
sparse graphs), single-site Gibbs/MH sweeps, binary-pair flips, and Gray-code
collapsed continuous-binary cluster moves run in O(degree) per coordinate,
enabling full-D sweeps even at D = 200.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional, Sequence, Tuple

import jax
import jax.numpy as jnp
from jax import lax
import numpy as np

from calibrated_response.maxent_smm.mcmc import SamplerKernel

_MAX_CLUSTER_BINS = 4
_GRAY_FLIP_BIT = jnp.array([0, 1, 0, 2, 0, 1, 0, 3, 0, 1, 0, 2, 0, 1, 0], dtype=jnp.int32)
_GRAY_MASK = jnp.array([s ^ (s >> 1) for s in range(16)], dtype=jnp.int32)


@dataclass(frozen=True)
class MixedBuffer:
    """Persistent chain buffer on ``{0, 1}^{D_b} x [0, 1]^{D_c}``."""
    states: jnp.ndarray                         # (C, D)
    rng_key: jnp.ndarray
    step_size: float
    accept_rate: float = 0.0
    coord_scales: Optional[jnp.ndarray] = None  # (D,) per-coord MH scales
    bc_idx: Optional[jnp.ndarray] = None        # (P_c,) continuous var index per cluster
    bc_stats: Optional[jnp.ndarray] = None      # (P_c, 5) [n_bins, b0, b1, b2, b3]
    n_bc: int = 0
    bb_idx: Optional[jnp.ndarray] = None        # (P_b, 2) coupled (bin, bin) indices
    n_bb: int = 0
    adapt_step: int = 0


def _reflect_1d(z: jnp.ndarray) -> jnp.ndarray:
    """Fold 1-D continuous proposals symmetrically back into ``[0, 1]``."""
    z = jnp.mod(z, 2.0)
    return jnp.where(z > 1.0, 2.0 - z, z)


def _fit_coupled_structures(
    states_np: np.ndarray,
    is_binary: Sequence[bool],
    *,
    thresh: float = 0.35,
    max_cb: int = 16,
    max_bb: int = 48,
) -> tuple[list[tuple[int, list[int]]], list[tuple[int, int]]]:
    """Identify coupled continuous-binary clusters and binary-binary pairs.

    Called only when ``adapt=True``; the resulting cluster/pair tables are
    strictly frozen during ``adapt=False`` so post-warmup draws come from an
    exact stationary transition kernel.
    """
    n_vars = states_np.shape[1]
    sd = np.std(states_np, axis=0)
    valid = sd > 1e-6
    corr = np.zeros((n_vars, n_vars), dtype=np.float64)
    if valid.sum() >= 2:
        sub = (states_np[:, valid] - states_np[:, valid].mean(axis=0)) / sd[valid]
        corr[np.ix_(valid, valid)] = np.abs((sub.T @ sub) / sub.shape[0])
    np.fill_diagonal(corr, 0.0)

    # 1. Continuous-to-binary clusters: each continuous var grouped with up to 4
    #    most-correlated binaries (handles 1, 2, 3, or 4 locked thresholds at once).
    cb_cands = []
    for ci in range(n_vars):
        if is_binary[ci]:
            continue
        linked = [
            (float(corr[ci, bi]), bi)
            for bi in range(n_vars)
            if is_binary[bi] and float(corr[ci, bi]) >= thresh
        ]
        if linked:
            linked.sort(key=lambda t: -t[0])
            top_bins = [bi for _, bi in linked[:_MAX_CLUSTER_BINS]]
            cb_cands.append((linked[0][0], ci, top_bins))
    cb_cands.sort(key=lambda t: -t[0])
    cb_clusters = [(ci, bins) for _, ci, bins in cb_cands[:max_cb]]

    # 2. Binary-binary pairs (NegRisk mutexes, date ladders, funnels).
    bb_cands = []
    for i in range(n_vars):
        if not is_binary[i]:
            continue
        for j in range(i + 1, n_vars):
            if not is_binary[j]:
                continue
            r = float(corr[i, j])
            if r >= thresh:
                bb_cands.append((r, i, j))
    bb_cands.sort(key=lambda t: -t[0])
    bb_pairs = [(i, j) for _, i, j in bb_cands[:max_bb]]
    return cb_clusters, bb_pairs


def _build_mixed_coord_sweep_fn(
    batch_energy_fn: Callable,
    coord_delta_fn: Optional[Callable],
    is_binary: Sequence[bool],
    p_global: float = 0.2,
    n_sweep: int = 24,
) -> Callable:
    """Single-loop random-scan binary Gibbs + 1-D continuous MH sweep."""
    n_vars = len(is_binary)
    is_bin_arr = jnp.array(is_binary, dtype=jnp.bool_)

    @jax.jit
    def sweep(
        theta: jnp.ndarray,
        states: jnp.ndarray,
        cur_E: jnp.ndarray,
        rng_key: jnp.ndarray,
        coord_scales: jnp.ndarray,
    ):
        n_chains = states.shape[0]
        k_perm, k_mix, k_loc, k_glob, k_acc = jax.random.split(rng_key, 5)
        perm = jax.random.permutation(k_perm, n_vars)
        is_glob = jax.random.uniform(k_mix, (n_sweep, n_chains)) < p_global
        z_loc = jax.random.normal(k_loc, (n_sweep, n_chains))
        u_glob = jax.random.uniform(k_glob, (n_sweep, n_chains))
        u_acc = jax.random.uniform(k_acc, (n_sweep, n_chains), minval=1e-30)

        local_acc = jnp.zeros((n_vars,), dtype=jnp.float32)
        touched = jnp.zeros((n_vars,), dtype=jnp.float32)

        def body(i, carry):
            st, e_cur, l_acc, tch, tot_acc = carry
            d = perm[i]
            is_b = is_bin_arr[d]
            x_cur = st[:, d]
            x_bin = 1.0 - x_cur
            x_loc = _reflect_1d(x_cur + coord_scales[d] * z_loc[i])
            x_cont = jnp.where(is_glob[i], u_glob[i], x_loc)
            x_prop = jnp.where(is_b, x_bin, x_cont)

            if coord_delta_fn is not None:
                dE = coord_delta_fn(theta, st, d, x_prop)
                e_prop = e_cur + dE
                delta = -dE
            else:
                st_prop = st.at[:, d].set(x_prop)
                e_prop = batch_energy_fn(theta, st_prop)
                delta = e_cur - e_prop

            p_gibbs = jnp.where(jnp.isfinite(delta), jax.nn.sigmoid(delta), 0.0)
            acc_bin = u_acc[i] < p_gibbs
            log_alpha = jnp.where(jnp.isfinite(delta), delta, -jnp.inf)
            acc_cont = jnp.log(u_acc[i]) < log_alpha
            acc = jnp.where(is_b, acc_bin, acc_cont)

            col_new = jnp.where(acc, x_prop, x_cur)
            st_new = st.at[:, d].set(col_new)
            e_new = jnp.where(acc, e_prop, e_cur)

            loc_mask = (~is_glob[i]).astype(jnp.float32)
            loc_rate = (
                jnp.sum(acc.astype(jnp.float32) * loc_mask)
                / jnp.maximum(jnp.sum(loc_mask), 1.0)
            )
            l_acc = l_acc.at[d].set(jnp.where(is_b, l_acc[d], loc_rate))
            tch = tch.at[d].set(jnp.where(is_b, 0.0, 1.0))
            return (st_new, e_new, l_acc, tch, tot_acc + jnp.mean(acc.astype(jnp.float32)))

        st, e_cur, l_acc, tch, tot_acc = lax.fori_loop(
            0, n_sweep, body,
            (states, cur_E, local_acc, touched, jnp.zeros((), jnp.float32)),
        )
        return st, e_cur, l_acc, tch, tot_acc / n_sweep

    return sweep


def _build_cb_cluster_fn(
    batch_energy_fn: Callable,
    coord_delta_fn: Optional[Callable],
    max_cb: int,
) -> Callable:
    """Exact collapsed block-Gibbs MH move on ``(continuous c, <=4 coupled binaries)``.

    Proposes ``c'`` from a strictly symmetric 50/50 reflected-Gaussian /
    Uniform[0, 1] mixture, enumerates all ``2^m`` binary assignments at ``c``
    and ``c'`` via Gray-code single-bit flips to compute exact conditional
    partition functions ``Z(c)`` and ``Z(c')``, accepts with exact probability
    ``min(1, Z(c') / Z(c))``, and samples the new binary block from its exact
    conditional distribution ``exp(-E(b, c')) / Z(c')``.

    Satisfies exact detailed balance for any 1..4 locked thresholds on ``c``
    simultaneously (no Gaussian approximation).
    """
    @jax.jit
    def sweep(theta, states, cur_E, rng_key, cb_cont, cb_info, coord_scales, n_active):
        n_chains = states.shape[0]
        k_mix, k_loc, k_glob, k_acc, k_gum = jax.random.split(rng_key, 5)
        is_glob = jax.random.uniform(k_mix, (max_cb, n_chains)) < 0.5
        z_loc = jax.random.normal(k_loc, (max_cb, n_chains), dtype=jnp.float32)
        u_glob = jax.random.uniform(k_glob, (max_cb, n_chains), dtype=jnp.float32)
        u_acc = jax.random.uniform(k_acc, (max_cb, n_chains), minval=1e-30, dtype=jnp.float32)
        # Gumbel(0, 1) noise for exact categorical sampling over 2^m states
        u_g = jax.random.uniform(k_gum, (max_cb, 16, n_chains), minval=1e-20, maxval=1.0 - 1e-7)
        gumbel = -jnp.log(-jnp.log(u_g))
        chain_arange = jnp.arange(n_chains)

        def _enum_gray(st_start, e_start_rel, b_idx, n_states):
            """Traverse all 2^m binary assignments from st_start in Gray-code order."""
            e_tab = jnp.full((16, n_chains), jnp.inf, dtype=jnp.float32).at[0].set(e_start_rel)
            e_abs0 = jnp.zeros((n_chains,), dtype=jnp.float32) if coord_delta_fn is not None else batch_energy_fn(theta, st_start)

            def gbody(s, carry):
                st_w, e_rel_w, e_abs_w, tab = carry
                bit = _GRAY_FLIP_BIT[s - 1]
                bi = b_idx[bit]
                col_flip = 1.0 - st_w[:, bi]
                if coord_delta_fn is not None:
                    dE = coord_delta_fn(theta, st_w, bi, col_flip)
                    st_next = st_w.at[:, bi].set(col_flip)
                    e_rel_next = e_rel_w + dE
                    e_abs_next = e_abs_w
                else:
                    st_next = st_w.at[:, bi].set(col_flip)
                    e_abs_next = batch_energy_fn(theta, st_next)
                    e_rel_next = e_rel_w + (e_abs_next - e_abs_w)
                tab = tab.at[s].set(e_rel_next)
                return (st_next, e_rel_next, e_abs_next, tab)

            _, _, _, tab_out = lax.fori_loop(
                1, n_states, gbody, (st_start, e_start_rel, e_abs0, e_tab)
            )
            return tab_out

        def body(k, carry):
            st, e_cur = carry
            ci = cb_cont[k]
            m = cb_info[k, 0]
            b_idx = cb_info[k, 1:5]
            n_states = jnp.left_shift(1, m)

            c_cur = st[:, ci]
            c_loc = _reflect_1d(c_cur + coord_scales[ci] * z_loc[k])
            c_prop = jnp.where(is_glob[k], u_glob[k], c_loc)

            if coord_delta_fn is not None:
                dE_c = coord_delta_fn(theta, st, ci, c_prop)
                st_p0 = st.at[:, ci].set(c_prop)
            else:
                st_p0 = st.at[:, ci].set(c_prop)
                dE_c = batch_energy_fn(theta, st_p0) - e_cur

            e_cur_tab = _enum_gray(st, jnp.zeros((n_chains,), dtype=jnp.float32), b_idx, n_states)
            e_prop_tab = _enum_gray(st_p0, dE_c, b_idx, n_states)

            neg_cur = jnp.where(jnp.isfinite(e_cur_tab), -e_cur_tab, -jnp.inf)
            neg_prop = jnp.where(jnp.isfinite(e_prop_tab), -e_prop_tab, -jnp.inf)
            log_z_cur = jax.scipy.special.logsumexp(neg_cur, axis=0)
            log_z_prop = jax.scipy.special.logsumexp(neg_prop, axis=0)

            log_a = log_z_prop - log_z_cur
            log_a = jnp.where(jnp.isfinite(log_a), log_a, -jnp.inf)
            acc = jnp.log(u_acc[k]) < log_a

            s_star = jnp.argmax(neg_prop + gumbel[k], axis=0)
            mask_star = _GRAY_MASK[s_star]
            st_prop = st_p0
            for j in range(_MAX_CLUSTER_BINS):
                bj = b_idx[j]
                do_flip = (j < m) & (((mask_star >> j) & 1) == 1)
                st_prop = st_prop.at[:, bj].set(
                    jnp.where(do_flip, 1.0 - st_prop[:, bj], st_prop[:, bj])
                )
            e_star = e_prop_tab[s_star, chain_arange]
            e_prop_new = jnp.where(jnp.isfinite(e_star), e_cur + e_star, e_cur)
            acc = acc & jnp.isfinite(e_star)
            return jnp.where(acc[:, None], st_prop, st), jnp.where(acc, e_prop_new, e_cur)

        return lax.fori_loop(0, n_active, body, (states, cur_E))

    return sweep


def _build_bb_flip_fn(
    batch_energy_fn: Callable,
    coord_delta_fn: Optional[Callable],
    max_bb: int,
) -> Callable:
    """Exact single-chain simultaneous flip ``(b1, b2) -> (1 - b1, 1 - b2)``."""
    @jax.jit
    def sweep(theta, states, cur_E, rng_key, pairs_idx, n_active):
        n_chains = states.shape[0]
        u_all = jax.random.uniform(rng_key, (max_bb, n_chains), minval=1e-30, dtype=jnp.float32)

        def body(i, carry):
            st, e_cur = carry
            b1, b2 = pairs_idx[i, 0], pairs_idx[i, 1]
            c1_new = 1.0 - st[:, b1]
            c2_new = 1.0 - st[:, b2]
            if coord_delta_fn is not None:
                dE1 = coord_delta_fn(theta, st, b1, c1_new)
                st1 = st.at[:, b1].set(c1_new)
                dE2 = coord_delta_fn(theta, st1, b2, c2_new)
                st_prop = st1.at[:, b2].set(c2_new)
                dE = dE1 + dE2
                e_prop = e_cur + dE
                delta = -dE
            else:
                st_prop = st.at[:, b1].set(c1_new).at[:, b2].set(c2_new)
                e_prop = batch_energy_fn(theta, st_prop)
                delta = e_cur - e_prop
            log_a = jnp.where(jnp.isfinite(delta), delta, -jnp.inf)
            acc = jnp.log(u_all[i]) < log_a
            return jnp.where(acc[:, None], st_prop, st), jnp.where(acc, e_prop, e_cur)

        return lax.fori_loop(0, n_active, body, (states, cur_E))

    return sweep


def _build_de_xor_half_fn(
    batch_energy_fn: Callable,
    bin_mask: jnp.ndarray,
    cont_mask: jnp.ndarray,
    n_cont: int,
) -> Callable:
    """Split-ensemble Differential Evolution + binary XOR half-update.

    Swapping partner indices ``(j, k) <-> (k, j)`` is the exact group inverse
    on ``{0, 1}^{D_b} x [0, 1)^{D_c}``, preserving exact detailed balance.
    """
    gamma_opt = float(2.38 / np.sqrt(2.0 * max(n_cont, 1)))
    b_mask = bin_mask[None, :]
    c_mask = cont_mask[None, :]

    @jax.jit
    def update_half(
        theta: jnp.ndarray,
        target: jnp.ndarray,
        e_target: jnp.ndarray,
        ref: jnp.ndarray,
        rng_key: jnp.ndarray,
        p_hop: jnp.ndarray,
    ):
        half = target.shape[0]
        k1, k2, k3, k4, k5 = jax.random.split(rng_key, 5)
        j = jax.random.randint(k1, (half,), 0, half)
        off = jax.random.randint(k2, (half,), 1, half)
        k = (j + off) % half

        diff = ref[j] - ref[k]
        is_hop = jax.random.uniform(k3, (half, 1)) < p_hop
        gamma_loc = gamma_opt * jax.random.uniform(k4, (half, 1), minval=0.5, maxval=1.0)
        g_step = jnp.where(is_hop, 1.0, gamma_loc)

        b_xor = jnp.abs(target - jnp.abs(diff))
        b_prop = jnp.where(is_hop, b_xor, target)
        c_prop = jnp.mod(target + g_step * diff, 1.0)
        prop = b_mask * b_prop + c_mask * c_prop

        e_prop = batch_energy_fn(theta, prop)
        delta = e_target - e_prop
        log_alpha = jnp.where(jnp.isfinite(delta), delta, -jnp.inf)
        acc = jnp.log(jax.random.uniform(k5, (half,), minval=1e-30)) < log_alpha
        new_target = jnp.where(acc[:, None], prop, target)
        new_e = jnp.where(acc, e_prop, e_target)
        return new_target, new_e, jnp.mean(acc.astype(jnp.float32))

    return update_half


def _run_de_xor(
    de_half_fn: Callable,
    theta: jnp.ndarray,
    states: jnp.ndarray,
    cur_E: jnp.ndarray,
    rng_key: jnp.ndarray,
    p_hop: float,
) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """Run one full split-ensemble DE-XOR sweep (A from B, then B from A)."""
    n_chains = states.shape[0]
    half = n_chains // 2
    if half < 2:
        return states, cur_E
    ka, kb = jax.random.split(rng_key)
    st_a, st_b = states[:half], states[half:2 * half]
    e_a, e_b = cur_E[:half], cur_E[half:2 * half]
    p_h = jnp.float32(p_hop)
    st_a, e_a, _ = de_half_fn(theta, st_a, e_a, st_b, ka, p_h)
    st_b, e_b, _ = de_half_fn(theta, st_b, e_b, st_a, kb, p_h)
    if 2 * half == n_chains:
        return jnp.concatenate([st_a, st_b], axis=0), jnp.concatenate([e_a, e_b], axis=0)
    return (
        states.at[:half].set(st_a).at[half:2 * half].set(st_b),
        cur_E.at[:half].set(e_a).at[half:2 * half].set(e_b),
    )


def make_mixed_kernel(
    energy_fn: Callable,
    is_binary: Sequence[bool],
    *,
    init_coord_scale: float = 0.25,
    p_global_coord: float = 0.2,
    max_coords_per_step: Optional[int] = None,
    target_accept_rate: float = 0.44,
    adapt_rate: float = 0.25,
    coupled_corr_thresh: float = 0.35,
) -> SamplerKernel:
    """Gradient-free mixed binary-continuous EBM :class:`SamplerKernel`.

    Each transition combines:
      1. Random-scan exact conditional discrete Gibbs on binary coordinates
         (kept strictly on ``{0.0, 1.0}``) interleaved with adaptive 1-D
         reflected-Gaussian / global-``Uniform[0, 1]`` MH on continuous coords;
      2. Exact collapsed block-Gibbs MH moves on coupled ``(continuous, <=4
         binaries)`` clusters and exact simultaneous flips on coupled
         ``(binary, binary)`` pairs (learned during adaptation and strictly
         frozen when ``adapt=False``);
      3. Split-ensemble Differential Evolution along correlated continuous
         ridges (when continuous dims exist) plus joint binary-XOR mode hops.
    """
    n_vars = len(is_binary)
    is_bin_list = [bool(b) for b in is_binary]
    bin_list = [i for i, b in enumerate(is_bin_list) if b]
    cont_list = [i for i, b in enumerate(is_bin_list) if not b]
    bin_idx = jnp.array(bin_list, dtype=jnp.int32)
    cont_idx = jnp.array(cont_list, dtype=jnp.int32)
    bin_mask = jnp.array([1.0 if b else 0.0 for b in is_bin_list], dtype=jnp.float32)
    cont_mask = 1.0 - bin_mask
    n_bin, n_cont = len(bin_list), len(cont_list)

    batch_energy_fn = getattr(energy_fn, "_batch_fn", None)
    if batch_energy_fn is None:
        batch_energy_fn = jax.vmap(energy_fn, in_axes=(None, 0))
    coord_delta_fn = getattr(energy_fn, "_coord_delta_fn", None)

    # Full-D coordinate sweeps when sparse O(degree) delta energy is available;
    # otherwise cap at 24 coordinates per sweep for dense energy functions.
    if max_coords_per_step is None:
        n_sweep = n_vars if coord_delta_fn is not None else min(n_vars, 24)
    else:
        n_sweep = min(n_vars, int(max_coords_per_step))

    max_cb = max(8, min(n_cont, 32)) if (n_bin > 0 and n_cont > 0) else 1
    max_bb = max(8, min(n_bin // 2, 48)) if n_bin >= 2 else 1

    @jax.jit
    def eval_E_fn(theta: jnp.ndarray, states: jnp.ndarray):
        e = batch_energy_fn(theta, states)
        return e, jnp.std(e)

    sweep_fn = _build_mixed_coord_sweep_fn(
        batch_energy_fn, coord_delta_fn, is_bin_list,
        p_global=p_global_coord, n_sweep=n_sweep,
    )
    de_half_fn = _build_de_xor_half_fn(batch_energy_fn, bin_mask, cont_mask, n_cont)
    cb_cluster_fn = (
        _build_cb_cluster_fn(batch_energy_fn, coord_delta_fn, max_cb)
        if (n_bin > 0 and n_cont > 0)
        else None
    )
    bb_flip_fn = (
        _build_bb_flip_fn(batch_energy_fn, coord_delta_fn, max_bb)
        if n_bin >= 2
        else None
    )

    default_bc_idx = jnp.zeros((max_cb,), dtype=jnp.int32)
    default_bc_stats = jnp.zeros((max_cb, 1 + _MAX_CLUSTER_BINS), dtype=jnp.int32)
    default_bb_idx = jnp.zeros((max_bb, 2), dtype=jnp.int32)

    def init(n_chains: int, n_vars_arg: int, rng_key: jnp.ndarray) -> MixedBuffer:
        k_init, k_next = jax.random.split(rng_key)
        states = jax.random.uniform(k_init, shape=(n_chains, n_vars_arg), dtype=jnp.float32)
        if n_bin > 0:
            states = states.at[:, bin_idx].set((states[:, bin_idx] > 0.5).astype(jnp.float32))
        cs = jnp.full((n_vars_arg,), init_coord_scale, dtype=jnp.float32)
        ss = float(init_coord_scale) if n_cont > 0 else 0.0
        return MixedBuffer(
            states=states,
            rng_key=k_next,
            step_size=ss,
            coord_scales=cs,
            bc_idx=default_bc_idx,
            bc_stats=default_bc_stats,
            n_bc=0,
            bb_idx=default_bb_idx,
            n_bb=0,
            adapt_step=0,
        )

    def step(
        theta: jnp.ndarray, state: MixedBuffer, n_steps: int, adapt: bool = True,
    ) -> MixedBuffer:
        states = state.states
        rng_key = state.rng_key
        cs = state.coord_scales
        step_size = state.step_size
        bc_idx = state.bc_idx if state.bc_idx is not None else default_bc_idx
        bc_stats = state.bc_stats if state.bc_stats is not None else default_bc_stats
        n_bc = state.n_bc
        bb_idx = state.bb_idx if state.bb_idx is not None else default_bb_idx
        n_bb = state.n_bb
        astep = state.adapt_step

        cur_E, e_std = eval_E_fn(theta, states)
        acc_sum = jnp.zeros((), dtype=jnp.float32)
        lacc_sum = jnp.zeros((n_vars,), dtype=jnp.float32)
        tch_sum = jnp.zeros((n_vars,), dtype=jnp.float32)

        for _ in range(n_steps):
            rng_key, k_sw, k_loc, k_hop, k_cb, k_bb = jax.random.split(rng_key, 6)
            states, cur_E, la, tch, acc = sweep_fn(theta, states, cur_E, k_sw, cs)
            lacc_sum = lacc_sum + la * tch
            tch_sum = tch_sum + tch
            acc_sum = acc_sum + acc
            if cb_cluster_fn is not None and n_bc > 0:
                states, cur_E = cb_cluster_fn(theta, states, cur_E, k_cb, bc_idx, bc_stats, cs, n_bc)
            if bb_flip_fn is not None and n_bb > 0:
                states, cur_E = bb_flip_fn(theta, states, cur_E, k_bb, bb_idx, n_bb)
            if n_cont > 0:
                states, cur_E = _run_de_xor(de_half_fn, theta, states, cur_E, k_loc, 0.0)
            states, cur_E = _run_de_xor(de_half_fn, theta, states, cur_E, k_hop, 1.0)

        avg_acc = float(acc_sum / max(n_steps, 1))
        if adapt and float(e_std) > 1e-7:
            astep += 1
            if n_cont > 0:
                avg_lacc = lacc_sum / jnp.maximum(tch_sum, 1.0)
                factor = jnp.where(
                    tch_sum > 0.0,
                    jnp.exp(adapt_rate * (avg_lacc - target_accept_rate)),
                    1.0,
                )
                cs = jnp.clip(cs * factor, 1e-4, 1.0)
                step_size = float(jnp.mean(cs[cont_idx]))

            if n_bin > 0 and n_vars > 1 and (astep == 15 or astep % 30 == 0):
                cb_cl, bbp = _fit_coupled_structures(
                    np.asarray(states, dtype=np.float64),
                    is_bin_list,
                    thresh=coupled_corr_thresh,
                    max_cb=max_cb,
                    max_bb=max_bb,
                )
                bci = np.zeros((max_cb,), dtype=np.int32)
                bcs = np.zeros((max_cb, 1 + _MAX_CLUSTER_BINS), dtype=np.int32)
                for k_i, (ci, bins) in enumerate(cb_cl):
                    bci[k_i] = ci
                    bcs[k_i, 0] = len(bins)
                    for j_i, bi in enumerate(bins):
                        bcs[k_i, 1 + j_i] = bi
                bbi = np.zeros((max_bb, 2), dtype=jnp.int32)
                for k_i, (b1, b2) in enumerate(bbp):
                    bbi[k_i] = [b1, b2]
                bc_idx, bc_stats, n_bc = jnp.asarray(bci), jnp.asarray(bcs), len(cb_cl)
                bb_idx, n_bb = jnp.asarray(bbi), len(bbp)

        return MixedBuffer(
            states=states,
            rng_key=rng_key,
            step_size=step_size,
            accept_rate=avg_acc,
            coord_scales=cs,
            bc_idx=bc_idx,
            bc_stats=bc_stats,
            n_bc=n_bc,
            bb_idx=bb_idx,
            n_bb=n_bb,
            adapt_step=astep,
        )

    return SamplerKernel(init=init, step=step)
