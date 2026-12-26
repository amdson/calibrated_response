"""Fit an energy model against the flow sampler's constraint grammar.

``maxent_smm.DistributionBuilder`` compiles estimates into its own
``FeatureSpec`` list and fits them by plain moment matching. That surface is
much narrower than the flow's: no one-sided relations, no synthetic-likelihood
penalties, no per-estimate ``sd``/``n``, no correlations or equations, and
multi-condition conjunctions are silently decomposed.

This module routes the *flow builder's* output into an energy fit instead, so
the elicitation DSL, ``sample_losses.py``'s per-estimate dispatch, and
``_add``'s belief calibration (Fisher-matched pseudo-counts, log-odds slack,
one-sided hinges) all apply unchanged.

**Pluggable samplers.** ``fit_terms`` delegates chain initialization and
transitions to a :class:`~calibrated_response.maxent_smm.mcmc.SamplerKernel`:

* ``sampler="mixed"`` (default): gradient-free mixed discrete-Gibbs + 1-D
  continuous MH + exact single-chain coupled-pair flips + split-ensemble DE-XOR
  (:func:`~calibrated_response.maxent_smm.mixed_mcmc.make_mixed_kernel`),
  keeping binary variables strictly on ``{0, 1}`` with exact hard indicators
  (``st_indicators=True``).
* ``sampler="hmc"``: changing-energy-aware continuous (PT-)HMC with Jarzynski
  SMC reweighting, online diagonal Fisher+variance mass matrix, partial
  momentum refreshment, and adaptive DEO parallel tempering
  (:func:`~calibrated_response.maxent_smm.mcmc.make_hmc_kernel`).
* ``sampler_factory(terms, energy_fn, scales, n_vars) -> SamplerKernel``:
  custom plug-in kernel override.
"""

from __future__ import annotations

import dataclasses
import time
from typing import Callable, Optional, Sequence

import jax
import jax.numpy as jnp
import numpy as np
import optax

from calibrated_response.maxent_sampler.constraint_terms import build_term
from calibrated_response.maxent_smm.fast_terms import compile_fast_terms
from calibrated_response.maxent_smm.mcmc import SamplerKernel, make_hmc_kernel
from calibrated_response.maxent_smm.mixed_mcmc import make_mixed_kernel
from calibrated_response.maxent_smm.term_gradient import stack_terms
from calibrated_response.models.variable import BinaryVariable

# Kinds the flow can fit but an energy backend cannot; see constraint_terms.
_UNSUPPORTED = {"mmd", "onoff"}


# ---------------------------------------------------------------------------
def compile_estimates(variables, estimates, **builder_kw):
    """(variables, estimates) -> (flow builder, terms, skipped).

    Reuses ``maxent_sampler.DistributionBuilder`` purely as a *compiler*: it
    runs the estimate dispatch and belief calibration, and we take its
    ``constraints`` list without ever fitting the flow.
    """
    from calibrated_response.maxent_sampler.distribution_builder import (
        DistributionBuilder as FlowBuilder,
    )
    builder_kw.setdefault("st_indicators", False)   # smooth features for HMC by default
    if builder_kw.get("robust"):
        raise ValueError(
            "robust=True emits 'onoff' gate constraints, whose learnable "
            "credence lives outside the expectation and needs a hybrid "
            "(pathwise in the gate, score-function in theta) estimator that "
            "this driver does not implement")
    b = FlowBuilder(variables, estimates, **builder_kw)

    terms, skipped = [], list(b.skipped)
    for c in b.constraints:
        if c[0] in _UNSUPPORTED:
            skipped.append(f"{c[0]}: not expressible for an energy backend")
            continue
        terms.append(build_term(c))
    return b, terms, skipped


def rescale_terms(terms: Sequence, lower, span) -> list:
    """Compose normalised -> original denormalisation into each term's ``h``."""
    lower = jnp.asarray(lower, jnp.float32)
    span = jnp.asarray(span, jnp.float32)
    return [dataclasses.replace(t, h=(lambda u, _h=t.h: _h(lower + span * u)))
            for t in terms]


def feature_scales(terms: Sequence, n_vars: int, *, n: int = 4096,
                   seed: int = 0, _H: Optional[Callable] = None) -> jnp.ndarray:
    """Per-statistic scale under the uniform base measure, for conditioning."""
    H = _H if _H is not None else stack_terms(terms)[0]
    u = jax.random.uniform(jax.random.PRNGKey(seed), (n, n_vars))
    h0 = H(u)
    sd = jnp.std(h0, axis=0)
    return jnp.where(sd > 1e-6, sd, 1.0)


def build_energy_fn(
    terms: Sequence, scales=None, *, _H: Optional[Callable] = None,
) -> Callable:
    """``E(theta, u) -> scalar`` for one normalised state ``u`` of shape (D,)."""
    H = _H if _H is not None else stack_terms(terms)[0]
    if scales is None:
        def energy_fn(theta, u):
            return jnp.dot(theta, H(u[None, :])[0])

        energy_fn._batch_fn = lambda theta, states: H(states) @ theta
    else:
        scales = jnp.asarray(scales, jnp.float32)

        def energy_fn(theta, u):
            return jnp.dot(theta, H(u[None, :])[0] / scales)

        energy_fn._batch_fn = lambda theta, states: (H(states) / scales) @ theta
    mk_delta = getattr(H, "_make_coord_delta", None)
    if mk_delta is not None:
        energy_fn._coord_delta_fn = mk_delta(scales)
    return energy_fn


def build_feature_basis(
    terms: Sequence,
    n_vars: int,
    scales,
    *,
    n: int = 4096,
    seed: int = 0,
    dedup_corr: float = 0.995,
    qr_tol: float = 1e-4,
    _H: Optional[Callable] = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[list[int]]]:
    """Build a sparse, locally orthogonal, deduplicated linear basis ``M``.

    Returns ``(M, mu0, std0, max0, term_blocks)`` where ``M`` has shape
    ``(K, r)`` with ``r <= K``, such that the reduced basis features::

        B(u) = ((H(u) - mu0) / scales) @ M

    are unit-variance under uniform draws on ``[0, 1]^D``, locally orthogonal
    within each constraint term (eliminating ``c`` / ``v*c`` / ``v^2*c``
    collinearity without dense cross-variable rotations), and deduplicated
    globally (eliminating repeated-feature multiplicity bias across terms).
    ``term_blocks`` groups basis indices belonging to each multi-stat term for
    O(r) live per-term correlation whitening.
    """
    H = _H if _H is not None else stack_terms(terms)[0]
    scales_np = np.asarray(scales, dtype=np.float64)
    u0 = jax.random.uniform(jax.random.PRNGKey(seed), (n, n_vars))
    h0 = np.asarray(H(u0), dtype=np.float64)
    mu0 = h0.mean(axis=0)
    X = (h0 - mu0) / scales_np
    n_draws, n_params = X.shape

    q_cands, m_cands, t_cands = [], [], []
    off = 0
    for ti, t in enumerate(terms):
        j_dim = t.n_stats
        if t.kind.startswith("cond_") and j_dim >= 2:
            order = [1, 0] + list(range(2, j_dim))
        elif t.kind in ("corr", "corr_ineq") and j_dim == 5:
            order = [0, 1, 3, 4, 2]
        else:
            order = list(range(j_dim))

        local_q, local_m = [], []
        for idx in order:
            col = off + idx
            v = X[:, col].copy()
            m_vec = np.zeros(n_params, dtype=np.float64)
            m_vec[col] = 1.0
            for q_prev, m_prev in zip(local_q, local_m):
                proj = float(np.dot(q_prev, v)) / n_draws
                v = v - proj * q_prev
                m_vec = m_vec - proj * m_prev
            sd = float(np.sqrt(np.mean(v * v)))
            if sd > qr_tol:
                v /= sd
                m_vec /= sd
                local_q.append(v)
                local_m.append(m_vec)
        q_cands.extend(local_q)
        m_cands.extend(local_m)
        t_cands.extend([ti] * len(local_q))
        off += j_dim

    kept_q, kept_m, kept_t = [], [], []
    for qv, mv, ti in zip(q_cands, m_cands, t_cands):
        if kept_q:
            corrs = np.abs((np.column_stack(kept_q).T @ qv) / n_draws)
            if float(np.max(corrs)) > dedup_corr:
                continue
        kept_q.append(qv)
        kept_m.append(mv)
        kept_t.append(ti)

    if not kept_m:
        M = np.eye(n_params, dtype=np.float64)
        B0 = X
        term_blocks = []
    else:
        M = np.column_stack(kept_m)
        B0 = np.column_stack(kept_q)
        by_term: dict[int, list[int]] = {}
        for col_i, ti in enumerate(kept_t):
            by_term.setdefault(ti, []).append(col_i)
        term_blocks = [blk for blk in by_term.values() if len(blk) >= 2]

    std0 = np.maximum(np.std(B0, axis=0), 1e-6)
    max0 = np.maximum(np.quantile(np.abs(B0), 0.995, axis=0), 1e-6)
    return M, mu0, std0, max0, term_blocks


# ---------------------------------------------------------------------------
def fit_terms(
    variables,
    estimates,
    *,
    steps: int = 400,
    n_chains: int = 1024,
    mcmc_steps: int = 3,
    lr=0.05,
    lr_decay: bool = True,
    grad_clip: float = 5.0,
    hmc_step_size: float = 0.02,
    hmc_leapfrog: int = 8,
    warmup: int = 50,
    entropy_reg: float = 1.0,
    b1: float = 0.0,
    b2: float = 0.95,
    max_delta_e: float = 0.5,
    min_accept: float = 0.15,
    sampler: str = "mixed",
    pool_sweeps: bool = True,
    seed: int = 0,
    verbose: bool = False,
    track_theta: bool = False,
    sampler_factory: Optional[Callable[..., SamplerKernel]] = None,
    **builder_kw,
):
    """Fit an energy model to elicited estimates via the flow's grammar.

    Returns ``(theta, info)``.  ``info`` carries the fitted ``terms``, the
    ``energy_fn``, the final chain ``states``, a ``sample`` callable returning
    ORIGINAL-unit draws (with adaptation frozen after warmup), a per-iteration
    ``history``, and ``conditional_n_eff``.

    ``sampler`` chooses the built-in :class:`SamplerKernel` when
    ``sampler_factory`` is None:
      * ``"mixed"`` (default): gradient-free binary Gibbs + continuous coord-MH
        + exact coupled-pair flips + DE-XOR (defaults ``st_indicators=True``).
      * ``"hmc"``: changing-energy-aware PT-HMC with Jarzynski SMC, online
        diagonal mass matrix, and PMR (uses smooth indicators ``st_indicators=False``).
    """
    use_mixed = (sampler_factory is None and sampler == "mixed")
    if use_mixed:
        builder_kw.setdefault("st_indicators", True)

    b, terms, skipped = compile_estimates(variables, estimates, **builder_kw)
    if not terms:
        raise ValueError(f"no fittable constraints; skipped={skipped}")

    lower = np.asarray(b.model.lower, np.float32)
    span = np.asarray(b.model.span, np.float32)
    n_vars = len(lower)
    is_binary = [isinstance(v, BinaryVariable) for v in variables]

    tn = rescale_terms(terms, lower, span)
    H, Phi = compile_fast_terms(b.constraints, tn, lower, span, n_vars)
    scales = feature_scales(tn, n_vars, seed=seed, _H=H)
    scales_np = np.asarray(scales, dtype=np.float64)
    scales_j = jnp.asarray(scales, jnp.float32)
    energy_fn = build_energy_fn(tn, scales_j, _H=H)
    n_params = sum(t.n_stats for t in tn)

    M, mu0, std0, max0, term_blocks = build_feature_basis(
        tn, n_vars, scales_np, seed=seed, _H=H,
    )
    M_j = jnp.asarray(M, jnp.float32)
    mu0_j = jnp.asarray(mu0, jnp.float32)
    r_dim = M.shape[1]

    if sampler_factory is not None:
        kernel = sampler_factory(tn, energy_fn, scales, n_vars)
    elif sampler == "mixed":
        kernel = make_mixed_kernel(energy_fn, is_binary)
    elif sampler == "hmc":
        kernel = make_hmc_kernel(
            energy_fn, step_size=hmc_step_size, num_leapfrog=hmc_leapfrog,
        )
    else:
        raise ValueError(f"unknown sampler {sampler!r}; expected 'mixed' or 'hmc'")

    state = kernel.init(n_chains, n_vars, jax.random.PRNGKey(seed))

    # Single-pass exact linear-family gradient, entropy gradient, basis & penalty:
    # avoids redundant XLA compilations and reverse-mode AD through H(states).
    phi_vg = jax.value_and_grad(lambda mm, n_eff: Phi(mm, n_eff))
    ent_w = jnp.float32(entropy_reg) if entropy_reg else None

    @jax.jit
    def eval_batch_unweighted(theta_cur, states_cur):
        h = H(states_cur)
        n = states_cur.shape[0]
        m = jnp.mean(h, axis=0)
        pen, g_m = phi_vg(m, n)
        hs = h / scales_j
        hs_c = hs - jnp.mean(hs, axis=0, keepdims=True)
        s = (h - m) @ g_m
        if ent_w is not None:
            e = hs @ theta_cur
            s = s - ent_w * (e - jnp.mean(e))
        g_th = -jnp.einsum("i,ij->j", s, hs_c) / n
        g_z = M_j.T @ g_th
        B = ((h - mu0_j) / scales_j) @ M_j
        return g_z, B, pen

    @jax.jit
    def eval_batch_weighted(theta_cur, states_cur, lw):
        h = H(states_cur)
        w = jax.nn.softmax(lw)
        m = jnp.einsum("i,ij->j", w, h)
        n_eff = 1.0 / jnp.sum(w ** 2)
        pen, g_m = phi_vg(m, n_eff)
        hs = h / scales_j
        hs_c = hs - jnp.einsum("i,ij->j", w, hs)[None, :]
        s = (h - m) @ g_m
        if ent_w is not None:
            e = hs @ theta_cur
            s = s - ent_w * (e - jnp.dot(w, e))
        g_th = -jnp.einsum("i,i,ij->j", w, s, hs_c)
        g_z = M_j.T @ g_th
        B = ((h - mu0_j) / scales_j) @ M_j
        return g_z, B, pen

    penalty_fn = jax.jit(lambda st: Phi(jnp.mean(H(st), axis=0), st.shape[0]))

    z = jnp.zeros(r_dim, jnp.float32)
    theta = jnp.zeros(n_params, jnp.float32)
    if callable(lr):
        lr_schedule = lr
    elif lr_decay:
        lr_schedule = optax.cosine_decay_schedule(float(lr), max(steps, 1))
    else:
        lr_schedule = optax.constant_schedule(float(lr))
    opt = optax.adam(lr_schedule, b1=b1, b2=b2)
    opt_state = opt.init(z)

    # Uniform init is already stationary at theta=0; never adapt step_size
    # under zero energy (accept_rate=1 would inflate step_size by ~12x).
    if sampler_factory is not None and warmup > 0:
        for _ in range(warmup):
            state = kernel.step(theta, state, 1, False)

    history = {
        "iteration": [],
        "penalty": [],
        "accept_rate": [],
        "step_size": [],
        "lr": [],
        "grad_norm": [],
        "update_norm": [],
        "theta_norm": [],
        "runtime_sec": [],
    }
    if track_theta:
        history["theta_unscaled"] = []

    is_hmc_like = (sampler == "hmc" and sampler_factory is None)
    do_pool = bool(pool_sweeps and mcmc_steps > 1 and not is_hmc_like)
    scale_track = np.ones(r_dim, dtype=np.float64)
    corr_emas = [np.eye(len(blk), dtype=np.float64) for blk in term_blocks]
    max_grad_norm = float(grad_clip) * float(np.sqrt(r_dim))
    prev_unscaled = np.zeros(n_params, dtype=np.float64)

    for it in range(1, steps + 1):
        t0 = time.time()
        if do_pool:
            # Pool all mcmc_steps sweeps at fixed theta (~3x n_eff for conditional
            # ratios & covariance without any stale-theta bias).
            pooled = []
            for _ in range(mcmc_steps):
                state = kernel.step(theta, state, 1, True)
                pooled.append(state.states)
            batch_states = jnp.concatenate(pooled, axis=0)
            log_w = None
        else:
            state = kernel.step(theta, state, mcmc_steps, True)
            batch_states = state.states
            log_w = getattr(state, "log_w", None)

        lr_val = float(lr_schedule(it - 1))

        # Low-acceptance thaw guard for continuous step-size HMC
        if is_hmc_like and min_accept > 0.0 and state.accept_rate < min_accept:
            state = kernel.step(theta, state, mcmc_steps, True)
            cur_unscaled = np.asarray(theta, dtype=np.float64) / scales_np
            pen_val = float(penalty_fn(state.states))
            history["iteration"].append(it)
            history["penalty"].append(pen_val)
            history["accept_rate"].append(float(state.accept_rate))
            history["step_size"].append(float(state.step_size))
            history["lr"].append(lr_val)
            history["grad_norm"].append(0.0)
            history["update_norm"].append(0.0)
            history["theta_norm"].append(float(np.linalg.norm(cur_unscaled)))
            history["runtime_sec"].append(time.time() - t0)
            if track_theta:
                history["theta_unscaled"].append(cur_unscaled.copy())
            continue

        if log_w is None:
            g_z_j, B_j, pen_j = eval_batch_unweighted(theta, batch_states)
        else:
            g_z_j, B_j, pen_j = eval_batch_weighted(theta, batch_states, log_w)
        g_z = np.asarray(g_z_j, dtype=np.float64)
        pen_val = float(pen_j)

        # Support-contraction diagonal metric: accelerate coordinates whose
        # ENTIRE support (both std and max deviation) genuinely contracted
        # relative to uniform (e.g. tight equations r^2), while keeping rare
        # binaries/tails at unit scale (1.0) so they never destabilize.
        B = np.asarray(B_j, dtype=np.float64)
        if log_w is not None:
            lw_np = np.asarray(log_w, dtype=np.float64)
            lw_np -= lw_np.max()
            w_np = np.exp(lw_np)
            w_np /= w_np.sum()
            Bc = B - (w_np @ B)[None, :]
            std_b = np.sqrt(np.maximum(w_np @ (Bc ** 2), 0.0))
        else:
            w_np = None
            Bc = B - B.mean(axis=0, keepdims=True)
            std_b = np.std(Bc, axis=0)

        std_r = std_b / std0
        max_r = np.max(np.abs(Bc), axis=0) / max0
        ratio = np.where(std_r > 1e-6, np.minimum(np.maximum(std_r, max_r), 1.0), 1.0)
        scale_track = 0.8 * scale_track + 0.2 * ratio
        inv_scale = np.minimum(1.0 / np.maximum(scale_track, 1e-3), 1000.0)

        g_s = g_z * inv_scale

        # O(r) per-term live correlation whitening (<=5x5 symmetric blocks):
        # dynamically re-orthogonalizes moving curved valleys like [val*c, val^2*c]
        # while strictly guaranteeing descent g^T(-dz) > 0 and zero cross-term noise.
        W_blocks: list[tuple[list[int], np.ndarray]] = []
        g_w = g_s.copy()
        for bi, blk in enumerate(term_blocks):
            sub = Bc[:, blk]
            sd = std_b[blk]
            if np.any(sd < 1e-6):
                continue
            sn = sub / sd[None, :]
            R_cur = ((sn * w_np[:, None]).T @ sn) if w_np is not None else ((sn.T @ sn) / sn.shape[0])
            R_ema = 0.8 * corr_emas[bi] + 0.2 * (0.5 * (R_cur + R_cur.T))
            corr_emas[bi] = R_ema
            R_reg = 0.85 * R_ema + 0.15 * np.eye(len(blk))
            ev, vec = np.linalg.eigh(R_reg)
            inv_sq = 1.0 / np.sqrt(np.maximum(ev, 0.05))
            W_t = (vec * inv_sq[None, :]) @ vec.T
            W_blocks.append((blk, W_t))
            g_w[blk] = W_t @ g_s[blk]

        gnorm = float(np.linalg.norm(g_w))
        if gnorm > max_grad_norm:
            g_w = g_w * (max_grad_norm / gnorm)

        updates, opt_state = opt.update(jnp.asarray(g_w, jnp.float32), opt_state, z)
        u_w = np.asarray(updates, dtype=np.float64)
        u_s = u_w.copy()
        for blk, W_t in W_blocks:
            u_s[blk] = W_t @ u_w[blk]
        dz = u_s * inv_scale

        if max_delta_e > 0.0:
            dE = Bc @ dz
            dE_rms = float(np.sqrt(np.maximum(w_np @ (dE ** 2), 0.0))) if w_np is not None else float(np.std(dE))
            # Scale global RMS trust cap by sqrt(D / 10) for local single-site
            # samplers (mixed) so independent sectors aren't throttled by 1/sqrt(D),
            # while keeping HMC's global Jarzynski SMC cap fixed at max_delta_e
            # so global importance-weight ESS stays healthy at high D.
            eff_cap = (
                max_delta_e
                if is_hmc_like
                else max_delta_e * float(np.sqrt(max(n_vars / 10.0, 1.0)))
            )
            if dE_rms > eff_cap:
                dz = dz * (eff_cap / dE_rms)
        z = optax.apply_updates(z, jnp.asarray(dz, jnp.float32))
        theta = M_j @ z

        cur_unscaled = np.asarray(theta, dtype=np.float64) / scales_np
        upd_norm = float(np.linalg.norm(cur_unscaled - prev_unscaled))
        prev_unscaled = cur_unscaled

        history["iteration"].append(it)
        history["penalty"].append(pen_val)
        history["accept_rate"].append(float(state.accept_rate))
        history["step_size"].append(float(state.step_size))
        history["lr"].append(lr_val)
        history["grad_norm"].append(gnorm)
        history["update_norm"].append(upd_norm)
        history["theta_norm"].append(float(np.linalg.norm(cur_unscaled)))
        history["runtime_sec"].append(time.time() - t0)
        if track_theta:
            history["theta_unscaled"].append(cur_unscaled.copy())

        if verbose and it % 50 == 0:
            print(
                f"[fit_terms] iter {it:4d}  penalty={pen_val:.6f}  "
                f"accept={state.accept_rate:.3f}  ss={state.step_size:.4f}  "
                f"lr={lr_val:.4f}  |g|={gnorm:.4f}"
            )

    def sample(n: int, *, n_warmup: int = 200, thin: int = 3, seed: int = seed + 1):
        """Draw ``n`` samples in ORIGINAL units from the fitted energy.

        Adaptation runs during ``n_warmup`` and is frozen during draw
        collection so samples come from a stationary kernel.
        """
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

    final_m = np.asarray(jnp.mean(H(state.states), axis=0))
    n_eff, off = [], 0
    for t in tn:
        if t.kind.startswith("cond_"):
            n_eff.append({"kind": t.kind,
                          "p_cond": float(final_m[off + 1]),
                          "n_eff": float(n_chains * final_m[off + 1])})
        off += t.n_stats

    info = {
        "terms": tn,
        "conditional_n_eff": n_eff,
        "energy_fn": energy_fn,
        "states": np.asarray(state.states),
        "sample": sample,
        "history": history,
        "skipped": skipped,
        "n_params": n_params,
        "basis_rank": r_dim,
        "builder": b,
        "kinds": [t.kind for t in tn],
        "feature_scales": np.asarray(scales),
        "theta_unscaled": np.asarray(theta, dtype=np.float64) / scales_np,
        "entropy_reg": float(entropy_reg),
        "sampler": sampler if sampler_factory is None else "custom",
    }
    return theta, info


# ---------------------------------------------------------------------------
def constraint_report(info: dict, n_samples: int = 50_000, seed: int = 0):
    """Per-estimate fit check for a :func:`fit_terms` result."""
    from calibrated_response.maxent_sampler.distribution_builder import (
        evaluate_report_rows,
    )
    x = info["sample"](n_samples, seed=seed)
    return evaluate_report_rows(info["builder"]._report_rows, x)
