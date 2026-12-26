"""JIT-compiled changing-energy-aware Hamiltonian Monte Carlo (HMC).

All chains live in a continuous ``[0, 1]^D`` state space with reflective
boundaries (position reflection paired with momentum negation).

Energy and gradient functions take ``(theta, u)`` so JAX traces them once and
reuses the compiled XLA kernels as ``theta`` evolves during training.

Key changing-energy-aware upgrades over vanilla persistent HMC:

1. **Flat-energy guard + smooth proportional step-size adaptation**:
   skips adaptation when ``grad_u E == 0`` (preventing zero-energy warmup
   blowup) and adapts ``log(step_size)`` smoothly proportionally to
   ``accept_rate - target_accept_rate``.
2. **Online diagonal mass matrix** (``inv_mass_sqrt``): adapts per-dimension
   scaling from EMA of gradient second moment (Fisher curvature) plus
   empirical inverse variance, decoupling stiff walls from smooth variables.
   Strictly frozen during draw collection (``adapt=False``).
3. **Jarzynski / SMC reweighting + ESS-triggered systematic resampling**:
   tracks exact incremental log-weights ``-(E_new - E_old)`` across ``theta``
   (or annealing ``gamma``) updates, tempers weights if ``ESS/C < ess_floor``
   to prevent rare-slice collapse, and systematically resamples with fresh
   momentum when ``ESS/C < ess_thresh``.
4. **Partial momentum refreshment (PMR) + step-size jittering**:
   retains momentum ``z' = alpha * z + sqrt(1 - alpha^2) * eps`` with momentum
   flip on rejection (exact invariance) and uniform step-size jitter to break
   harmonic resonances.
5. **Lightweight adaptive DEO parallel tempering** (optional, ``n_rungs >= 2``):
   splits leapfrog steps across ``R`` temperature rungs with Deterministic
   Even-Odd swaps and online temperature-ladder adaptation (frozen during
   ``adapt=False``), breaking coupled multi-variable energy barriers at
   matched leapfrog budget.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Optional, Sequence, Tuple

import jax
import jax.numpy as jnp
from jax import lax
import numpy as np

from calibrated_response.maxent_large.variable_spec import VariableSpec


# ---------------------------------------------------------------------------
# Config & plug-in sampler contract
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class HMCConfig:
    """Configuration for the changing-energy-aware HMC kernel."""
    step_size: float = 0.02
    num_leapfrog_steps: int = 8
    target_accept_rate: float = 0.65
    adapt_step_size: bool = True
    adapt_rate: float = 0.5           # smooth proportional log-step gain
    adapt_mass: bool = True           # online diagonal mass matrix
    mass_ema: float = 0.1
    mass_clip: float = 5.0
    smc_ess_thresh: float = 0.75      # ESS/C threshold for SMC resampling (0 disables)
    smc_ess_floor: float = 0.25       # tempering floor protecting rare slices
    pmr_alpha: float = 0.5            # partial momentum refreshment in [0, 1)
    step_jitter: float = 0.2          # uniform step-size jitter fraction
    n_rungs: int = 1                  # parallel tempering rungs (1 disables PT)
    target_swap_rate: float = 0.35
    init_beta_ratio: float = 0.45
    anneal_steps: int = 50            # annealed SMC steps in sample() warmup


@dataclass(frozen=True)
class SamplerKernel:
    """Minimal plug-in MCMC sampler contract on ``[0, 1]^D``.

    A kernel owns chain initialization and transitions:
      * ``init(n_chains, n_vars, rng_key) -> state``
      * ``step(theta, state, n_steps, adapt=True) -> state``
      * ``warmup(theta, state, n_warmup) -> state`` (optional; defaults to
        running ``step(..., 1, True)`` ``n_warmup`` times)

    ``state`` must expose ``.states`` (shape ``(C, D)`` in ``[0, 1]^D``),
    ``.accept_rate`` (float), and ``.step_size`` (float; ``0.0`` or ``nan``
    for step-size-free samplers).  If ``state`` also exposes ``.log_w``
    (shape ``(C,)``), ``fit_terms`` uses importance-weighted gradients.
    """
    init: Callable[[int, int, jnp.ndarray], Any]
    step: Callable[[jnp.ndarray, Any, int, bool], Any]
    warmup: Optional[Callable[[jnp.ndarray, Any, int], Any]] = None


# ---------------------------------------------------------------------------
# Boundary & shared SMC helpers
# ---------------------------------------------------------------------------

def _reflect_with_momentum(
    q: jnp.ndarray, p: jnp.ndarray,
) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """Reflect position into [0, 1] **and** negate momentum for reflected dims."""
    q = jnp.mod(q, 2.0)
    reflected = q > 1.0
    q = jnp.where(reflected, 2.0 - q, q)
    p = jnp.where(reflected, -p, p)
    return q, p


def _ess_ratio(log_w: jnp.ndarray) -> jnp.ndarray:
    """Normalized effective sample size ``ESS(w) / C`` in ``[1/C, 1]``."""
    lw = log_w - jnp.max(log_w)
    ls1 = jax.scipy.special.logsumexp(lw)
    ls2 = jax.scipy.special.logsumexp(2.0 * lw)
    return jnp.exp(2.0 * ls1 - ls2) / log_w.shape[0]


def _temper_log_w(log_w: jnp.ndarray, ess_floor: float) -> jnp.ndarray:
    """Temper ``log_w -> alpha * log_w`` if ``ESS/C < ess_floor``."""
    def _bisect(lw):
        def body(_, bounds):
            lo, hi = bounds
            mid = 0.5 * (lo + hi)
            ok = _ess_ratio(mid * lw) >= ess_floor
            return jnp.where(ok, mid, lo), jnp.where(ok, hi, mid)
        lo, _ = lax.fori_loop(0, 10, body, (jnp.float32(0.0), jnp.float32(1.0)))
        return lo * lw

    return lax.cond(_ess_ratio(log_w) >= ess_floor, lambda lw: lw, _bisect, log_w)


def _systematic_resample(log_w: jnp.ndarray, rng_key: jnp.ndarray) -> jnp.ndarray:
    """Low-variance systematic resampling indices of shape ``(C,)``."""
    c = log_w.shape[0]
    w = jax.nn.softmax(log_w)
    cdf = jnp.cumsum(w)
    cdf = cdf / cdf[-1]
    u0 = jax.random.uniform(rng_key, shape=())
    pos = (u0 + jnp.arange(c, dtype=jnp.float32)) / c
    return jnp.clip(jnp.searchsorted(cdf, pos), 0, c - 1)


# ---------------------------------------------------------------------------
# Preconditioned leapfrog & single-chain HMC transition
# ---------------------------------------------------------------------------

def _leapfrog(
    grad_energy_fn: Callable[[jnp.ndarray, jnp.ndarray], jnp.ndarray],
    theta: jnp.ndarray,
    q: jnp.ndarray,
    z: jnp.ndarray,
    g0: jnp.ndarray,
    step_size: jnp.ndarray,
    inv_mass_sqrt: jnp.ndarray,
    beta: jnp.ndarray,
    num_steps: int,
) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """Symplectic leapfrog in whitened momentum ``z ~ N(0, I)`` with reflection."""
    eps = step_size
    s = inv_mass_sqrt

    z = z - 0.5 * eps * (s * (beta * g0))
    q = q + eps * (s * z)
    q, z = _reflect_with_momentum(q, z)

    def _inner_step(_, carry):
        qc, zc = carry
        gc = beta * grad_energy_fn(theta, qc)
        zc = zc - eps * (s * gc)
        qc = qc + eps * (s * zc)
        qc, zc = _reflect_with_momentum(qc, zc)
        return qc, zc

    q, z = lax.fori_loop(0, num_steps - 1, _inner_step, (q, z))
    return q, z


def _swap_pair(
    all_st: jnp.ndarray,
    all_m: jnp.ndarray,
    all_e: jnp.ndarray,
    betas_eff: jnp.ndarray,
    r_lo: int,
    r_hi: int,
    rng_key: jnp.ndarray,
):
    """Exact Metropolis-Hastings swap between adjacent PT rungs."""
    db = betas_eff[r_lo] - betas_eff[r_hi]
    log_a = db * (all_e[r_lo] - all_e[r_hi])
    log_a = jnp.where(jnp.isfinite(log_a), log_a, -jnp.inf)
    acc = jnp.log(jax.random.uniform(rng_key, shape=log_a.shape)) < log_a
    acc_2d = acc[:, None]

    q_lo = jnp.where(acc_2d, all_st[r_hi], all_st[r_lo])
    q_hi = jnp.where(acc_2d, all_st[r_lo], all_st[r_hi])
    m_lo = jnp.where(acc_2d, all_m[r_hi], all_m[r_lo])
    m_hi = jnp.where(acc_2d, all_m[r_lo], all_m[r_hi])
    e_lo = jnp.where(acc, all_e[r_hi], all_e[r_lo])
    e_hi = jnp.where(acc, all_e[r_lo], all_e[r_hi])

    all_st = all_st.at[r_lo].set(q_lo).at[r_hi].set(q_hi)
    all_m = all_m.at[r_lo].set(m_lo).at[r_hi].set(m_hi)
    all_e = all_e.at[r_lo].set(e_lo).at[r_hi].set(e_hi)
    return all_st, all_m, all_e, jnp.mean(acc.astype(jnp.float32))


# ---------------------------------------------------------------------------
# Compiled multi-step HMC / PT-HMC + SMC step bundle
# ---------------------------------------------------------------------------

def build_hmc_step_fn(
    energy_fn: Callable,
    grad_energy_fn: Optional[Callable] = None,
    num_leapfrog: int = 8,
    *,
    n_rungs: int = 1,
    pmr_alpha: float = 0.5,
    step_jitter: float = 0.2,
    smc_ess_thresh: float = 0.75,
    smc_ess_floor: float = 0.25,
) -> Callable:
    """Build a JIT-compiled multi-step HMC / DEO-PT-HMC kernel.

    Returns a callable ``step_fn`` (which also exposes ``._multi_step``,
    ``._smc_reweight``, and ``._n_rungs`` for ``advance_buffer``).  When
    called directly as ``step_fn(theta, states, rng_key, step_size)`` (legacy
    signature), runs one single-rung transition and returns ``(states, acc)``.
    """
    R = max(int(n_rungs), 1)
    L = max(int(num_leapfrog), 1)
    if grad_energy_fn is None:
        vg_fn = jax.value_and_grad(energy_fn, argnums=1)
        g_fn = jax.grad(energy_fn, argnums=1)
    else:
        g_fn = grad_energy_fn
        vg_fn = lambda th, x: (energy_fn(th, x), grad_energy_fn(th, x))

    def _one_chain(theta, q, z, rng_key, base_eps, scale, beta):
        k_ref, k_jit, k_acc = jax.random.split(rng_key, 3)

        xi = jax.random.normal(k_ref, shape=q.shape)
        if pmr_alpha > 0.0:
            z0 = pmr_alpha * z + jnp.sqrt(1.0 - pmr_alpha ** 2) * xi
        else:
            z0 = xi

        if step_jitter > 0.0:
            eps = base_eps * (1.0 + step_jitter * (2.0 * jax.random.uniform(k_jit) - 1.0))
        else:
            eps = base_eps

        e0_raw, g0_raw = vg_fn(theta, q)
        e0 = beta * e0_raw
        k0 = 0.5 * jnp.sum(z0 ** 2)

        q_cur, z_cur = _leapfrog(g_fn, theta, q, z0, g0_raw, eps, scale, beta, L)
        e1_raw, g1_raw = vg_fn(theta, q_cur)
        e1 = beta * e1_raw
        z_cur = z_cur - 0.5 * eps * (scale * (beta * g1_raw))

        k1 = 0.5 * jnp.sum(z_cur ** 2)
        log_a = (e0 + k0) - (e1 + k1)
        log_a = jnp.where(jnp.isfinite(log_a), log_a, -jnp.inf)
        accepted = jnp.log(jax.random.uniform(k_acc)) < log_a

        q_new = jnp.where(accepted, q_cur, q)
        # Keep forward momentum on accept, negate on reject (exact PMR invariance)
        z_new = jnp.where(accepted, z_cur, -z0)
        e_raw_new = jnp.where(accepted, e1_raw, e0_raw)
        g_raw_new = jnp.where(accepted, g1_raw, g0_raw)
        return q_new, z_new, e_raw_new, g_raw_new, accepted.astype(jnp.float32)

    @jax.jit
    def _multi_step(theta, all_st, all_m, rng_key, step_sizes, scale, betas_eff, n_steps, parity0):
        C = all_st.shape[1]
        D = all_st.shape[2]

        def body(i, carry):
            st, m, _, key, acc_sum, swap_sum, swap_att, g2_sum = carry
            key, k_hmc, k_sw = jax.random.split(key, 3)

            rung_keys = jax.random.split(k_hmc, R * C).reshape(R, C, -1)
            st, m, e_raw, g_raw, acc = jax.vmap(
                lambda q_r, z_r, k_r, eps_r, b_r: jax.vmap(
                    _one_chain, in_axes=(None, 0, 0, 0, None, None, None)
                )(theta, q_r, z_r, k_r, eps_r, scale, b_r),
                in_axes=(0, 0, 0, 0, 0),
            )(st, m, rung_keys, step_sizes, betas_eff)

            g2_cold = jnp.mean((betas_eff[0] * g_raw[0]) ** 2, axis=0)
            acc_per_rung = jnp.mean(acc, axis=1)

            sw_acc = jnp.zeros(max(R - 1, 1), jnp.float32)
            sw_att = jnp.zeros(max(R - 1, 1), jnp.float32)
            if R == 2:
                st, m, e_raw, s0 = _swap_pair(st, m, e_raw, betas_eff, 0, 1, k_sw)
                sw_acc = sw_acc.at[0].set(s0)
                sw_att = sw_att.at[0].set(1.0)
            elif R >= 3:
                par = (parity0 + i) % 2

                def do_parity(start):
                    def fn(args):
                        s_, m_, e_, k_ = args
                        sw = jnp.zeros(R - 1, jnp.float32)
                        at = jnp.zeros(R - 1, jnp.float32)
                        for r in range(start, R - 1, 2):
                            k_, ks = jax.random.split(k_)
                            s_, m_, e_, sa = _swap_pair(s_, m_, e_, betas_eff, r, r + 1, ks)
                            sw = sw.at[r].set(sa)
                            at = at.at[r].set(1.0)
                        return s_, m_, e_, sw, at
                    return fn

                st, m, e_raw, sw_acc, sw_att = lax.cond(
                    par == 0, do_parity(0), do_parity(1), (st, m, e_raw, k_sw)
                )

            return (
                st, m, e_raw, key,
                acc_sum + acc_per_rung, swap_sum + sw_acc, swap_att + sw_att,
                g2_sum + g2_cold,
            )

        init_carry = (
            all_st, all_m, jnp.zeros((R, C), jnp.float32), rng_key,
            jnp.zeros(R, jnp.float32), jnp.zeros(max(R - 1, 1), jnp.float32),
            jnp.zeros(max(R - 1, 1), jnp.float32), jnp.zeros(D, jnp.float32),
        )
        st, m, e_raw, key, acc_sum, swap_sum, swap_att, g2_sum = lax.fori_loop(
            0, n_steps, body, init_carry
        )
        total_e = jnp.einsum("r,rc->c", betas_eff, e_raw)
        denom = jnp.maximum(n_steps, 1)
        return st, m, total_e, key, acc_sum / denom, swap_sum, swap_att, g2_sum / denom

    @jax.jit
    def _smc_reweight(theta, all_st, all_m, log_w, prev_tot_e, betas_eff, rng_key, force_rs):
        e_raw = jax.vmap(
            lambda st_r: jax.vmap(energy_fn, in_axes=(None, 0))(theta, st_r)
        )(all_st)
        curr_tot_e = jnp.einsum("r,rc->c", betas_eff, e_raw)
        delta_e = curr_tot_e - prev_tot_e
        delta_e = jnp.where(jnp.isfinite(delta_e), delta_e, 0.0)
        log_w = log_w - delta_e
        log_w = log_w - jnp.max(log_w)
        ess_r = _ess_ratio(log_w)

        def do_rs(args):
            st, m, lw, key = args
            key, k_rs, k_mom = jax.random.split(key, 3)
            lw_safe = _temper_log_w(lw, smc_ess_floor) if smc_ess_floor > 0.0 else lw
            idx = _systematic_resample(lw_safe, k_rs)
            return st[:, idx, :], jax.random.normal(k_mom, shape=m.shape), jnp.zeros_like(lw), key

        should_rs = jnp.logical_or(
            ess_r < smc_ess_thresh, jnp.logical_and(force_rs, ess_r < 0.999)
        )
        return lax.cond(should_rs, do_rs, lambda a: a, (all_st, all_m, log_w, rng_key))

    @jax.jit
    def _legacy_step(theta, states, rng_key, step_size):
        keys = jax.random.split(rng_key, states.shape[0])
        zeros_m = jnp.zeros_like(states)
        ones_s = jnp.ones(states.shape[1], jnp.float32)
        q_new, _, _, _, acc = jax.vmap(
            _one_chain, in_axes=(None, 0, 0, 0, None, None, None)
        )(theta, states, zeros_m, keys, jnp.float32(step_size), ones_s, jnp.float32(1.0))
        return q_new, acc

    _legacy_step._multi_step = _multi_step
    _legacy_step._smc_reweight = _smc_reweight
    _legacy_step._n_rungs = R
    return _legacy_step


# ---------------------------------------------------------------------------
# Persistent buffer & advance
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class PersistentBuffer:
    """Immutable container for persistent (PT-)HMC chains in ``[0, 1]^D``."""
    states: jnp.ndarray                         # (C, D) cold rung
    rng_key: jnp.ndarray
    step_size: float
    accept_rate: float = 0.0
    all_states: Optional[jnp.ndarray] = None    # (R, C, D)
    all_momentum: Optional[jnp.ndarray] = None  # (R, C, D)
    rung_step_sizes: Optional[jnp.ndarray] = None  # (R,)
    betas: Optional[jnp.ndarray] = None         # (R,)
    inv_mass_sqrt: Optional[jnp.ndarray] = None # (D,)
    grad_sq_ema: Optional[jnp.ndarray] = None   # (D,)
    var_ema: Optional[jnp.ndarray] = None       # (D,)
    log_w: Optional[jnp.ndarray] = None         # (C,)
    prev_total_e: Optional[jnp.ndarray] = None  # (C,)
    swap_parity: int = 0
    swap_rate: float = 0.0

    @staticmethod
    def initialize(
        n_chains: int,
        rng_key: jnp.ndarray,
        step_size: float = 0.02,
        *,
        n_vars: Optional[int] = None,
        var_specs: Optional[Sequence[VariableSpec]] = None,
        n_rungs: int = 1,
        init_beta_ratio: float = 0.45,
        init_energy_zero: bool = True,
    ) -> PersistentBuffer:
        """Create a buffer with uniform ``[0, 1]^D`` initial states."""
        if var_specs is not None:
            n = len(var_specs)
        elif n_vars is not None:
            n = n_vars
        else:
            raise ValueError("Must provide either n_vars or var_specs")
        R = max(int(n_rungs), 1)
        k1, k2, key_next = jax.random.split(rng_key, 3)
        all_st = jax.random.uniform(k1, shape=(R, n_chains, n))
        all_m = jax.random.normal(k2, shape=(R, n_chains, n))
        betas = jnp.array([init_beta_ratio ** r for r in range(R)], jnp.float32)
        ss = jnp.array(
            [min(step_size / np.sqrt(float(betas[r])), 0.25) for r in range(R)],
            jnp.float32,
        )
        return PersistentBuffer(
            states=all_st[0],
            rng_key=key_next,
            step_size=float(step_size),
            all_states=all_st,
            all_momentum=all_m,
            rung_step_sizes=ss,
            betas=betas,
            inv_mass_sqrt=jnp.ones(n, jnp.float32),
            grad_sq_ema=jnp.full(n, 12.0, jnp.float32),
            var_ema=jnp.full(n, 1.0 / 12.0, jnp.float32),
            log_w=jnp.zeros(n_chains, jnp.float32),
            prev_total_e=jnp.zeros(n_chains, jnp.float32) if init_energy_zero else None,
        )


def advance_buffer(
    buffer: PersistentBuffer,
    theta: jnp.ndarray,
    n_steps: int,
    hmc_config: Optional[HMCConfig],
    step_fn: Callable,
    *,
    gamma: float = 1.0,
    force_resample: bool = False,
) -> PersistentBuffer:
    """Advance the buffer by ``n_steps`` changing-energy-aware HMC transitions.

    When ``hmc_config.adapt_step_size`` is ``False`` (draw collection), all
    adaptation (step sizes, diagonal mass matrix, PT betas, SMC reweighting)
    is strictly frozen so the transition kernel is exactly stationary.
    """
    config = hmc_config or HMCConfig()
    adapt = bool(config.adapt_step_size)

    multi_step = getattr(step_fn, "_multi_step", None)
    if multi_step is None:
        states, rng_key, step_size = buffer.states, buffer.rng_key, buffer.step_size
        total_acc = jnp.zeros(())
        for _ in range(n_steps):
            rng_key, sk = jax.random.split(rng_key)
            states, acc = step_fn(theta, states, sk, step_size)
            total_acc = total_acc + acc.mean()
        avg_acc = float(total_acc / max(n_steps, 1))
        if adapt:
            step_size = float(np.clip(
                step_size * np.exp(config.adapt_rate * (avg_acc - config.target_accept_rate)),
                1e-6, 0.5,
            ))
        return PersistentBuffer(
            states=states, rng_key=rng_key, step_size=step_size, accept_rate=avg_acc,
        )

    R = step_fn._n_rungs
    C, D = buffer.states.shape
    all_st = (
        buffer.all_states
        if (buffer.all_states is not None and buffer.all_states.shape[0] == R)
        else jnp.broadcast_to(buffer.states[None], (R, C, D)).copy()
    )
    key = buffer.rng_key
    if buffer.all_momentum is not None and buffer.all_momentum.shape == all_st.shape:
        all_m = buffer.all_momentum
    else:
        key, km = jax.random.split(key)
        all_m = jax.random.normal(km, shape=all_st.shape)

    betas = (
        buffer.betas
        if (buffer.betas is not None and buffer.betas.shape[0] == R)
        else jnp.array([config.init_beta_ratio ** r for r in range(R)], jnp.float32)
    )
    step_sizes = (
        buffer.rung_step_sizes
        if (buffer.rung_step_sizes is not None and buffer.rung_step_sizes.shape[0] == R)
        else jnp.full(R, buffer.step_size, jnp.float32)
    )
    inv_m = buffer.inv_mass_sqrt if buffer.inv_mass_sqrt is not None else jnp.ones(D, jnp.float32)
    g2_ema = buffer.grad_sq_ema if buffer.grad_sq_ema is not None else jnp.full(D, 12.0, jnp.float32)
    v_ema = buffer.var_ema if buffer.var_ema is not None else jnp.full(D, 1.0 / 12.0, jnp.float32)
    log_w = buffer.log_w if buffer.log_w is not None else jnp.zeros(C, jnp.float32)
    betas_eff = betas * jnp.float32(gamma)

    # 1. Jarzynski SMC reweighting + ESS-triggered systematic resampling
    if adapt and config.smc_ess_thresh > 0.0 and buffer.prev_total_e is not None:
        all_st, all_m, log_w, key = step_fn._smc_reweight(
            theta, all_st, all_m, log_w, buffer.prev_total_e, betas_eff, key, jnp.bool_(force_resample)
        )
    elif not adapt:
        log_w = jnp.zeros_like(log_w)

    # 2. Vectorized multi-step (PT-)HMC transitions
    all_st, all_m, tot_e, key, acc_rungs, swap_sum, swap_att, g2_cold = multi_step(
        theta, all_st, all_m, key, step_sizes, inv_m, betas_eff, n_steps, buffer.swap_parity,
    )

    acc_np = np.asarray(acc_rungs, dtype=np.float64)
    ss_np = np.asarray(step_sizes, dtype=np.float64)
    betas_np = np.asarray(betas, dtype=np.float64)
    sw_sum_np = np.asarray(swap_sum, dtype=np.float64)
    sw_att_np = np.asarray(swap_att, dtype=np.float64)
    sw_np = np.where(sw_att_np > 0, sw_sum_np / np.maximum(sw_att_np, 1.0), config.target_swap_rate)

    # 3. Online adaptation (skipped on flat energy and frozen when adapt=False)
    if adapt and float(jnp.sqrt(jnp.max(g2_cold))) >= 1e-6:
        ss_np = np.clip(
            ss_np * np.exp(config.adapt_rate * (acc_np - config.target_accept_rate)),
            1e-6, 0.5,
        )

        if R >= 2 and gamma >= 0.99:
            ratios = np.array([betas_np[r + 1] / max(betas_np[r], 1e-6) for r in range(R - 1)])
            gaps = 1.0 - ratios
            mult = np.where(sw_att_np > 0, np.exp(0.25 * (sw_np - config.target_swap_rate)), 1.0)
            gaps = np.clip(gaps * mult, 0.04, 0.85)
            new_b = [1.0]
            for ratio in (1.0 - gaps):
                new_b.append(max(new_b[-1] * ratio, 0.05))
            betas_np = np.array(new_b, dtype=np.float64)

        if config.adapt_mass:
            g2_ema = (1.0 - config.mass_ema) * g2_ema + config.mass_ema * g2_cold
            v_ema = (1.0 - config.mass_ema) * v_ema + config.mass_ema * jnp.var(all_st[0], axis=0)
            raw = (g2_ema + 1.0 / jnp.maximum(v_ema, 1e-4)) ** (-0.25)
            gm = jnp.exp(jnp.mean(jnp.log(jnp.maximum(raw, 1e-6))))
            inv_m = jnp.clip(raw / gm, 1.0 / config.mass_clip, config.mass_clip)

    return PersistentBuffer(
        states=all_st[0],
        rng_key=key,
        step_size=float(ss_np[0]),
        accept_rate=float(acc_np[0]),
        all_states=all_st,
        all_momentum=all_m,
        rung_step_sizes=jnp.asarray(ss_np, jnp.float32),
        betas=jnp.asarray(betas_np, jnp.float32),
        inv_mass_sqrt=inv_m,
        grad_sq_ema=g2_ema,
        var_ema=v_ema,
        log_w=log_w,
        prev_total_e=tot_e,
        swap_parity=(buffer.swap_parity + n_steps) % 2,
        swap_rate=float(sw_np.mean()) if R >= 2 else 0.0,
    )


def make_hmc_kernel(
    energy_fn: Callable,
    *,
    grad_energy_fn: Optional[Callable] = None,
    step_size: float = 0.02,
    num_leapfrog: int = 8,
    target_accept_rate: float = 0.65,
    adapt_rate: float = 0.5,
    n_rungs: int = 3,
    smc_ess_thresh: float = 0.75,
    smc_ess_floor: float = 0.25,
    pmr_alpha: float = 0.5,
    step_jitter: float = 0.2,
    anneal_steps: int = 50,
) -> SamplerKernel:
    """Wrap changing-energy-aware (PT-)HMC in the :class:`SamplerKernel` contract.

    Splits ``num_leapfrog`` across ``n_rungs`` adaptive DEO parallel-tempering
    rungs so total leapfrog work stays matched to the single-chain budget.
    All adaptation (step sizes, diagonal mass matrix, PT betas, SMC weights)
    runs when ``adapt=True`` and is strictly frozen when ``adapt=False``.
    """
    R = max(int(n_rungs), 1)
    leap_per_rung = max(1, (int(num_leapfrog) + R - 1) // R) if R > 1 else max(int(num_leapfrog), 1)
    step_fn = build_hmc_step_fn(
        energy_fn,
        grad_energy_fn,
        num_leapfrog=leap_per_rung,
        n_rungs=R,
        pmr_alpha=pmr_alpha,
        step_jitter=step_jitter,
        smc_ess_thresh=smc_ess_thresh,
        smc_ess_floor=smc_ess_floor,
    )
    cfg_adapt = HMCConfig(
        step_size=step_size,
        num_leapfrog_steps=leap_per_rung,
        target_accept_rate=target_accept_rate,
        adapt_step_size=True,
        adapt_rate=adapt_rate,
        n_rungs=R,
        smc_ess_thresh=smc_ess_thresh,
        smc_ess_floor=smc_ess_floor,
        pmr_alpha=pmr_alpha,
        step_jitter=step_jitter,
        anneal_steps=anneal_steps,
    )
    cfg_frozen = HMCConfig(
        step_size=step_size,
        num_leapfrog_steps=leap_per_rung,
        target_accept_rate=target_accept_rate,
        adapt_step_size=False,
        adapt_rate=0.0,
        adapt_mass=False,
        smc_ess_thresh=0.0,
        n_rungs=R,
        pmr_alpha=pmr_alpha,
        step_jitter=step_jitter,
    )

    def init(n_chains: int, n_vars: int, rng_key: jnp.ndarray) -> PersistentBuffer:
        return PersistentBuffer.initialize(
            n_chains=n_chains,
            rng_key=rng_key,
            step_size=step_size,
            n_vars=n_vars,
            n_rungs=R,
            init_beta_ratio=cfg_adapt.init_beta_ratio,
            init_energy_zero=True,
        )

    def step(
        theta: jnp.ndarray, state: PersistentBuffer, n_steps: int, adapt: bool = True,
    ) -> PersistentBuffer:
        return advance_buffer(
            state, theta, n_steps, cfg_adapt if adapt else cfg_frozen, step_fn,
        )

    def warmup(
        theta: jnp.ndarray, state: PersistentBuffer, n_warmup: int,
    ) -> PersistentBuffer:
        """Annealed SMC warmup from uniform (gamma: 0 -> 1), then target burn-in."""
        if n_warmup <= 0:
            return state
        k_ann = min(anneal_steps, n_warmup // 2) if smc_ess_thresh > 0.0 else 0
        s = state
        for k in range(1, k_ann + 1):
            g_k = (k / k_ann) ** 2
            s = advance_buffer(
                s, theta, 1, cfg_adapt, step_fn, gamma=g_k, force_resample=(k == k_ann),
            )
        for _ in range(n_warmup - k_ann):
            s = advance_buffer(s, theta, 1, cfg_adapt, step_fn, gamma=1.0)
        return s

    return SamplerKernel(init=init, step=step, warmup=warmup)
