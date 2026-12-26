"""Unit tests for changing-energy HMC and mixed binary-continuous EBM kernels."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from calibrated_response.maxent_smm.mcmc import make_hmc_kernel
from calibrated_response.maxent_smm.mixed_mcmc import make_mixed_kernel


def _coupled_mixed_energy(theta, u):
    """Coupled 2-binary + 1-continuous test energy:
    E(u) = theta[0]*b0 + theta[1]*b1 + theta[2]*b0*b1 + theta[3]*(c - 0.8*b0)^2
    """
    b0, b1, c = u[0], u[1], u[2]
    return theta[0] * b0 + theta[1] * b1 + theta[2] * b0 * b1 + theta[3] * (c - 0.8 * b0) ** 2


def test_mixed_kernel_support_zero_energy_warmup_and_adapt_freeze():
    """Binary dims stay strictly in {0, 1}, theta=0 warmup doesn't inflate
    step_size, and adapt=False freezes scale adaptation."""
    is_binary = [True, True, False]
    kernel = make_mixed_kernel(_coupled_mixed_energy, is_binary)
    state = kernel.init(256, 3, jax.random.PRNGKey(0))

    st0 = np.asarray(state.states)
    assert set(np.unique(st0[:, :2])).issubset({0.0, 1.0})
    assert np.all((st0[:, 2] >= 0.0) & (st0[:, 2] <= 1.0))

    ss_init = state.step_size
    theta_zero = jnp.zeros(4, dtype=jnp.float32)
    s = state
    for _ in range(30):
        s = kernel.step(theta_zero, s, 1, True)
    assert s.step_size == pytest.approx(ss_init, abs=1e-9)

    theta = jnp.array([-1.0, 0.5, -2.0, 12.0], dtype=jnp.float32)
    for _ in range(20):
        s = kernel.step(theta, s, 1, True)
    ss_frozen = s.step_size
    cs_frozen = np.asarray(s.coord_scales).copy()

    for _ in range(10):
        s = kernel.step(theta, s, 2, False)
    assert s.step_size == ss_frozen
    np.testing.assert_array_equal(np.asarray(s.coord_scales), cs_frozen)

    st_fin = np.asarray(s.states)
    assert set(np.unique(st_fin[:, :2])).issubset({0.0, 1.0})
    assert np.all((st_fin[:, 2] >= 0.0) & (st_fin[:, 2] <= 1.0))


def test_mixed_kernel_exact_stationary_distribution():
    """Compare mixed-kernel marginals against exact 2^2 x 1-D quadrature."""
    theta = jnp.array([1.2, 0.8, -3.5, 18.0], dtype=jnp.float32)
    is_binary = [True, True, False]

    grid_c = (np.arange(400) + 0.5) / 400.0
    pts = np.array([[b0, b1, c] for b0 in (0.0, 1.0) for b1 in (0.0, 1.0) for c in grid_c])
    th = np.asarray(theta, dtype=np.float64)
    e = (
        th[0] * pts[:, 0] + th[1] * pts[:, 1] + th[2] * pts[:, 0] * pts[:, 1]
        + th[3] * (pts[:, 2] - 0.8 * pts[:, 0]) ** 2
    )
    e -= e.min()
    w = np.exp(-e)
    w /= w.sum()

    kernel = make_mixed_kernel(_coupled_mixed_energy, is_binary)
    s = kernel.init(1024, 3, jax.random.PRNGKey(42))
    for _ in range(80):
        s = kernel.step(theta, s, 1, True)
    draws = []
    for _ in range(30):
        s = kernel.step(theta, s, 2, False)
        draws.append(np.asarray(s.states))
    X = np.concatenate(draws, axis=0)

    assert abs(float(X[:, 0].mean()) - float(w @ pts[:, 0])) < 0.015
    assert abs(float(X[:, 1].mean()) - float(w @ pts[:, 1])) < 0.015
    assert abs(float(X[:, 2].mean()) - float(w @ pts[:, 2])) < 0.015
    assert abs(float((X[:, 0] * X[:, 1]).mean()) - float(w @ (pts[:, 0] * pts[:, 1]))) < 0.015


def test_mixed_kernel_coupled_pairs_freeze_and_exact_locked_threshold():
    """Coupled (bin, cont) flips break hard threshold locks like b = I(c > 0.35),
    freeze pair statistics when adapt=False, and preserve exact stationary mean."""
    def locked_energy(th, u):
        b, c = u[0], u[1]
        ind = (c > 0.35).astype(jnp.float32)
        return th[0] * (b - ind) ** 2 + th[1] * b + th[2] * (c - 0.5) ** 2

    theta = jnp.array([200.0, -0.8, 4.0], dtype=jnp.float32)
    grid_c = (np.arange(500) + 0.5) / 500.0
    pts = np.array([[b, c] for b in (0.0, 1.0) for c in grid_c])
    e = 200.0 * (pts[:, 0] - (pts[:, 1] > 0.35)) ** 2 - 0.8 * pts[:, 0] + 4.0 * (pts[:, 1] - 0.5) ** 2
    e -= e.min()
    w = np.exp(-e)
    w /= w.sum()
    exact_b = float(w @ pts[:, 0])
    exact_c = float(w @ pts[:, 1])

    kernel = make_mixed_kernel(locked_energy, [True, False])
    s = kernel.init(512, 2, jax.random.PRNGKey(7))
    for _ in range(50):
        s = kernel.step(theta, s, 1, True)
    assert s.n_bc == 1
    bc_frozen = np.asarray(s.bc_stats).copy()

    draws = []
    for _ in range(30):
        s = kernel.step(theta, s, 2, False)
        draws.append(np.asarray(s.states))
    np.testing.assert_array_equal(np.asarray(s.bc_stats), bc_frozen)

    X = np.concatenate(draws, axis=0)
    assert abs(float(X[:, 0].mean()) - exact_b) < 0.015
    assert abs(float(X[:, 1].mean()) - exact_c) < 0.015


def test_mixed_kernel_double_locked_threshold_cluster_exact_stationary():
    """Collapsed block-Gibbs cluster moves jointly unlock TWO binaries locked
    to the same continuous index (b1 = I(c > 0.35), b2 = I(c > 0.70))."""
    def double_locked(th, u):
        b1, b2, c = u[0], u[1], u[2]
        i1 = (c > 0.35).astype(jnp.float32)
        i2 = (c > 0.70).astype(jnp.float32)
        return (
            th[0] * ((b1 - i1) ** 2 + (b2 - i2) ** 2)
            + th[1] * b1 + th[2] * b2 + th[3] * (c - 0.5) ** 2
        )

    theta = jnp.array([200.0, -0.7, 0.9, 3.0], dtype=jnp.float32)
    grid_c = (np.arange(400) + 0.5) / 400.0
    pts = np.array([[b1, b2, c] for b1 in (0.0, 1.0) for b2 in (0.0, 1.0) for c in grid_c])
    e = (
        200.0 * ((pts[:, 0] - (pts[:, 2] > 0.35)) ** 2 + (pts[:, 1] - (pts[:, 2] > 0.70)) ** 2)
        - 0.7 * pts[:, 0] + 0.9 * pts[:, 1] + 3.0 * (pts[:, 2] - 0.5) ** 2
    )
    e -= e.min()
    w = np.exp(-e)
    w /= w.sum()

    kernel = make_mixed_kernel(double_locked, [True, True, False])
    s = kernel.init(512, 3, jax.random.PRNGKey(11))
    for _ in range(50):
        s = kernel.step(theta, s, 1, True)
    assert s.n_bc == 1
    assert int(s.bc_stats[0, 0]) == 2  # both binaries grouped into c's cluster

    draws = []
    for _ in range(30):
        s = kernel.step(theta, s, 2, False)
        draws.append(np.asarray(s.states))
    X = np.concatenate(draws, axis=0)

    assert abs(float(X[:, 0].mean()) - float(w @ pts[:, 0])) < 0.018
    assert abs(float(X[:, 1].mean()) - float(w @ pts[:, 1])) < 0.018
    assert abs(float(X[:, 2].mean()) - float(w @ pts[:, 2])) < 0.018
    # Verify fast mixing across all 3 coords (no stuck threshold!)
    x0, x1 = draws[0], draws[1]
    ac1 = [
        abs(float(np.corrcoef(x0[:, j], x1[:, j])[0, 1]))
        for j in range(3)
    ]
    assert max(ac1) < 0.45


def test_hmc_kernel_flat_guard_adapt_freeze_and_stationary():
    """Changing-energy PT-HMC skips flat-energy adaptation, strictly freezes
    step_sizes/mass/betas under adapt=False, and matches exact 2-D quadrature."""
    def bimodal_e(th, u):
        return th[0] * (u[1] - u[0]) ** 2 + th[1] * jnp.exp(-((u[0] - 0.5) / 0.12) ** 2) + th[2] * u[0]

    kernel = make_hmc_kernel(bimodal_e, step_size=0.05, num_leapfrog=6, n_rungs=3)
    s = kernel.init(512, 2, jax.random.PRNGKey(0))

    # Flat energy guard
    ss0 = s.step_size
    s = kernel.step(jnp.zeros(3, jnp.float32), s, 3, True)
    assert s.step_size == pytest.approx(ss0, abs=1e-9)

    # Annealed warmup + strict freeze on adapt=False
    theta = jnp.array([40.0, 2.5, -1.2], jnp.float32)
    s = kernel.warmup(theta, s, 80)
    ss_f = np.asarray(s.rung_step_sizes).copy()
    m_f = np.asarray(s.inv_mass_sqrt).copy()
    b_f = np.asarray(s.betas).copy()

    draws = []
    for _ in range(25):
        s = kernel.step(theta, s, 2, False)
        draws.append(np.asarray(s.states))
    np.testing.assert_array_equal(np.asarray(s.rung_step_sizes), ss_f)
    np.testing.assert_array_equal(np.asarray(s.inv_mass_sqrt), m_f)
    np.testing.assert_array_equal(np.asarray(s.betas), b_f)
    np.testing.assert_array_equal(np.asarray(s.log_w), np.zeros(512, np.float32))

    X = np.concatenate(draws, axis=0)
    # Exact 2D quadrature
    g = (np.arange(150) + 0.5) / 150.0
    ga, gb = np.meshgrid(g, g, indexing="ij")
    e = 40.0 * (gb - ga) ** 2 + 2.5 * np.exp(-((ga - 0.5) / 0.12) ** 2) - 1.2 * ga
    e -= e.min()
    p = np.exp(-e)
    p /= p.sum()
    assert abs(float(X[:, 0].mean()) - float(np.sum(p * ga))) < 0.02
    assert abs(float(X[:, 1].mean()) - float(np.sum(p * gb))) < 0.02
