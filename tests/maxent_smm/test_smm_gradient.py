"""Correctness of the SMM score-function gradient estimator.

The solver never differentiates through its samples.  It relies on the
score-function (covariance) identity

    d/dtheta  E_theta[h(x)]  =  -Cov_theta( h(x), d/dtheta E_theta(x) )

so for the moment-matching loss J(theta) = 1/2 ||E_theta[f] - mu||^2,

    grad J  =  -Cov( delta . f, grad_theta E ),      delta = E_theta[f] - mu

``MaxEntSolver.compile_grad`` implements this two ways (an autodiff surrogate
and an explicit covariance formula).  A sign error, a missing centring, or a
stray stop_gradient in either does NOT raise -- it converges to the wrong
distribution.  These tests pin the estimator against a ground truth computed
by quadrature, where ``grad J`` is known to ~1e-8.

The problem is 1-D on [0, 1] with a linear energy in two features (x, x^2),
so p_theta is a normalised exp-quadratic and every expectation is an exact
grid integral.  Sampling is done by inverse-CDF on the same grid -- NOT by
HMC -- so a failure here is the estimator's fault and never the sampler's.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from calibrated_response.maxent_smm.features import MomentFeature
from calibrated_response.maxent_smm.maxent_solver import JAXSolverConfig, MaxEntSolver
from calibrated_response.maxent_smm.variable_spec import UniformPriorSpec, VariableSpec

# features f(x) = (x, x^2); energy E(theta, x) = theta . f(x)
TARGETS = np.array([0.40, 0.25], dtype=np.float64)
THETA = np.array([1.30, -2.10], dtype=np.float64)

_GRID = np.linspace(1e-6, 1.0 - 1e-6, 20001, dtype=np.float64)


def _feats(x: np.ndarray) -> np.ndarray:
    """(N,) -> (N, 2)"""
    return np.stack([x, x ** 2], axis=-1)


def _weights(theta: np.ndarray) -> np.ndarray:
    """Normalised p_theta on _GRID (uniform base measure, uniform spacing)."""
    e = _GRID * theta[0] + _GRID ** 2 * theta[1]
    w = np.exp(-(e - e.min()))
    return w / w.sum()


def _moments(theta: np.ndarray) -> np.ndarray:
    return _weights(theta) @ _feats(_GRID)


def _loss(theta: np.ndarray) -> float:
    d = _moments(theta) - TARGETS
    return 0.5 * float(d @ d)


def _exact_grad(theta: np.ndarray, h: float = 1e-5) -> np.ndarray:
    """Central-difference grad of the quadrature loss: error ~ h^2 ~ 1e-10."""
    g = np.zeros_like(theta)
    for i in range(len(theta)):
        hi = theta.copy(); hi[i] += h
        lo = theta.copy(); lo[i] -= h
        g[i] = (_loss(hi) - _loss(lo)) / (2 * h)
    return g


def _exact_sample(theta: np.ndarray, n: int, seed: int) -> np.ndarray:
    """Exact i.i.d. draws from p_theta by inverse-CDF on the grid."""
    cdf = np.cumsum(_weights(theta))
    cdf /= cdf[-1]
    u = np.random.default_rng(seed).random(n)
    return _GRID[np.searchsorted(cdf, u)]


def _solver() -> MaxEntSolver:
    """A built solver whose compiled gradient fns we can call directly."""
    cfg = JAXSolverConfig(num_chains=8, num_iterations=1, seed=0)
    s = MaxEntSolver(cfg)
    specs = [MomentFeature(var_idx=0, order=1), MomentFeature(var_idx=0, order=2)]
    fv = None

    def energy_fn(theta, x):
        return jnp.dot(theta, jnp.stack([x[0], x[0] ** 2]))

    s.build(
        var_specs=[VariableSpec(name="x", description="x", type="continuous",
                                prior=UniformPriorSpec())],
        feature_specs=specs,
        feature_targets=jnp.asarray(TARGETS, jnp.float32),
        energy_fn=energy_fn,
        init_theta=jnp.asarray(THETA, jnp.float32),
    )
    return s


# ---------------------------------------------------------------------------
# 1. the identity itself, with zero Monte-Carlo error
# ---------------------------------------------------------------------------
def test_covariance_identity_matches_quadrature_gradient():
    """-Cov(delta.f, grad_theta E) == grad J, both computed on the grid.

    Pure math check of the estimator's formula: expectations are quadrature
    sums under p_theta, not sample means, so there is no MC noise to hide a
    sign error or a missing centring term.
    """
    w = _weights(THETA)
    f = _feats(_GRID)                       # (G, 2)
    m = w @ f
    delta = m - TARGETS                     # (2,)
    # for a linear energy, grad_theta E(x) == f(x)
    ge = f                                  # (G, 2)
    s = f @ delta                           # (G,) the scalar statistic delta.f
    cov = (w * s) @ ge - (w @ s) * (w @ ge)  # Cov_p(delta.f, grad_theta E)
    est = -cov

    exact = _exact_grad(THETA)
    np.testing.assert_allclose(est, exact, rtol=1e-5, atol=1e-8)


# ---------------------------------------------------------------------------
# 2. the shipped estimators, on exact samples
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("estimator", ["autodiff", "manual"])
def test_solver_gradient_matches_exact(estimator):
    """``_smm_grad_fn`` / ``_manual_smm_grad_fn`` recover grad J from samples.

    Tolerance is set by Monte-Carlo error at N=200k, not by the estimator:
    the check is that the *bias* is negligible, i.e. it converges to the
    right thing rather than to something close-but-wrong.
    """
    s = _solver()
    x = _exact_sample(THETA, 200_000, seed=7)
    states = jnp.asarray(x[:, None], jnp.float32)          # (N, 1)
    theta = jnp.asarray(THETA, jnp.float32)
    tg = jnp.asarray(TARGETS, jnp.float32)

    fn = s._smm_grad_fn if estimator == "autodiff" else s._manual_smm_grad_fn
    got = np.asarray(fn(theta, states, tg), dtype=np.float64)
    exact = _exact_grad(THETA)

    # both components must match in sign and to a few % of the gradient norm
    assert np.sign(got).tolist() == np.sign(exact).tolist(), \
        f"sign mismatch: got {got}, exact {exact}"
    err = np.linalg.norm(got - exact) / np.linalg.norm(exact)
    assert err < 0.05, f"relative error {err:.4f}: got {got}, exact {exact}"


def test_autodiff_and_manual_estimators_agree():
    """The two implementations are algebraically identical; they must agree
    to float32 precision on the same batch.  Guards against one being edited
    without the other (they are ~30 lines apart in compile_grad)."""
    s = _solver()
    x = _exact_sample(THETA, 20_000, seed=3)
    states = jnp.asarray(x[:, None], jnp.float32)
    theta = jnp.asarray(THETA, jnp.float32)
    tg = jnp.asarray(TARGETS, jnp.float32)

    a = np.asarray(s._smm_grad_fn(theta, states, tg), np.float64)
    b = np.asarray(s._manual_smm_grad_fn(theta, states, tg), np.float64)
    np.testing.assert_allclose(a, b, rtol=2e-3, atol=1e-6)


def test_gradient_vanishes_when_delta_is_zero():
    """grad J is proportional to delta, so it must vanish when the batch's own
    moments equal the targets.  Catches estimators leaking a term that is not
    proportional to delta (an uncentred energy, a stray regulariser).

    The targets are the *empirical* moments of this batch, not the exact
    quadrature moments: the estimator forms delta from the sample mean, so
    only the empirical choice makes delta identically zero.  (Using the exact
    moments leaves delta at the MC error ~1e-3 and the gradient at ~7e-4,
    which measures sampling noise rather than the estimator.)
    """
    s = _solver()
    x = _exact_sample(THETA, 20_000, seed=11)
    states = jnp.asarray(x[:, None], jnp.float32)
    theta = jnp.asarray(THETA, jnp.float32)

    empirical = jnp.mean(jax.vmap(s._feature_vector_fn)(states), axis=0)
    g = np.asarray(s._smm_grad_fn(theta, states, empirical), np.float64)
    assert np.abs(g).max() < 1e-5, f"expected ~0 gradient at delta=0, got {g}"


# ---------------------------------------------------------------------------
# 3. descent direction -- the property the optimiser actually relies on
# ---------------------------------------------------------------------------
def test_gradient_is_a_descent_direction():
    """A small step along -grad must decrease the quadrature loss.

    This is the end-to-end contract ``solve()`` depends on when it hands the
    gradient to optax (sign convention included: optax subtracts lr*grad, so
    the estimator must return +grad J, not -grad J).
    """
    s = _solver()
    x = _exact_sample(THETA, 200_000, seed=5)
    states = jnp.asarray(x[:, None], jnp.float32)
    g = np.asarray(
        s._smm_grad_fn(jnp.asarray(THETA, jnp.float32), states,
                       jnp.asarray(TARGETS, jnp.float32)), np.float64)

    before = _loss(THETA)
    after = _loss(THETA - 0.01 * g / np.linalg.norm(g))
    assert after < before, (
        f"step along -grad increased the loss ({before:.6g} -> {after:.6g}); "
        f"sign convention is inverted somewhere")
