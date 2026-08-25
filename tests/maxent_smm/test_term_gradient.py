"""The generalised score-function estimator, against quadrature ground truth.

``test_smm_gradient.py`` pins the *shipped* estimator, which only knows the
moment-matching loss.  This file pins ``term_gradient.build_term_grad``, which
takes ``dphi/dm`` from a
:class:`~calibrated_response.maxent_sampler.constraint_terms.ConstraintTerm`
and therefore handles the whole constraint grammar -- log-odds penalties,
one-sided hinges, synthetic likelihoods.

Two things have to hold for the port to work:

1. it **reduces** to the existing estimator when the penalty is the plain
   squared moment residual (otherwise it is a different algorithm, not a
   generalisation);
2. it is **correct for a nonlinear phi**, where ``dphi/dm`` is not ``m - mu``
   and a naive reuse of ``delta`` would be silently wrong.

Ground truth is the same 1-D quadrature setup as ``test_smm_gradient``:
``p_theta(x) ∝ exp(-(theta_0 x + theta_1 x^2))`` on [0, 1], every expectation
an exact grid integral, sampling by inverse-CDF rather than HMC.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from calibrated_response.maxent_sampler.constraint_terms import build_term
from calibrated_response.maxent_smm.features import MomentFeature
from calibrated_response.maxent_smm.maxent_solver import JAXSolverConfig, MaxEntSolver
from calibrated_response.maxent_smm.term_gradient import (
    build_term_grad, moments, penalty,
)
from calibrated_response.maxent_smm.variable_spec import UniformPriorSpec, VariableSpec

THETA = np.array([1.30, -2.10], dtype=np.float64)
_G = np.linspace(1e-6, 1.0 - 1e-6, 20001, dtype=np.float64)


def _w(theta):
    e = _G * theta[0] + _G ** 2 * theta[1]
    w = np.exp(-(e - e.min()))
    return w / w.sum()


def _energy(theta, x):
    return jnp.dot(theta, jnp.stack([x[0], x[0] ** 2]))


def _sample(theta, n, seed):
    cdf = np.cumsum(_w(theta)); cdf /= cdf[-1]
    u = np.random.default_rng(seed).random(n)
    return jnp.asarray(_G[np.searchsorted(cdf, u)][:, None], jnp.float32)


def _fd_grad(loss_of_theta, theta, h=1e-5):
    g = np.zeros_like(theta)
    for i in range(len(theta)):
        hi = theta.copy(); hi[i] += h
        lo = theta.copy(); lo[i] -= h
        g[i] = (loss_of_theta(hi) - loss_of_theta(lo)) / (2 * h)
    return g


# per-sample statistics over an (N, 1) batch
def _f(x):
    return x[:, 0]


# ---------------------------------------------------------------------------
# 1. reduces to the shipped estimator on the moment-matching loss
# ---------------------------------------------------------------------------
def test_reduces_to_the_moment_matching_estimator():
    """1/2||m - mu||^2 decomposes into one ``expect`` term per feature with
    w = 1/2.  The generalised gradient must then equal ``_smm_grad_fn`` on the
    same batch -- if it does not, this is a different algorithm."""
    targets = np.array([0.40, 0.25], dtype=np.float32)
    states = _sample(THETA, 50_000, seed=7)
    theta = jnp.asarray(THETA, jnp.float32)

    cfg = JAXSolverConfig(num_chains=8, num_iterations=1, seed=0)
    s = MaxEntSolver(cfg)
    s.build(var_specs=[VariableSpec(name="x", description="x", type="continuous",
                                    prior=UniformPriorSpec())],
            feature_specs=[MomentFeature(var_idx=0, order=1),
                           MomentFeature(var_idx=0, order=2)],
            feature_targets=jnp.asarray(targets),
            energy_fn=_energy, init_theta=theta)
    ref = np.asarray(s._smm_grad_fn(theta, states, jnp.asarray(targets)), np.float64)

    terms = [build_term(("expect", _f, float(targets[0]), 0.5)),
             build_term(("expect", lambda x: x[:, 0] ** 2, float(targets[1]), 0.5))]
    got = np.asarray(build_term_grad(_energy, terms)(theta, states), np.float64)

    np.testing.assert_allclose(got, ref, rtol=2e-3, atol=1e-7)


# ---------------------------------------------------------------------------
# 2. correct for penalties where dphi/dm is not (m - mu)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("label,cst,exact_loss", [
    (
        "logit_expect",
        ("logit_expect", _f, 0.30, 1.5),
        # 1.5 * (logit(E[x]) - logit(0.3))^2
        lambda th: 1.5 * (
            np.log(_w(th) @ _G) - np.log1p(-(_w(th) @ _G))
            - (np.log(0.30) - np.log1p(-0.30))) ** 2,
    ),
    (
        "expect_ineq/le",
        ("expect_ineq", _f, 0.35, 4.0, "le"),
        lambda th: 4.0 * max((_w(th) @ _G) - 0.35, 0.0) ** 2,
    ),
    (
        "prob_nll",
        ("prob_nll", _f, 0.30, 25.0),
        lambda th: 25.0 * (
            0.30 * (np.log(0.30) - np.log(_w(th) @ _G))
            + 0.70 * (np.log1p(-0.30) - np.log1p(-(_w(th) @ _G)))),
    ),
    (
        "expect_nll",
        ("expect_nll", _f, 0.30, 4.0, 0.05, 0.0),
        # phi(m, var) with var = E[x^2] - E[x]^2; beta = 0 so no sg() factor.
        # The N-debias term is dropped here: it is an estimator correction,
        # zero in the infinite-sample limit this quadrature reference is.
        lambda th: (lambda m, v: 0.5 * (
            (m - 0.30) ** 2 / (v / 4.0 + 0.05 ** 2 + 1e-30)
            + np.log(v / 4.0 + 0.05 ** 2 + 1e-30)))(
                _w(th) @ _G, (_w(th) @ _G ** 2) - (_w(th) @ _G) ** 2),
    ),
])
def test_nonlinear_phi_matches_quadrature(label, cst, exact_loss):
    """grad of a genuinely nonlinear penalty, against finite differences.

    ``expect_nll`` is the important row: its statistics are ``(v, v**2)``, so
    a correct gradient here is the evidence that second-moment-dependent
    penalties survive the score-function route at all.
    """
    term = build_term(cst)
    states = _sample(THETA, 400_000, seed=13)
    theta = jnp.asarray(THETA, jnp.float32)

    got = np.asarray(build_term_grad(_energy, [term])(theta, states), np.float64)
    exact = _fd_grad(exact_loss, THETA)

    assert np.sign(got).tolist() == np.sign(exact).tolist(), \
        f"{label}: sign mismatch, got {got} vs exact {exact}"
    err = np.linalg.norm(got - exact) / max(np.linalg.norm(exact), 1e-12)
    assert err < 0.08, f"{label}: relative error {err:.4f}, got {got} vs {exact}"


# ---------------------------------------------------------------------------
# 3. plumbing
# ---------------------------------------------------------------------------
def test_penalty_matches_the_flow_side_score():
    """``term_gradient.penalty`` on a batch equals the flow's ``score(x)`` --
    the two backends are minimising the same number, not merely related ones."""
    states = _sample(THETA, 20_000, seed=3)
    terms = [build_term(("logit_expect", _f, 0.30, 1.5)),
             build_term(("expect", _f, 0.45, 2.0))]
    got = float(penalty(terms, states))
    ref = float(sum(t.score(states) for t in terms))
    np.testing.assert_allclose(got, ref, rtol=1e-5)


def test_moments_are_stacked_in_term_order():
    states = _sample(THETA, 5_000, seed=1)
    terms = [build_term(("expect", _f, 0.4, 1.0)),                    # 1 stat
             build_term(("cov", _f, _f, 0.0, 1.0))]                   # 3 stats
    m = moments(terms, states)
    assert m.shape == (4,)
    np.testing.assert_allclose(float(m[0]), float(jnp.mean(_f(states))), rtol=1e-6)


def test_unsplittable_kind_is_refused():
    """mmd has no (h, phi) form; stacking must refuse rather than mis-fit."""
    from calibrated_response.maxent_sampler.constraint_terms import ConstraintTerm
    bad = ConstraintTerm(h=None, phi=None, n_stats=0, kind="mmd",
                         raw=lambda x: jnp.float32(0.0))
    with pytest.raises(ValueError, match="no \\(h, phi\\) form"):
        build_term_grad(_energy, [bad])


# ---------------------------------------------------------------------------
# 4. the entropy gradient
# ---------------------------------------------------------------------------
"""H = E_p[E_theta] + log Z is not computable (log Z), but its gradient is:

    grad_theta H = -Cov( E_theta(x), grad_theta E_theta(x) )

That matters because "an EBM is maxent by construction" holds only for an
energy linear in theta over fixed features -- a minimal exponential family,
where one theta realises a given moment vector. A neural energy has many, and
a one-sided constraint is flat over a region of theta; in both cases phi stops
selecting a distribution and an explicit entropy term is required. So the
identity is checked for a NONLINEAR-in-theta energy too, not just the
exponential family.
"""


def _entropy_quadrature(energy_np, theta):
    """H = E_p[E] + log Z on a fine grid, in float64."""
    e = energy_np(theta, _G)
    mn = e.min()
    s = np.exp(-(e - mn))
    dx = _G[1] - _G[0]
    return float((s / s.sum()) @ e) + float(-mn + np.log(s.sum() * dx))


def _sample_from(energy_np, theta, n, seed):
    e = energy_np(theta, _G)
    s = np.exp(-(e - e.min()))
    c = np.cumsum(s); c /= c[-1]
    u = np.random.default_rng(seed).random(n)
    return jnp.asarray(_G[np.searchsorted(c, u)][:, None], jnp.float32)


@pytest.mark.parametrize("label,energy_jax,energy_np,theta0", [
    (
        "linear in theta (exponential family)",
        lambda th, x: jnp.dot(th, jnp.stack([x[0], x[0] ** 2])),
        lambda th, g: th[0] * g + th[1] * g ** 2,
        np.array([1.30, -2.10]),
    ),
    (
        "nonlinear in theta (neural-energy-like)",
        lambda th, x: jnp.tanh(th[0] * x[0] + th[1]) * th[2] + th[3] * x[0] ** 2,
        lambda th, g: np.tanh(th[0] * g + th[1]) * th[2] + th[3] * g ** 2,
        np.array([1.70, -0.40, 2.20, -1.10]),
    ),
])
def test_entropy_gradient_matches_quadrature(label, energy_jax, energy_np, theta0):
    from calibrated_response.maxent_smm.term_gradient import build_entropy_grad

    exact = _fd_grad(lambda th: _entropy_quadrature(energy_np, th), theta0, h=1e-4)
    states = _sample_from(energy_np, theta0, 400_000, seed=5)
    got = np.asarray(
        build_entropy_grad(energy_jax)(jnp.asarray(theta0, jnp.float32), states),
        np.float64)

    assert np.sign(got).tolist() == np.sign(exact).tolist(), \
        f"{label}: sign mismatch, {got} vs {exact}"
    err = np.linalg.norm(got - exact) / np.linalg.norm(exact)
    assert err < 0.05, f"{label}: relative error {err:.4f}, {got} vs {exact}"


def test_entropy_gradient_ascends_entropy():
    """A step along +grad H must increase the quadrature entropy -- the sign
    convention ``loss = phi - entropy_reg * H`` depends on it."""
    from calibrated_response.maxent_smm.term_gradient import build_entropy_grad

    energy_np = lambda th, g: th[0] * g + th[1] * g ** 2
    states = _sample_from(energy_np, THETA, 200_000, seed=9)
    g = np.asarray(build_entropy_grad(_energy)(jnp.asarray(THETA, jnp.float32), states),
                   np.float64)
    before = _entropy_quadrature(energy_np, THETA)
    after = _entropy_quadrature(energy_np, THETA + 0.02 * g / np.linalg.norm(g))
    assert after > before, f"entropy fell along +grad H ({before:.6g} -> {after:.6g})"
