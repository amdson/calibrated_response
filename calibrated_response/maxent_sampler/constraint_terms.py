"""Backend-agnostic form of the constraint grammar: ``(h, phi)`` pairs.

``SamplerModel._prepare`` compiles each constraint tuple into a closure
``score(x) -> scalar`` that both estimates sample statistics and penalises
them in one pass.  That fusion is fine for the flow -- ``x`` is a
reparameterised function of ``theta``, so ``jax.grad`` differentiates the
whole thing pathwise -- but it is unusable for an energy-based backend, which
has no pathwise route from ``theta`` to its samples.

Every constraint in the grammar (except ``mmd``) is really a penalty applied
to a vector of *batch means*.  Splitting it that way::

    h(x)   : (N, n) -> (N, J)     per-sample statistics
    phi(m) : (J,)   -> scalar     penalty on their means

    score(x) == phi(mean(h(x), axis=0), N)

makes the same grammar serve both solvers:

* **flow** -- evaluate ``phi(mean(h(x)))`` and differentiate pathwise, exactly
  as today;
* **energy model** -- estimate ``m = mean(h(states))`` on HMC chains and use
  the score-function identity, which needs only ``dphi/dm``::

      grad_theta phi(m(theta))  =  -Cov( (dphi/dm) . h(x), grad_theta E(x) )

  This is ``maxent_smm.MaxEntSolver``'s existing covariance estimator with the
  moment-matching residual ``delta = m - mu`` generalised to an arbitrary
  ``dphi/dm``; ``delta`` is the special case ``phi(m) = 1/2||m - mu||^2``.

The ``J`` statistics a kind requests are exactly the moments an energy model
must be able to *move* for that kind to have a live gradient.  The nll kinds
ask for second moments (``v`` and ``v**2``), which is the concrete reason an
energy backend needs ``f**2`` among its energy features to support them --
otherwise the exponential family has no parameter controlling ``Var[f]`` and
the width-seeking gradient path is structurally dead.

Variance is recovered as ``E[v^2] - E[v]^2`` rather than ``jnp.var``, since
only raw moments are expressible as means of per-sample statistics.  The two
agree to float32 rounding at the magnitudes these constraints operate on; the
``maximum(..., 0)`` guards cover the cancellation case where the subtraction
lands slightly negative.

Direction of truth: ``_prepare`` remains the reference implementation, and
``tests/maxent_sampler/test_constraint_terms.py`` asserts that
``term.score(x)`` reproduces it for every kind on random batches.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional

import jax
import jax.numpy as jnp
import numpy as np

_EPS = 1e-12


def _logit(p):
    """Numerically-safe log-odds (clips into [1e-4, 1 - 1e-4])."""
    p = jnp.clip(p, 1e-4, 1.0 - 1e-4)
    return jnp.log(p) - jnp.log1p(-p)


def _hinge_pen(resid, direction: str):
    """One-sided squared penalty on ``resid = fitted - target``."""
    if direction == "le":
        return jax.nn.relu(resid) ** 2
    if direction == "ge":
        return jax.nn.relu(-resid) ** 2
    raise ValueError(f"_hinge_pen: direction must be 'le' or 'ge', got {direction!r}")


def _var(m2, m1):
    """Population variance from raw moments, floored at 0."""
    return jnp.maximum(m2 - m1 * m1, 0.0)


# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class ConstraintTerm:
    """One constraint as per-sample statistics plus a penalty on their means.

    Attributes
    ----------
    h : callable ``(N, n) -> (N, J)``
        Per-sample statistics.  Their batch mean is what ``phi`` scores, and
        their per-sample values are what the score-function estimator needs
        to form a covariance.
    phi : callable ``(m, n, beta_t=None) -> scalar``
        Penalty on the mean vector ``m`` (shape ``(J,)``).  ``n`` is the batch
        size, needed by the kinds that debias a squared mean or floor a
        conditional denominator at one effective sample.
    n_stats : int
        ``J`` -- the length of ``h``'s output and ``phi``'s input.
    kind : str
        The grammar kind this came from (diagnostics only).
    takes_beta : bool
        Whether ``phi`` honours a runtime likelihood-tempering override.
    raw : callable ``(N, n) -> scalar`` or None
        Escape hatch for kinds that are *not* a function of batch means and
        therefore have no ``(h, phi)`` form -- currently only ``mmd``, a
        degree-2 U-statistic.  When set, ``h``/``phi`` are None and only the
        flow backend can use the term.
    """

    h: Optional[Callable]
    phi: Optional[Callable]
    n_stats: int
    kind: str = ""
    takes_beta: bool = False
    raw: Optional[Callable] = None

    @property
    def splittable(self) -> bool:
        """False for terms an energy backend cannot express (``mmd``)."""
        return self.raw is None

    def score(self, x, beta_t=None):
        """The flow-side scalar: ``phi(mean(h(x)), N)``.

        Reproduces ``SamplerModel._prepare(cst)(x)`` for the same constraint.
        """
        if self.raw is not None:
            return self.raw(x)
        hx = self.h(x)
        m = jnp.mean(hx, axis=0)
        return self.phi(m, hx.shape[0], beta_t) if self.takes_beta \
            else self.phi(m, hx.shape[0])

    def moments(self, x):
        """``mean(h(x))`` -- the statistics an energy backend estimates."""
        return jnp.mean(self.h(x), axis=0)

    def dphi_dm(self, m, n, beta_t=None):
        """``dphi/dm`` at ``m`` -- the chain-rule factor the score-function
        estimator multiplies ``h`` by.  For plain moment matching this is
        exactly ``delta = m - mu``."""
        f = ((lambda mm: self.phi(mm, n, beta_t)) if self.takes_beta
             else (lambda mm: self.phi(mm, n)))
        return jax.grad(f)(m)


# ---------------------------------------------------------------------------
# helpers shared by the conditional kinds
# ---------------------------------------------------------------------------
def _stack(*cols):
    """Per-sample columns -> (N, J)."""
    return lambda x: jnp.stack([c(x) for c in cols], axis=-1)


def _cond_mean(m, n, i_num=0, i_den=1):
    """Conditional mean with the slice denominator floored at one sample."""
    return m[i_num] / jnp.maximum(m[i_den], 1.0 / n)


def _cond_moments(m, n):
    """(slice mean, slice variance) from ``h = [v*c, c, v**2*c]``."""
    pc = m[1]
    den = jnp.maximum(pc, 1.0 / n)
    mu = m[0] / den
    # mean((v-mu)^2 c)/den  expanded into raw moments
    var = m[2] / den - 2.0 * mu * mu + mu * mu * (pc / den)
    return mu, jnp.maximum(var, 0.0), pc


# ---------------------------------------------------------------------------
def build_term(cst) -> ConstraintTerm:
    """Compile one constraint tuple into a :class:`ConstraintTerm`.

    Mirrors ``SamplerModel._prepare``'s dispatch one-for-one; see that method
    and the ``model.py`` module header for what each kind means.
    """
    kind = cst[0]

    # ---- plain / one-sided expectations --------------------------------
    if kind == "expect":
        f, tg = cst[1], cst[2]
        w = cst[3] if len(cst) > 3 else 1.0
        return ConstraintTerm(_stack(f), lambda m, n: w * (m[0] - tg) ** 2, 1, kind)

    if kind == "expect_ineq":
        f, tg, w, d = cst[1], cst[2], cst[3], cst[4]
        return ConstraintTerm(_stack(f), lambda m, n: w * _hinge_pen(m[0] - tg, d), 1, kind)

    if kind == "cond_expect":
        f, cond, tg = cst[1], cst[2], cst[3]
        w = cst[4] if len(cst) > 4 else 1.0
        return ConstraintTerm(
            _stack(lambda x: f(x) * cond(x), cond),
            lambda m, n: w * (_cond_mean(m, n) - tg) ** 2, 2, kind)

    if kind == "cond_expect_ineq":
        f, cond, tg, w, d = cst[1], cst[2], cst[3], cst[4], cst[5]
        return ConstraintTerm(
            _stack(lambda x: f(x) * cond(x), cond),
            lambda m, n: w * _hinge_pen(_cond_mean(m, n) - tg, d), 2, kind)

    # ---- log-odds expectations -----------------------------------------
    if kind == "logit_expect":
        f, tg = cst[1], cst[2]
        w = cst[3] if len(cst) > 3 else 1.0
        lt = float(_logit(tg))
        return ConstraintTerm(_stack(f), lambda m, n: w * (_logit(m[0]) - lt) ** 2, 1, kind)

    if kind == "logit_expect_ineq":
        f, tg, w, d = cst[1], cst[2], cst[3], cst[4]
        lt = float(_logit(tg))
        return ConstraintTerm(_stack(f),
                              lambda m, n: w * _hinge_pen(_logit(m[0]) - lt, d), 1, kind)

    if kind == "logit_cond_expect":
        f, cond, tg = cst[1], cst[2], cst[3]
        w = cst[4] if len(cst) > 4 else 1.0
        lt = float(_logit(tg))
        return ConstraintTerm(
            _stack(lambda x: f(x) * cond(x), cond),
            lambda m, n: w * (_logit(_cond_mean(m, n)) - lt) ** 2, 2, kind)

    if kind == "logit_cond_expect_ineq":
        f, cond, tg, w, d = cst[1], cst[2], cst[3], cst[4], cst[5]
        lt = float(_logit(tg))
        return ConstraintTerm(
            _stack(lambda x: f(x) * cond(x), cond),
            lambda m, n: w * _hinge_pen(_logit(_cond_mean(m, n)) - lt, d), 2, kind)

    # ---- censored synthetic likelihood (softplus tails) ----------------
    if kind == "expect_ineq_nll":
        f, tg, k = cst[1], cst[2], float(cst[3])
        tau, d = float(cst[4]), cst[5]
        sgn = 1.0 if d == "le" else -1.0

        def phi(m, n):
            s = jnp.sqrt(jax.lax.stop_gradient(_var(m[1], m[0])) / k + tau * tau + _EPS)
            return jax.nn.softplus(sgn * (m[0] - tg) / s)
        return ConstraintTerm(_stack(f, lambda x: f(x) ** 2), phi, 2, kind)

    if kind == "cond_expect_ineq_nll":
        f, cond, tg, k = cst[1], cst[2], cst[3], float(cst[4])
        tau, d = float(cst[5]), cst[6]
        sgn = 1.0 if d == "le" else -1.0

        def phi(m, n):
            mu, var, _ = _cond_moments(m, n)
            s = jnp.sqrt(jax.lax.stop_gradient(var) / k + tau * tau + _EPS)
            return jax.nn.softplus(sgn * (mu - tg) / s)
        return ConstraintTerm(
            _stack(lambda x: f(x) * cond(x), cond, lambda x: f(x) ** 2 * cond(x)),
            phi, 3, kind)

    if kind == "prob_ineq_nll":
        f, tg, k = cst[1], cst[2], float(cst[3])
        d = cst[4]
        t = float(np.clip(tg, 1e-4, 1.0 - 1e-4))
        lt = float(np.log(t) - np.log1p(-t))
        a = float(np.sqrt(k * t * (1.0 - t)))
        sgn = 1.0 if d == "le" else -1.0
        return ConstraintTerm(
            _stack(f), lambda m, n: jax.nn.softplus(sgn * a * (_logit(m[0]) - lt)), 1, kind)

    if kind == "cond_prob_ineq_nll":
        f, cond, tg, k = cst[1], cst[2], cst[3], float(cst[4])
        d = cst[5]
        t = float(np.clip(tg, 1e-4, 1.0 - 1e-4))
        lt = float(np.log(t) - np.log1p(-t))
        a = float(np.sqrt(k * t * (1.0 - t)))
        sgn = 1.0 if d == "le" else -1.0
        return ConstraintTerm(
            _stack(lambda x: f(x) * cond(x), cond),
            lambda m, n: jax.nn.softplus(sgn * a * (_logit(_cond_mean(m, n)) - lt)),
            2, kind)

    # ---- synthetic likelihood (Gaussian) -------------------------------
    if kind == "expect_nll":
        f, tg, k = cst[1], cst[2], float(cst[3])
        tau = float(cst[4]) if len(cst) > 4 else 0.0
        beta = float(cst[5]) if len(cst) > 5 else 0.5

        def phi(m, n):
            var = _var(m[1], m[0])
            s2 = var / k + tau * tau + 1e-30
            r2 = (m[0] - tg) ** 2 - var / n
            nll = 0.5 * (r2 / s2 + jnp.log(s2))
            return jax.lax.stop_gradient(s2) ** beta * nll
        return ConstraintTerm(_stack(f, lambda x: f(x) ** 2), phi, 2, kind)

    if kind == "cond_expect_nll":
        f, cond, tg, k = cst[1], cst[2], cst[3], float(cst[4])
        tau = float(cst[5]) if len(cst) > 5 else 0.0
        beta = float(cst[6]) if len(cst) > 6 else 0.5

        def phi(m, n):
            mu, var, pc = _cond_moments(m, n)
            s2 = var / k + tau * tau + 1e-30
            n_eff = jnp.maximum(n * pc, 1.0)
            r2 = (mu - tg) ** 2 - var / n_eff
            nll = 0.5 * (r2 / s2 + jnp.log(s2))
            return jax.lax.stop_gradient(s2) ** beta * nll
        return ConstraintTerm(
            _stack(lambda x: f(x) * cond(x), cond, lambda x: f(x) ** 2 * cond(x)),
            phi, 3, kind)

    # ---- binomial pseudo-counts ----------------------------------------
    if kind == "prob_nll":
        f, tg, k = cst[1], cst[2], float(cst[3])
        beta = float(cst[4]) if len(cst) > 4 else 0.0
        t = float(np.clip(tg, 1e-4, 1.0 - 1e-4))

        def phi(m, n, beta_t=None):
            b = beta if beta_t is None else beta_t
            p = jnp.clip(m[0], 1e-4, 1.0 - 1e-4)
            kl = k * (t * (np.log(t) - jnp.log(p))
                      + (1.0 - t) * (np.log1p(-t) - jnp.log1p(-p)))
            if beta_t is None and not beta:
                return kl
            return jax.lax.stop_gradient(p * (1.0 - p) / k) ** b * kl
        return ConstraintTerm(_stack(f), phi, 1, kind, takes_beta=True)

    if kind == "cond_prob_nll":
        f, cond, tg, k = cst[1], cst[2], cst[3], float(cst[4])
        beta = float(cst[5]) if len(cst) > 5 else 0.0
        t = float(np.clip(tg, 1e-4, 1.0 - 1e-4))

        def phi(m, n, beta_t=None):
            b = beta if beta_t is None else beta_t
            p = jnp.clip(_cond_mean(m, n), 1e-4, 1.0 - 1e-4)
            kl = k * (t * (np.log(t) - jnp.log(p))
                      + (1.0 - t) * (np.log1p(-t) - jnp.log1p(-p)))
            if beta_t is None and not beta:
                return kl
            return jax.lax.stop_gradient(p * (1.0 - p) / k) ** b * kl
        return ConstraintTerm(_stack(lambda x: f(x) * cond(x), cond), phi, 2,
                              kind, takes_beta=True)

    # ---- dependence ----------------------------------------------------
    if kind == "cov":
        f, g, tg = cst[1], cst[2], cst[3]
        w = cst[4] if len(cst) > 4 else 1.0

        def phi(m, n):
            c = (m[2] - m[0] * m[1]) * (n / (n - 1.0))
            return w * (c - tg) ** 2
        return ConstraintTerm(_stack(f, g, lambda x: f(x) * g(x)), phi, 3, kind)

    if kind in ("corr", "corr_ineq"):
        f, g, tg = cst[1], cst[2], cst[3]
        w = cst[4] if len(cst) > 4 else 1.0
        d = cst[5] if kind == "corr_ineq" else None

        def phi(m, n):
            c = m[2] - m[0] * m[1]
            r = c / jnp.sqrt((_var(m[3], m[0]) + 1e-30) * (_var(m[4], m[1]) + 1e-30))
            return w * ((r - tg) ** 2 if d is None else _hinge_pen(r - tg, d))
        return ConstraintTerm(
            _stack(f, g, lambda x: f(x) * g(x),
                   lambda x: f(x) ** 2, lambda x: g(x) ** 2), phi, 5, kind)

    if kind in ("log_or", "log_or_ineq"):
        # log odds ratio of events f and g, optionally among samples where cond holds
        f, g, tg, w = cst[1], cst[2], cst[3], cst[4]
        d = cst[5] if kind == "log_or_ineq" else None
        extra = cst[6:] if d else cst[5:]
        cond = extra[0] if extra and extra[0] is not None else None

        def phi(m, n):
            c = m[3] if cond is not None else 1.0
            cells = jnp.maximum(jnp.stack([m[0], m[1] - m[0], m[2] - m[0], c - m[1] - m[2] + m[0]]), 0.0) + 0.5 / n
            r = jnp.log(cells[0]) + jnp.log(cells[3]) - jnp.log(cells[1]) - jnp.log(cells[2]) - tg
            # Not corrected for sampling noise: a "- variance" term rewards emptying rare cells,
            # and with small batches the fit collapses onto that.
            return w * (_hinge_pen(r, d) if d is not None else r ** 2)
        on = (lambda x: 1.0) if cond is None else cond
        cols = [lambda x: f(x) * g(x) * on(x), lambda x: f(x) * on(x), lambda x: g(x) * on(x)]
        return ConstraintTerm(_stack(*cols, *([cond] if cond is not None else [])), phi, 3 + (cond is not None), kind)

    # ---- equations ------------------------------------------------------
    if kind == "eqn_det":
        r, w = cst[1], cst[2]
        return ConstraintTerm(_stack(lambda x: r(x) ** 2),
                              lambda m, n: w * m[0], 1, kind)

    if kind == "eqn_ineq":
        r, w, d = cst[1], cst[2], cst[3]
        return ConstraintTerm(_stack(lambda x: _hinge_pen(r(x), d)),
                              lambda m, n: w * m[0], 1, kind)

    if kind == "eqn_dist":
        r, sigma, w = cst[1], cst[2], cst[3]
        s2 = sigma * sigma
        return ConstraintTerm(
            _stack(r, lambda x: r(x) ** 2),
            lambda m, n: w * ((m[0] / sigma) ** 2 + (m[1] / s2 - 1.0) ** 2), 2, kind)

    if kind == "eqn_nll":
        r, sigma, k = cst[1], float(cst[2]), float(cst[3])
        beta = float(cst[4]) if len(cst) > 4 else 0.5
        s2 = sigma * sigma

        def phi(m, n, beta_t=None):
            b = beta if beta_t is None else beta_t
            vr = _var(m[1], m[0])
            v_eff = jnp.maximum(vr, s2)
            m2 = m[0] ** 2 - vr / n
            kl = 0.5 * (s2 / v_eff + m2 / v_eff - 1.0 + jnp.log(v_eff / s2))
            return jax.lax.stop_gradient(v_eff / k) ** b * k * kl
        return ConstraintTerm(_stack(r, lambda x: r(x) ** 2), phi, 2,
                              kind, takes_beta=True)

    # ---- not expressible as a function of batch means -------------------
    if kind == "mmd":
        raise ValueError(
            "'mmd' is a degree-2 U-statistic, not a function of batch means: "
            "it has no (h, phi) form and no score-function estimator. Build it "
            "with SamplerModel._prepare and keep it on the flow backend.")

    raise ValueError(f"unknown constraint kind {kind!r}")
