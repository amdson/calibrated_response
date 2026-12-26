"""Score-function gradients for arbitrary penalties on sample statistics.

``MaxEntSolver.compile_grad`` hardwires one loss -- the moment-matching
residual ``J(theta) = 1/2 ||E_theta[f] - mu||^2`` -- into its covariance
estimator, via ``delta = E_theta[f] - mu``.  Nothing about the underlying
identity requires that.  For any statistic ``h`` (differentiable in ``x`` or
not, part of the energy's features or not),

    d/dtheta  E_theta[h(x)]  =  -Cov_theta( h(x), d/dtheta E_theta(x) )

so for a loss ``L(theta) = phi(m)`` with ``m = E_theta[h(x)]``,

    grad_theta L  =  -Cov( g . h(x), grad_theta E(x) ),    g = dphi/dm

``delta`` is just the special case ``phi(m) = 1/2||m - mu||^2``, where
``dphi/dm = m - mu``.

This module builds the surrogate scalar whose ``jax.grad`` in ``theta`` is
that expression, for a list of
:class:`~calibrated_response.maxent_sampler.constraint_terms.ConstraintTerm`.
It is what lets the energy backend consume the flow's constraint grammar --
the nll kinds, the one-sided hinges, the log-odds penalties, correlations --
rather than only plain moment matching.

Two things to know before wiring this into a solver:

* ``g`` is evaluated at the *same batch* that estimates the covariance, so it
  carries the same finite-sample bias the existing estimator has. Harmless
  when ``phi`` is linear in ``m``. For a nonlinear ``phi`` -- above all a
  CONDITIONAL kind, whose ``phi`` is a ratio -- ``E[phi'(m_hat)] !=
  phi'(E[m_hat])``, and the bias scales like ``1/n_eff`` where ``n_eff`` is
  ``n_chains * P(cond)``, NOT ``n_chains``. More chains is the fix; a lagged
  or EMA'd ``m`` is not (it breaks the identity -- see ``build_term_surrogate``).
* the statistics a term requests are the moments the energy family must be
  able to *move*. The nll kinds ask for ``v`` and ``v**2``; if ``v**2`` is not
  reachable by any energy feature, ``dphi/dm`` along that coordinate is
  computed correctly and then has nothing to act on.
"""

from __future__ import annotations

from typing import Callable, Sequence

import jax
import jax.numpy as jnp


def stack_terms(terms: Sequence) -> tuple[Callable, Callable]:
    """Concatenate per-term ``(h, phi)`` into one ``(H, Phi)`` over all terms.

    Returns ``(H, Phi)`` where ``H(states) -> (C, J_total)`` stacks every
    term's statistics and ``Phi(m, n, beta_t=None) -> scalar`` sums every
    term's penalty over its own slice of ``m``.
    """
    for t in terms:
        if not t.splittable:
            raise ValueError(
                f"constraint kind {t.kind!r} has no (h, phi) form and cannot be "
                "fitted by an energy backend; keep it on the flow sampler")

    offsets, o = [], 0
    for t in terms:
        offsets.append((o, o + t.n_stats))
        o += t.n_stats
    total = o

    def H(states):
        return jnp.concatenate([t.h(states) for t in terms], axis=-1)

    def Phi(m, n, beta_t=None):
        tot = 0.0
        for t, (a, b) in zip(terms, offsets):
            sl = jax.lax.dynamic_slice(m, (a,), (b - a,))
            tot = tot + (t.phi(sl, n, beta_t) if t.takes_beta else t.phi(sl, n))
        return tot

    Phi.n_stats = total
    return H, Phi


def build_term_surrogate(energy_fn: Callable, terms: Sequence) -> Callable:
    """``surrogate(theta, states, beta_t=None, log_w=None)`` whose theta-gradient
    is ``grad_theta sum_t phi_t(m_t)`` under the score-function identity.

    Mirrors ``MaxEntSolver.compile_grad``'s ``smm_potential``: the statistics
    and ``g`` come from ``states`` (constants w.r.t. theta), so only the energy
    term carries a gradient, and centring both factors gives the covariance.
    When ``log_w`` (shape ``(C,)``) is provided, expectations and covariances
    are importance-weighted via ``softmax(log_w)``.
    """
    H, Phi = stack_terms(terms)

    def surrogate(theta, states, beta_t=None, log_w=None):
        n = states.shape[0]
        h = H(states)                                    # (C, J)
        if log_w is None:
            m = jnp.mean(h, axis=0)                      # (J,)
            g = jax.lax.stop_gradient(
                jax.grad(lambda mm: Phi(mm, n, beta_t))(m))  # (J,)
            centred = h - m                              # (C, J)
            e = jax.vmap(energy_fn, in_axes=(None, 0))(theta, states)   # (C,)
            return -jnp.einsum('j,ij,i->', g, centred, e - e.mean()) / n

        w = jax.nn.softmax(log_w)                        # (C,)
        m = jnp.einsum('i,ij->j', w, h)                  # (J,)
        n_eff = 1.0 / jnp.sum(w ** 2)
        g = jax.lax.stop_gradient(
            jax.grad(lambda mm: Phi(mm, n_eff, beta_t))(m))
        centred = h - m
        e = jax.vmap(energy_fn, in_axes=(None, 0))(theta, states)
        e_bar = jnp.dot(w, e)
        return -jnp.einsum('i,j,ij,i->', w, g, centred, e - e_bar)

    return surrogate


def build_term_grad(energy_fn: Callable, terms: Sequence) -> Callable:
    """JIT-compiled ``grad_fn(theta, states, beta_t=None, log_w=None) -> (n_params,)``."""
    surrogate = build_term_surrogate(energy_fn, terms)
    return jax.jit(jax.grad(surrogate, argnums=0))


def moments(terms: Sequence, states) -> jnp.ndarray:
    """The stacked statistics ``m = mean(H(states))`` -- what a constraint
    report reads, and what ``Phi`` scores."""
    H, _ = stack_terms(terms)
    return jnp.mean(H(states), axis=0)


def penalty(terms: Sequence, states, beta_t=None) -> jnp.ndarray:
    """``Phi(m)`` on a batch -- the scalar the energy backend is minimising."""
    H, Phi = stack_terms(terms)
    h = H(states)
    return Phi(jnp.mean(h, axis=0), h.shape[0], beta_t)


# ---------------------------------------------------------------------------
# entropy
# ---------------------------------------------------------------------------
def build_entropy_grad_surrogate(energy_fn: Callable) -> Callable:
    """``surrogate(theta, states, log_w=None)`` whose theta-gradient is ``grad_theta H``.

    The entropy of an energy model is ``H = E_p[E_theta] + log Z``, and log Z
    is intractable -- but its *gradient* is not::

        grad_theta log Z    = -E[grad_theta E]
        grad_theta E_p[E]   =  E[grad_theta E] - Cov(E, grad_theta E)
        => grad_theta H     = -Cov( E_theta(x), grad_theta E_theta(x) )

    which is the same covariance estimator the constraint gradient uses, with
    the statistic being the energy itself.  The derivation nowhere assumes
    ``E`` is linear in ``theta``, so this holds for a neural energy too.
    """
    def surrogate(theta, states, log_w=None):
        e = jax.vmap(energy_fn, in_axes=(None, 0))(theta, states)   # (C,)
        if log_w is None:
            return -jnp.mean(jax.lax.stop_gradient(e - e.mean()) * e)
        w = jax.nn.softmax(log_w)
        e_bar = jnp.dot(w, e)
        return -jnp.sum(w * jax.lax.stop_gradient(e - e_bar) * e)
    return surrogate


def build_entropy_grad(energy_fn: Callable) -> Callable:
    """JIT-compiled ``grad_fn(theta, states, log_w=None) -> grad_theta H``."""
    return jax.jit(jax.grad(build_entropy_grad_surrogate(energy_fn), argnums=0))
