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
    """``surrogate(theta, states, beta_t=None)`` whose theta-gradient is
    ``grad_theta sum_t phi_t(m_t)`` under the score-function identity.

    Mirrors ``MaxEntSolver.compile_grad``'s ``smm_potential``: the statistics
    and ``g`` come from ``states`` (constants w.r.t. theta), so only the energy
    term carries a gradient, and centring both factors gives the covariance.

    Parameters
    ----------
    energy_fn : callable ``(theta, x) -> scalar``
        Per-sample energy, the same one the solver's HMC kernel uses.
    terms : sequence of ConstraintTerm
        The compiled constraint grammar.
    """
    H, Phi = stack_terms(terms)

    def surrogate(theta, states, beta_t=None):
        n = states.shape[0]
        h = H(states)                                    # (C, J)
        m = jnp.mean(h, axis=0)                          # (J,)
        # dphi/dm at the batch moments; constant in theta, but stop_gradient
        # states that explicitly rather than relying on it.
        #
        # `m` and the covariance must refer to the SAME distribution: g is the
        # chain-rule factor at the current theta, and pairing a stale g with a
        # current-batch covariance does not estimate grad Phi(m(theta)) at all.
        # A moment EMA was tried here as variance reduction and is unsound for
        # exactly that reason -- measured on a correlation fit it inverted the
        # early gradient (penalty rising 6.7 -> 9.1 with |grad| growing 0.23 ->
        # 4.96, theta diverging) on 2 of 3 seeds, while ema=0 converged by step
        # 50. The right lever for the finite-sample bias is more chains; see
        # term_solver.fit_terms.
        g = jax.lax.stop_gradient(
            jax.grad(lambda mm: Phi(mm, n, beta_t))(m))  # (J,)
        # Centring both factors is redundant for correctness -- with same-batch
        # means E[(h-m)(e-e_bar)] == E[h(e-e_bar)] == E[(h-m)e] exactly -- but
        # it is the lower-variance form, and matches smm_potential.
        centred = h - m                                  # (C, J)
        e = jax.vmap(energy_fn, in_axes=(None, 0))(theta, states)   # (C,)
        return -jnp.einsum('j,ij,i->', g, centred, e - e.mean()) / n

    return surrogate


def build_term_grad(energy_fn: Callable, terms: Sequence) -> Callable:
    """JIT-compiled ``grad_fn(theta, states, beta_t=None) -> (n_params,)``."""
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
    """``surrogate(theta, states)`` whose theta-gradient is ``grad_theta H``.

    The entropy of an energy model is ``H = E_p[E_theta] + log Z``, and log Z
    is intractable -- but its *gradient* is not::

        grad_theta log Z    = -E[grad_theta E]
        grad_theta E_p[E]   =  E[grad_theta E] - Cov(E, grad_theta E)
        => grad_theta H     = -Cov( E_theta(x), grad_theta E_theta(x) )

    which is the same covariance estimator the constraint gradient uses, with
    the statistic being the energy itself.  The derivation nowhere assumes
    ``E`` is linear in ``theta``, so this holds for a neural energy too
    (verified against quadrature for both, to ~3e-4 relative).

    **Why this matters.** A linear energy over fixed features is a minimal
    exponential family: exactly one ``theta`` realises a given set of moments,
    so equality constraints pin the fit and it is maxent with no entropy term.
    Neither condition is general. A neural energy has many parameterisations
    realising the same moments, and a one-sided constraint leaves ``phi``
    identically flat over a region of ``theta`` -- in both cases the objective
    stops determining the answer and the fit drifts to wherever its trajectory
    lands. An explicit entropy term is what breaks the tie, exactly as
    ``entropy_reg`` does for the flow.

    Only the entropy VALUE stays out of reach (that genuinely needs log Z, so
    an ``entropy()`` readout still wants AIS or thermodynamic integration).
    The gradient -- the thing fitting actually needs -- is free.

    The surrogate is ``-(1/N) sum_i sg(E_i - E_bar) * E_i``: differentiating
    hits only the un-stopped factor, and the centred weights make the missing
    ``mean(grad E)`` term vanish, so the result is exactly the covariance.
    """
    def surrogate(theta, states):
        e = jax.vmap(energy_fn, in_axes=(None, 0))(theta, states)   # (C,)
        return -jnp.mean(jax.lax.stop_gradient(e - e.mean()) * e)
    return surrogate


def build_entropy_grad(energy_fn: Callable) -> Callable:
    """JIT-compiled ``grad_fn(theta, states) -> grad_theta H``."""
    return jax.jit(jax.grad(build_entropy_grad_surrogate(energy_fn), argnums=0))
