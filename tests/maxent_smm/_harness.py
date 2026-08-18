"""Backend adapters + analytic maxent references.

The two solvers have different entry points -- the flow builder fits in one
call, the energy builder needs an energy function and an initial theta handed
to ``run_solver`` -- so each backend gets an adapter returning the one thing
the tests compare: an ``(N, D)`` sample matrix in ORIGINAL variable units.
"""

from __future__ import annotations

import numpy as np

_G = np.linspace(0.0, 1.0, 20001)          # quadrature grid on the unit box


# ---------------------------------------------------------------------------
# analytic maxent references (quadrature, exact to ~1e-8)
# ---------------------------------------------------------------------------
def _summarise(w: np.ndarray) -> dict:
    w = w / w.sum()
    mean = float(w @ _G)
    return {"mean": mean,
            "var": float(w @ (_G - mean) ** 2),
            "p_gt_half": float(w[_G > 0.5].sum())}


def maxent_given_mean(m: float) -> dict:
    """Max-entropy density on [0,1] with E[x] = m: p(x) ∝ exp(lam·x)."""
    lo, hi = -80.0, 80.0
    for _ in range(300):
        mid = 0.5 * (lo + hi)
        w = np.exp(mid * _G - max(mid, 0.0))
        if (w / w.sum()) @ _G < m:
            lo = mid
        else:
            hi = mid
    return _summarise(np.exp(lo * _G - max(lo, 0.0)))


def maxent_given_tail(t: float, p: float) -> dict:
    """Max-entropy density on [0,1] with P(x > t) = p: a two-level step
    (uniform on each side of the threshold, the levels set by p)."""
    w = np.where(_G > t, p / (1.0 - t), (1.0 - p) / t)
    return _summarise(w)


# ---------------------------------------------------------------------------
# backend adapters
# ---------------------------------------------------------------------------
def fit_flow(variables, estimates, *, n=40_000, steps=1500, seed=0, **builder_kw):
    """Fit the flow sampler and return (N, D) samples in original units.

    ``value_penalty="square"`` by default: the energy backend does plain
    moment matching, so the like-for-like flow comparison is the squared
    residual.  The "nll" default is a *different objective* (a synthetic
    likelihood over the same target) -- see test_flow_nll_width.
    """
    from calibrated_response.maxent_sampler import DistributionBuilder as Flow
    builder_kw.setdefault("value_penalty", "square")
    b = Flow(variables, estimates, **builder_kw)
    b.fit(steps=steps, n_samples=1024, seed=seed)
    return b.sample(n, seed=seed + 1)


def fit_ebm(variables, estimates, *, n=40_000, iterations=400, seed=0, **cfg_kw):
    """Fit the SMM energy model and return (N, D) samples in original units.

    Supplies the standard linear energy ``E(theta, x) = theta · f(x)`` and a
    zero init, which ``maxent_smm.DistributionBuilder.run_solver`` requires
    the caller to provide (unlike ``maxent_large``, whose builder owns them).
    """
    import jax.numpy as jnp
    from calibrated_response.maxent_smm.distribution_builder import (
        DistributionBuilder as Ebm,
    )
    from calibrated_response.maxent_smm.features import compile_feature_vector
    from calibrated_response.maxent_smm.maxent_solver import JAXSolverConfig

    cfg_kw.setdefault("continuous_prior", "uniform")
    # Match the flow builder's sharpness (80 under its default prob_penalty),
    # so threshold constraints mean the same thing on both sides.  The solver
    # default of 10.0 leaks badly enough to bias P(x>t) by ~0.05 -- see
    # test_default_indicator_sharpness_is_unbiased.
    cfg_kw.setdefault("indicator_sharpness", 80.0)
    cfg = JAXSolverConfig(
        num_chains=128, num_iterations=iterations, mcmc_steps_per_iteration=3,
        learning_rate=0.05, hmc_step_size=0.02, hmc_leapfrog_steps=8,
        seed=seed, **cfg_kw)
    b = Ebm(variables=variables, estimates=estimates, solver_config=cfg)
    fv = compile_feature_vector(b.feature_specs)
    b.run_solver(energy_fn=lambda th, x: jnp.dot(th, fv(x)),
                 init_theta=jnp.zeros(len(b.feature_specs)))
    return b.get_energy_model().sample_original(
        n, n_chains=128, n_warmup=300, seed=seed + 1)


BACKENDS = {"flow": fit_flow, "ebm": fit_ebm}
