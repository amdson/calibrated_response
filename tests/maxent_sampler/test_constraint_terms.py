"""``constraint_terms.build_term`` must reproduce ``SamplerModel._prepare``.

``model._prepare`` now delegates to ``constraint_terms.build_term``, so the
oracle here is ``_prepare_reference.prepare_reference`` -- a frozen snapshot
of the fused implementation as it stood before the split.  Comparing against
the live ``_prepare`` would be comparing ``build_term`` to itself.

The split re-expresses each kind as ``(h, phi)`` so an energy backend can use
the same grammar through the score-function estimator (see the
``constraint_terms`` module docstring).

Each kind is checked two ways on random batches:

1. **value** -- ``term.score(x) == _prepare(cst)(x)``.  Catches an algebra
   slip in the raw-moment rewrite (variance as ``E[v^2]-E[v]^2``, the
   conditional slice variance expansion).
2. **gradient** -- ``d/dx`` of both agree.  A value-only check passes for a
   term that accidentally stop_gradients the wrong branch, which is exactly
   the failure mode the nll kinds are built around (their whole point is the
   live gradient path through ``Var[f]``).
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from _prepare_reference import prepare_reference

from calibrated_response.maxent_sampler.constraint_terms import build_term
from calibrated_response.maxent_sampler.model import SamplerModel
from calibrated_response.tn.discretize import ContinuousVar

N, D = 512, 3


# per-sample closures over an (N, D) batch
def _f(x):                       # a bounded quantity
    return x[:, 0]


def _g(x):
    return x[:, 1]


def _cond(x):                    # a soft event, ~0.5 mass
    return jax.nn.sigmoid(8.0 * (x[:, 2] - 0.5))


def _rare_cond(x):               # a slice below one effective sample
    """mean(c) ~= 6e-4 at N=512, i.e. under the 1/N denominator floor.

    The conditional kinds floor their slice denominator at one effective
    sample; with a ~50%-mass condition that branch never runs, so the floor
    was silently uncovered until a mutation test caught it."""
    return jax.nn.sigmoid(2000.0 * (x[:, 2] - 0.9999))


def _resid(x):                   # an equation residual, centred near 0
    return x[:, 0] - x[:, 1]


# (label, constraint tuple) -- one per kind in _prepare's dispatch
CONSTRAINTS = [
    ("expect",                 ("expect", _f, 0.6, 2.0)),
    ("expect_ineq/le",         ("expect_ineq", _f, 0.4, 2.0, "le")),
    ("expect_ineq/ge",         ("expect_ineq", _f, 0.9, 2.0, "ge")),
    ("cond_expect",            ("cond_expect", _f, _cond, 0.55, 3.0)),
    ("cond_expect_ineq",       ("cond_expect_ineq", _f, _cond, 0.4, 3.0, "le")),
    ("logit_expect",           ("logit_expect", _f, 0.3, 1.5)),
    ("logit_expect_ineq",      ("logit_expect_ineq", _f, 0.2, 1.5, "le")),
    ("logit_cond_expect",      ("logit_cond_expect", _f, _cond, 0.35, 1.5)),
    ("logit_cond_expect_ineq", ("logit_cond_expect_ineq", _f, _cond, 0.25, 1.5, "ge")),
    ("expect_nll",             ("expect_nll", _f, 0.62, 4.0, 0.05, 0.5)),
    ("expect_nll/tau0",        ("expect_nll", _f, 0.62, 1.0, 0.0, 0.5)),
    ("cond_expect_nll",        ("cond_expect_nll", _f, _cond, 0.58, 4.0, 0.05, 0.5)),
    ("expect_ineq_nll",        ("expect_ineq_nll", _f, 0.45, 6.0, 0.03, "le")),
    ("cond_expect_ineq_nll",   ("cond_expect_ineq_nll", _f, _cond, 0.45, 6.0, 0.03, "ge")),
    ("prob_nll",               ("prob_nll", _cond, 0.4, 25.0)),
    ("prob_nll/beta",          ("prob_nll", _cond, 0.4, 25.0, 0.7)),
    ("cond_prob_nll",          ("cond_prob_nll", _cond, _cond, 0.6, 25.0)),
    ("prob_ineq_nll",          ("prob_ineq_nll", _cond, 0.3, 25.0, "le")),
    ("cond_prob_ineq_nll",     ("cond_prob_ineq_nll", _cond, _cond, 0.3, 25.0, "le")),
    ("cov",                    ("cov", _f, _g, 0.02, 5.0)),
    ("corr",                   ("corr", _f, _g, 0.25, 5.0)),
    ("corr_ineq",              ("corr_ineq", _f, _g, 0.10, 5.0, "le")),
    ("eqn_det",                ("eqn_det", _resid, 7.0)),
    ("eqn_ineq",               ("eqn_ineq", _resid, 7.0, "ge")),
    ("eqn_dist",               ("eqn_dist", _resid, 0.10, 7.0)),
    ("eqn_nll",                ("eqn_nll", _resid, 0.10, 8.0, 0.5)),
    # rare-slice variants: exercise the floored conditional denominator
    ("cond_expect/rare",       ("cond_expect", _f, _rare_cond, 0.55, 3.0)),
    ("cond_expect_ineq/rare",  ("cond_expect_ineq", _f, _rare_cond, 0.4, 3.0, "le")),
    ("logit_cond_expect/rare", ("logit_cond_expect", _f, _rare_cond, 0.35, 1.5)),
    ("cond_expect_nll/rare",   ("cond_expect_nll", _f, _rare_cond, 0.58, 4.0, 0.05, 0.5)),
    ("cond_expect_ineq_nll/rare",
     ("cond_expect_ineq_nll", _f, _rare_cond, 0.45, 6.0, 0.03, "ge")),
    ("cond_prob_nll/rare",     ("cond_prob_nll", _cond, _rare_cond, 0.6, 25.0)),
    ("cond_prob_ineq_nll/rare",
     ("cond_prob_ineq_nll", _cond, _rare_cond, 0.3, 25.0, "le")),
]
IDS = [c[0] for c in CONSTRAINTS]


@pytest.fixture(scope="module")
def batch():
    rng = np.random.default_rng(0)
    return jnp.asarray(rng.random((N, D)), jnp.float32)


@pytest.mark.parametrize("label,cst", CONSTRAINTS, ids=IDS)
def test_term_score_matches_prepare(label, cst, batch):
    """phi(mean(h(x))) reproduces the fused scorer."""
    ref = float(prepare_reference(cst)(batch))
    got = float(build_term(cst).score(batch))
    assert np.isfinite(got), f"{label}: non-finite {got}"
    np.testing.assert_allclose(got, ref, rtol=2e-4, atol=2e-6,
                               err_msg=f"{label}: {got} vs _prepare {ref}")


@pytest.mark.parametrize("label,cst", CONSTRAINTS, ids=IDS)
def test_term_gradient_matches_prepare(label, cst, batch):
    """Gradients w.r.t. the samples agree -- pins stop_gradient placement.

    The flow differentiates theta -> x -> score, so d(score)/dx is the whole
    chain the two implementations must share.  A misplaced stop_gradient
    leaves values identical and gradients different.
    """
    ref_fn = prepare_reference(cst)
    term = build_term(cst)
    gr = jax.grad(lambda z: ref_fn(z))(batch)
    gg = jax.grad(lambda z: term.score(z))(batch)

    scale = float(jnp.linalg.norm(gr)) + 1e-8
    err = float(jnp.linalg.norm(gg - gr)) / scale
    assert err < 5e-3, (
        f"{label}: gradient mismatch, relative error {err:.2e} "
        f"(|ref|={scale:.3e}, |got|={float(jnp.linalg.norm(gg)):.3e})")


@pytest.mark.parametrize("label,cst", CONSTRAINTS, ids=IDS)
def test_dphi_dm_is_the_chain_rule_factor(label, cst, batch):
    """``dphi/dm`` composed with ``dm/dx`` reconstructs ``d(score)/dx``.

    This is the identity the energy backend relies on: it never differentiates
    through the samples, it multiplies the per-sample statistics ``h`` by
    ``dphi/dm`` and forms a covariance.  If this fails, the split is not a
    valid factorisation of the penalty.
    """
    term = build_term(cst)
    m = term.moments(batch)
    g = term.dphi_dm(m, batch.shape[0])
    assert g.shape == (term.n_stats,), f"{label}: dphi/dm shape {g.shape}"

    # d(score)/dx  ==  sum_j (dphi/dm_j) * d(mean h_j)/dx
    direct = jax.grad(lambda z: term.score(z))(batch)
    via = jax.grad(
        lambda z: jnp.dot(jax.lax.stop_gradient(g),
                          jnp.mean(term.h(z), axis=0)))(batch)
    scale = float(jnp.linalg.norm(direct)) + 1e-8
    err = float(jnp.linalg.norm(via - direct)) / scale
    assert err < 5e-3, f"{label}: chain-rule mismatch, relative error {err:.2e}"


def test_mmd_is_rejected_with_an_explanation():
    """mmd has no (h, phi) form; build_term must say so rather than produce a
    silently wrong term."""
    with pytest.raises(ValueError, match="U-statistic"):
        build_term(("mmd", (0, 1), np.zeros((10, 2), np.float32), 1.0))


def test_every_prepare_kind_is_covered():
    """Guard against a kind being added to _prepare without a term.

    Parses the dispatch in _prepare so a new `if kind == "..."` branch fails
    here until it is either implemented in build_term or explicitly excluded.
    """
    import re
    import inspect
    src = inspect.getsource(SamplerModel._prepare)
    kinds = set(re.findall(r'if kind == "([a-z_]+)"', src))
    covered = {c[1][0] for c in CONSTRAINTS} | {"mmd"}
    missing = kinds - covered
    assert not missing, f"kinds in _prepare with no ConstraintTerm coverage: {sorted(missing)}"
