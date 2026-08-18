"""FROZEN reference implementation of the constraint grammar. DO NOT EDIT.

A verbatim snapshot of ``SamplerModel._prepare`` as it stood before
``constraint_terms.build_term`` took over (commit 72df956 + working tree).
It exists solely as a test oracle: ``model._prepare`` now delegates to
``build_term``, so without this snapshot the equivalence test in
``test_constraint_terms.py`` would be comparing the new implementation to
itself.

If a constraint kind's *semantics* are deliberately changed, this file does
not get updated -- the equivalence test is expected to fail, and the right
response is to delete the affected case from the reference with a note, not
to re-sync it.

The ``mmd`` branch is omitted: it needs ``self`` for kernel bandwidths and has
no (h, phi) form, so it never routed through ``build_term``.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

_EPS = 1e-30


def _logit(p):
    p = jnp.clip(p, 1e-4, 1.0 - 1e-4)
    return jnp.log(p) - jnp.log1p(-p)


def _hinge_pen(resid, direction: str):
    if direction == "le":
        return jax.nn.relu(resid) ** 2
    if direction == "ge":
        return jax.nn.relu(-resid) ** 2
    raise ValueError(direction)


def prepare_reference(cst):
    """Turn one constraint tuple into a scoring closure ``score(x) -> scalar``."""
    kind = cst[0]
    if kind == "expect":
        f, tg = cst[1], cst[2]
        w = cst[3] if len(cst) > 3 else 1.0
        return lambda x: w * (jnp.mean(f(x)) - tg) ** 2
    if kind == "expect_ineq":
        # One-sided E[f(x)] <= / >= target (see _hinge_pen).
        f, tg, w, direction = cst[1], cst[2], cst[3], cst[4]
        return lambda x: w * _hinge_pen(jnp.mean(f(x)) - tg, direction)
    if kind == "cond_expect":
        f, cond, tg = cst[1], cst[2], cst[3]
        w = cst[4] if len(cst) > 4 else 1.0
        def score(x):
            c = cond(x)
            num = jnp.mean(f(x) * c)
            den = jnp.maximum(jnp.mean(c), 1.0 / c.shape[0])
            return w * (num / den - tg) ** 2
        return score
    if kind == "cond_expect_ineq":
        f, cond, tg, w, direction = cst[1], cst[2], cst[3], cst[4], cst[5]
        def score(x):
            c = cond(x)
            num = jnp.mean(f(x) * c)
            den = jnp.maximum(jnp.mean(c), 1.0 / c.shape[0])
            return w * _hinge_pen(num / den - tg, direction)
        return score
    if kind == "logit_expect":
        # Probability belief penalised in LOG-ODDS: an absolute-scale
        # penalty gives a tail target (p = 0.02, sd = 0.05) several-x
        # odds of nearly-free slack, which the entropy term spends
        # inflating rare events toward 0.5. Log-odds slack is
        # multiplicative, uniform at every probability level.
        f, tg = cst[1], cst[2]
        w = cst[3] if len(cst) > 3 else 1.0
        lt = _logit(tg)
        return lambda x: w * (_logit(jnp.mean(f(x))) - lt) ** 2
    if kind == "logit_expect_ineq":
        # One-sided probability bound penalised in log-odds. "le" keeps the
        # hinge in the same monotone space as the equality logit penalty, so
        # the ceiling stays uniform in odds across the scale.
        f, tg, w, direction = cst[1], cst[2], cst[3], cst[4]
        lt = _logit(tg)
        return lambda x: w * _hinge_pen(_logit(jnp.mean(f(x))) - lt, direction)
    if kind == "logit_cond_expect":
        f, cond, tg = cst[1], cst[2], cst[3]
        w = cst[4] if len(cst) > 4 else 1.0
        lt = _logit(tg)
        def score(x):
            c = cond(x)
            num = jnp.mean(f(x) * c)
            den = jnp.maximum(jnp.mean(c), 1.0 / c.shape[0])
            return w * (_logit(num / den) - lt) ** 2
        return score
    if kind == "logit_cond_expect_ineq":
        f, cond, tg, w, direction = cst[1], cst[2], cst[3], cst[4], cst[5]
        lt = _logit(tg)
        def score(x):
            c = cond(x)
            num = jnp.mean(f(x) * c)
            den = jnp.maximum(jnp.mean(c), 1.0 / c.shape[0])
            return w * _hinge_pen(_logit(num / den) - lt, direction)
        return score
    if kind == "expect_ineq_nll":
        # Censored synthetic likelihood: the one-sided belief is *one
        # censored observation* of the k-draw mean statistic ("the mean
        # of k draws came in <= target"; "ge" mirrors), scored as
        #   -log sigmoid(-z) = softplus(z),
        #   z = (m - tg) / sqrt(sg(var)/k + tau²).
        # ~0 while satisfied (the hinge's free-while-true property),
        # smoothed around the kink at the statistic's own noise scale,
        # and *linear* in deep violation — each bound's pull saturates
        # at 1/s, so a jointly-infeasible belief set settles by relative
        # confidence instead of the quadratic hinge's corner collapse.
        # The scale is fully stop_gradiented (all-or-nothing rule):
        # unlike expect_nll there is no ½log s² Occam term charging for
        # width, so a live var here would be a free inflate-to-escape
        # channel, not a priced belief.
        f, tg, k = cst[1], cst[2], float(cst[3])
        tau, direction = float(cst[4]), cst[5]
        sgn = 1.0 if direction == "le" else -1.0
        def score(x):
            v = f(x)
            m = jnp.mean(v)
            var = jnp.mean((v - m) ** 2)
            s = jnp.sqrt(jax.lax.stop_gradient(var) / k
                         + tau * tau + _EPS)
            return jax.nn.softplus(sgn * (m - tg) / s)
        return score
    if kind == "cond_expect_ineq_nll":
        # Conditional censored synthetic likelihood: same statistic on
        # the conditional slice ("worth k observations of the slice" —
        # P(cond) never scales the strength, matching cond_expect_nll),
        # with the floored-denominator slice moments and live pc.
        f, cond, tg, k = cst[1], cst[2], cst[3], float(cst[4])
        tau, direction = float(cst[5]), cst[6]
        sgn = 1.0 if direction == "le" else -1.0
        def score(x):
            v, c = f(x), cond(x)
            denom = jnp.maximum(jnp.mean(c), 1.0 / c.shape[0])
            m = jnp.mean(v * c) / denom
            var = jnp.mean((v - m) ** 2 * c) / denom
            s = jnp.sqrt(jax.lax.stop_gradient(var) / k
                         + tau * tau + _EPS)
            return jax.nn.softplus(sgn * (m - tg) / s)
        return score
    if kind == "prob_ineq_nll":
        # Censored binomial pseudo-counts: "the k-draw rate came in <=
        # target" as one censored observation in log-odds, standardised
        # by the Fisher scale sd[logit p̂] = 1/sqrt(k·t(1-t)) — so the
        # ceiling stays uniform in odds (like logit_expect_ineq) but the
        # violation tail is linear with bounded pull sqrt(k·t(1-t)),
        # and the kink is smoothed at the pseudo-count's own noise.
        f, tg, k = cst[1], cst[2], float(cst[3])
        direction = cst[4]
        t = float(np.clip(tg, 1e-4, 1.0 - 1e-4))
        lt = float(np.log(t) - np.log1p(-t))
        a = float(np.sqrt(k * t * (1.0 - t)))
        sgn = 1.0 if direction == "le" else -1.0
        return lambda x: jax.nn.softplus(
            sgn * a * (_logit(jnp.mean(f(x))) - lt))
    if kind == "cond_prob_ineq_nll":
        # Conditional variant: "k Bernoulli draws *within the slice*"
        # (P(cond) never scales the strength, matching cond_prob_nll),
        # slice rate floored at one effective sample.
        f, cond, tg, k = cst[1], cst[2], cst[3], float(cst[4])
        direction = cst[5]
        t = float(np.clip(tg, 1e-4, 1.0 - 1e-4))
        lt = float(np.log(t) - np.log1p(-t))
        a = float(np.sqrt(k * t * (1.0 - t)))
        sgn = 1.0 if direction == "le" else -1.0
        def score(x):
            c = cond(x)
            denom = jnp.maximum(jnp.mean(c), 1.0 / c.shape[0])
            p = jnp.mean(f(x) * c) / denom
            return jax.nn.softplus(sgn * a * (_logit(p) - lt))
        return score
    if kind == "expect_nll":
        # Synthetic-likelihood mean constraint (Wood 2010): the target is
        # modelled as the mean of k draws from the fitted distribution,
        #   target ~ N(E[f], Var[f]/k + tau²),
        # and this scores its negative log-likelihood.  Unlike "expect",
        # the model's own Var[f] carries gradient: agreeing targets buy a
        # ½log-var shrink, while targets the mean cannot reach are cheapest
        # to explain by inflating Var[f] — conflicting estimates become
        # width instead of a silently-averaged tight fit.  ``k`` is the
        # unitless strength ("effective observation count"); ``tau`` floors
        # the implied noise sd, bounding the 1/var mean-gradient and capping
        # how far a single conflict can inflate the fit; ``beta`` is the
        # β-NLL exponent (Seitzer et al. 2022) — the NLL is scaled by
        # sg(Var/k + tau²)^β, so β=1 restores a constant-weight mean
        # gradient (no variance death spiral) while every β keeps the
        # width-seeking gradient path through Var.
        f, tg, k = cst[1], cst[2], float(cst[3])
        tau = float(cst[4]) if len(cst) > 4 else 0.0
        beta = float(cst[5]) if len(cst) > 5 else 0.5
        def score(x):
            v = f(x)
            m, var = jnp.mean(v), jnp.var(v)
            s2 = var / k + tau * tau + _EPS
            # debias: E[(m - tg)²] = (mu - tg)² + Var/N over the batch
            r2 = (m - tg) ** 2 - var / v.shape[0]
            nll = 0.5 * (r2 / s2 + jnp.log(s2))
            return jax.lax.stop_gradient(s2) ** beta * nll
        return score
    if kind == "cond_expect_nll":
        # Conditional synthetic likelihood: tg ~ N(mu_cond, var_cond/k
        # + tau²).  The likelihood depends only on the *conditional*
        # moments — "worth k observations of the slice" — so P(cond)
        # never scales the strength.  Every pc factor below is Monte
        # Carlo estimator bookkeeping and carries live gradients: the
        # −var/n_eff debias then cancels (in expectation) the spurious
        # ∇[var/(N·pc)] hidden in ∇(m − tg)², same as expect_nll.  Mass
        # may shift in/out of the condition, but only via the membership
        # gradients of the slice moments, priced against entropy.
        f, cond, tg, k = cst[1], cst[2], cst[3], float(cst[4])
        tau = float(cst[5]) if len(cst) > 5 else 0.0
        beta = float(cst[6]) if len(cst) > 6 else 0.5
        def score(x):
            v, c = f(x), cond(x)
            N = v.shape[0]
            pc = jnp.mean(c)
            denom = jnp.maximum(pc, 1.0 / N)
            m = jnp.mean(v * c) / denom
            var = jnp.mean((v - m) ** 2 * c) / denom
            s2 = var / k + tau * tau + _EPS
            n_eff = jnp.maximum(N * pc, 1.0)
            r2 = (m - tg) ** 2 - var / n_eff
            nll = 0.5 * (r2 / s2 + jnp.log(s2))
            return jax.lax.stop_gradient(s2) ** beta * nll
        return score
    if kind == "prob_nll":
        # Binomial pseudo-count constraint: the target is the empirical
        # rate of k Bernoulli draws, scored as k·KL(target ‖ E[f]) (the
        # binomial NLL minus its value at p = target, so a matched
        # constraint scores 0).  Exact — no CLT, no variance denominator:
        # curvature k/(p(1-p)) is bounded by the clip, and conflicting
        # targets resolve toward the max-variance p between them, so the
        # Gaussian kinds' beta/tau machinery is unnecessary here.
        # Optional ``beta``: likelihood tempering on the same footing as
        # expect_nll/eqn_nll -- the score is scaled by sg(p(1-p)/k)^beta,
        # the variance of the k-sample binomial mean.  beta=0 (default)
        # is the plain k*KL; beta=1 cancels k entirely (unit-strength
        # residual, incapable of dominating the entropy term).  Annealing
        # beta 1 -> 0 during fitting is an AUTOMATIC per-constraint
        # warmup: each constraint's strength ramps over a range set by
        # its own k and variance (power-posterior / homotopy
        # continuation), so stiff near-impossibility constraints get a
        # long ramp and mild marginals barely move -- no per-term
        # schedule to hand-tune.
        # The score also accepts a traced runtime override ``beta_t``
        # (marked via ``score.takes_beta``): constraint_loss passes it
        # when built with a per-step ``beta_schedule``, superseding the
        # baked value.  ``s ** 0.0 == 1.0`` so a schedule ending at 0
        # lands exactly on the plain k*KL.
        f, tg, k = cst[1], cst[2], float(cst[3])
        beta = float(cst[4]) if len(cst) > 4 else 0.0
        t = float(np.clip(tg, 1e-4, 1.0 - 1e-4))
        def score(x, beta_t=None):
            b = beta if beta_t is None else beta_t
            p = jnp.clip(jnp.mean(f(x)), 1e-4, 1.0 - 1e-4)
            kl = k * (t * (np.log(t) - jnp.log(p))
                      + (1.0 - t) * (np.log1p(-t) - jnp.log1p(-p)))
            if beta_t is None and not beta:
                return kl
            return jax.lax.stop_gradient(p * (1.0 - p) / k) ** b * kl
        score.takes_beta = True
        return score
    if kind == "cond_prob_nll":
        # Conditional binomial pseudo-counts: "k Bernoulli draws *within
        # the slice*", so P(cond) never scales the strength (same
        # semantics as cond_expect_nll).  The slice-rate denominator is
        # floored at one effective sample.  beta / traced beta_t temper
        # exactly as in prob_nll.
        f, cond, tg, k = cst[1], cst[2], cst[3], float(cst[4])
        beta = float(cst[5]) if len(cst) > 5 else 0.0
        t = float(np.clip(tg, 1e-4, 1.0 - 1e-4))
        def score(x, beta_t=None):
            b = beta if beta_t is None else beta_t
            c = cond(x)
            denom = jnp.maximum(jnp.mean(c), 1.0 / c.shape[0])
            p = jnp.clip(jnp.mean(f(x) * c) / denom, 1e-4, 1.0 - 1e-4)
            kl = k * (t * (np.log(t) - jnp.log(p))
                      + (1.0 - t) * (np.log1p(-t) - jnp.log1p(-p)))
            if beta_t is None and not beta:
                return kl
            return (jax.lax.stop_gradient(p * (1.0 - p) / k) ** b
                    * kl)
        score.takes_beta = True
        return score
    if kind == "cov":
        # Centred second moment: targets the *dependence* directly, invariant
        # to mean shifts — unlike ("expect", product(i,j), t), which a maxent
        # fit will happily satisfy by moving means (cheaper in entropy).
        f, g, tg = cst[1], cst[2], cst[3]
        w = cst[4] if len(cst) > 4 else 1.0
        def score(x):
            a, b = f(x), g(x)
            n = a.shape[0]
            c = (jnp.mean(a * b) - jnp.mean(a) * jnp.mean(b)) * (n / (n - 1.0))
            return w * (c - tg) ** 2
        return score
    if kind == "corr":
        # Scale-free version of "cov": target the Pearson correlation.
        f, g, tg = cst[1], cst[2], cst[3]
        w = cst[4] if len(cst) > 4 else 1.0
        def score(x):
            a, b = f(x), g(x)
            c = jnp.mean(a * b) - jnp.mean(a) * jnp.mean(b)
            r = c / jnp.sqrt((jnp.var(a) + _EPS) * (jnp.var(b) + _EPS))
            return w * (r - tg) ** 2
        return score
    if kind == "corr_ineq":
        # One-sided Corr(f, g) <= / >= target.
        f, g, tg, w, direction = cst[1], cst[2], cst[3], cst[4], cst[5]
        def score(x):
            a, b = f(x), g(x)
            c = jnp.mean(a * b) - jnp.mean(a) * jnp.mean(b)
            r = c / jnp.sqrt((jnp.var(a) + _EPS) * (jnp.var(b) + _EPS))
            return w * _hinge_pen(r - tg, direction)
        return score
    if kind == "eqn_det":
        # Deterministic identity lhs = rhs: drive the residual to zero.
        # r(x) is a per-sample residual closure (see maxent_sampler.equations).
        g, w = cst[1], cst[2]
        return lambda x: w * jnp.mean(g(x) ** 2)
    if kind == "eqn_ineq":
        # Inequality lhs > rhs ("ge") / lhs < rhs ("le"): a one-sided
        # constraint on the same residual. Unlike eqn_det/eqn_dist this
        # restricts the *support* rather than matching moments, so maxent
        # spreads over the whole allowed region instead of hugging a line;
        # 1/sqrt(2w) is the width over which the boundary softens.
        g, w, direction = cst[1], cst[2], cst[3]
        return lambda x: w * jnp.mean(_hinge_pen(g(x), direction))
    if kind == "eqn_dist":
        # Noisy identity lhs = rhs + N(0, sigma): match the residual's first
        # two moments (mean 0, variance sigma**2). Maxent completes the pair
        # to a Gaussian residual ~independent of the rhs variables. Both
        # moments are low-variance sample means -> good signal at N~few-k.
        g, sigma, w = cst[1], cst[2], cst[3]
        s2 = sigma * sigma
        def score(x):
            r = g(x)
            return w * ((jnp.mean(r) / sigma) ** 2
                        + (jnp.mean(r * r) / s2 - 1.0) ** 2)
        return score
    if kind == "eqn_nll":
        # Synthetic-likelihood equation belief: "an informant saw the
        # identity hold on k data points with residual scatter <= sigma".
        # Their report is the sufficient statistics of k Gaussian residual
        # draws (mean 0, variance sigma²), whose NLL under the model's
        # actual residual moments (mu_r, v_r) is
        #   k · KL( N(0, sigma²) ‖ N(mu_r, v_r) ).
        # The variance side is one-sided: believing an equation means
        # "residual *at most* sigma", so a residual tighter than sigma is
        # free — implemented as v_eff = max(v_r, sigma²), which reduces the
        # KL to the plain mean term mu_r²/(2 sigma²) below the floor and
        # doubles as the tau floor (bounded 1/v gradients).  Above the
        # floor the k·log(v_eff/sigma²) term prices the escape: conflicts
        # with other constraints resolve by loosening the equation instead
        # of silently distorting marginals.  beta as in expect_nll; like
        # prob_nll it also accepts a traced runtime override ``beta_t``
        # (marked via ``score.takes_beta``) so a per-step beta_schedule
        # anneals equation stiffness on the same footing as the
        # pseudo-count kinds.
        g, sigma, k = cst[1], float(cst[2]), float(cst[3])
        beta = float(cst[4]) if len(cst) > 4 else 0.5
        s2 = sigma * sigma
        def score(x, beta_t=None):
            b = beta if beta_t is None else beta_t
            r = g(x)
            mu, vr = jnp.mean(r), jnp.var(r)
            v_eff = jnp.maximum(vr, s2)
            # debias: E[mu_hat²] = mu² + v_r/N over the batch
            m2 = mu ** 2 - vr / r.shape[0]
            kl = 0.5 * (s2 / v_eff + m2 / v_eff - 1.0
                        + jnp.log(v_eff / s2))
            # β-scale by the k-sample mean's variance v_eff/k (the analog
            # of expect_nll's s², floored at σ²/k) so the two kinds price
            # their escapes on the same footing.
            return jax.lax.stop_gradient(v_eff / k) ** b * k * kl
        score.takes_beta = True
        return score
    raise ValueError(f"unknown constraint kind {kind!r}")
