"""Solvers under test.  ``ENGINES[name](world, estimates, seed) -> dict(x=samples, w=weights or None, fit=s, sample=s, ...)``.

Every solver is told the same thing: the variables and the list of estimates.
Override any setting from the command line: ``--engine "flow:steps=1000,lr=.002"``.
"""
from __future__ import annotations

import time

import numpy as np

from calibrated_response.models.query import ConditionalProbabilityEstimate, EqualityProposition, OddsRatioEstimate, ProbabilityEstimate

from .world import World, expit, logit

DRAWS = 200_000


def _timed(build, draw):
    t = time.time(); f = build(); t1 = time.time(); x = np.asarray(draw(f)); return dict(x=x, w=None, fit=t1 - t, sample=time.time() - t1), f


# ---------------------------------------------------------------- energy models
def gibbs(world, estimates, seed=0, draws=DRAWS, outliers=0., link_prior=False, **kw):
    """``maxent_gibbs``: exact one-variable-at-a-time resampling, closed-form updates."""
    from calibrated_response.maxent_gibbs import fit
    out, f = _timed(lambda: fit(world.variables, estimates, seed=seed, outliers=outliers, link_prior=link_prior, **kw), lambda f: f.sample(draws)); out["skipped"] = len(f.problem.skipped); return out


def smm(world, estimates, seed=0, draws=DRAWS, value_penalty="square", **kw):
    """``maxent_smm.fit_terms``: gradient steps on the energy, sampled by ``sampler="hmc"`` or ``"mixed"``."""
    from calibrated_response.maxent_smm.term_solver import fit_terms
    out, (_, info) = _timed(lambda: fit_terms(world.variables, estimates, seed=seed, value_penalty=value_penalty, **kw), lambda f: f[1]["sample"](draws)); out["skipped"] = len(info["skipped"]); return out


# ---------------------------------------------------------------- flow
def flow(world, estimates, seed=0, draws=DRAWS, steps=3000, lr=1e-3, n_samples=2048, value_penalty="square", anneal_phases=8, **kw):
    """``maxent_sampler``: an invertible network trained to satisfy the statements at maximum entropy."""
    from calibrated_response.maxent_sampler.distribution_builder import DistributionBuilder
    b = DistributionBuilder(world.variables, estimates, value_penalty=value_penalty, **kw)
    out, _ = _timed(lambda: b.fit(steps=steps, lr=lr, n_samples=n_samples, seed=seed, anneal_phases=anneal_phases), lambda _: np.concatenate([b.sample(50_000, seed=s) for s in range(-(-draws // 50_000))]))
    out["skipped"] = len(b.skipped); return out


# ---------------------------------------------------------------- references
def levels(world, estimates, seed=0, draws=DRAWS):
    """Ignore every link: independent facts at their stated rates (cutoffs on one number stay ordered)."""
    r = np.random.default_rng(seed); g = world.graph; p = np.array([e.probability for e in estimates[:len(g.events)]]); x = np.empty((draws, g.n_vars), np.float32)
    for v in range(g.n_vars):
        ev = np.flatnonzero(g.ev_var == v); u = r.random(draws)
        if not g.is_number[v]:
            x[:, v] = u < p[ev[0]]; continue
        cuts = [0.] + [g.events[e][1] for e in ev] + [100.]; above = np.concatenate([[1.], np.minimum.accumulate(p[ev]), [0.]]); x[:, v] = np.interp(-u, -above, cuts)
    return dict(x=x, w=None, fit=0., sample=0., skipped=0)


def exact(world, estimates, seed=0, iters=4000):
    """The true minimiser of ``penalties - entropy`` by listing every state (yes/no facts only, up to ~16).

    Written independently of the solvers, with the penalties they document.
    The problem is not convex (a conditional statement can be met by making its
    condition vanish), so it is solved from two starts; ``gap`` is how much their
    objectives differ, in nats.
    """
    from scipy.optimize import minimize
    n = world.graph.n_vars
    if world.graph.is_number.any() or n > 16:
        raise ValueError("exact maxent needs a small yes/no world")
    X = (np.arange(2 ** n)[:, None] >> np.arange(n)) & 1; pos = {v: i for i, v in enumerate(world.names)}
    ind = lambda props: np.prod([X[:, pos[p.variable]] == p.value for p in props], axis=0).astype(float); H, prob, odds = [], [], []

    def stat(props):
        H.append(ind(props)); return len(H) - 1
    for e in estimates:
        if isinstance(e, OddsRatioEstimate):
            a, b = e.proposition_a, e.proposition_b; odds.append((stat([a, b]), stat([a]), stat([b]), np.log(e.odds_ratio), 1 / (2 * e.sd ** 2)))
        else:
            c = list(getattr(e, "conditions", None) or []); t = np.clip(e.probability, 1e-4, 1 - 1e-4); prob.append((stat([e.proposition] + c), stat(c) if c else -1, t, min(1e4, 1 / (e.sd ** 2 * t * (1 - t)))))
    H = np.stack(H, 1); pr = np.array(prob); od = np.array(odds).reshape(-1, 5); ia, ib = pr[:, 0].astype(int), pr[:, 1].astype(int); t, k = pr[:, 2], pr[:, 3]; o = od[:, :3].astype(int)

    def penalty(m):
        """-> value, gradient in the statistics' means"""
        g = np.zeros(len(m)); mb = np.where(ib >= 0, m[ib], 1.); p = np.clip(m[ia] / np.maximum(mb, 1e-12), 1e-9, 1 - 1e-9)
        val = (k * (t * np.log(t / p) + (1 - t) * np.log((1 - t) / (1 - p)))).sum(); d = k * (p - t) / (p * (1 - p)) / np.maximum(mb, 1e-12)
        np.add.at(g, ia, d); np.add.at(g, ib[ib >= 0], (-d * p)[ib >= 0])
        if len(od):
            ab, a, b = m[o[:, 0]], m[o[:, 1]], m[o[:, 2]]; c = np.maximum(np.stack([ab, 1 - a - b + ab, a - ab, b - ab]), 1e-12); r = np.log(c[0] * c[1] / c[2] / c[3]) - od[:, 3]; val += (od[:, 4] * r * r).sum(); d = 2 * od[:, 4] * r
            np.add.at(g, o[:, 0], d * (1 / c).sum(0)); np.add.at(g, o[:, 1], -d * (1 / c[1] + 1 / c[2])); np.add.at(g, o[:, 2], -d * (1 / c[1] + 1 / c[3]))
        return val, g
    U, S, _ = np.linalg.svd(H - H.mean(0), full_matrices=False); basis = U[:, S > 1e-8 * S[0]] * len(H) ** .5   # the energy lives in this space; whitening it makes L-BFGS quick

    def loss(c):
        z = basis @ c; z -= z.max(); q = np.exp(z); q /= q.sum(); lq = np.log(np.maximum(q, 1e-300)); val, g = penalty(q @ H); f = H @ g + lq; f = f - q @ f
        return val + q @ lq, basis.T @ (q * f)
    s = time.time(); z0 = X @ logit(np.clip([e.probability for e in estimates[:n]], .01, .99)); warm = basis.T @ (z0 - z0.mean()) / len(H)   # second start: independent facts at their stated rates (the first n estimates)
    tries = [minimize(loss, c, jac=True, method="L-BFGS-B", options=dict(maxiter=iters, maxfun=2 * iters, ftol=1e-15, gtol=1e-9, maxcor=40)) for c in (np.zeros(basis.shape[1]), warm)]
    best = min(tries, key=lambda r: r.fun); z = basis @ best.x; q = np.exp(z - z.max()); q /= q.sum()
    return dict(x=X.astype(np.float32), w=q, fit=time.time() - s, sample=0., skipped=0, gap=float(abs(tries[0].fun - tries[1].fun)), objective=float(best.fun))


ENGINES = {"levels": levels, "exact": exact, "gibbs": gibbs,
           "hmc": lambda *a, **k: smm(*a, **{"sampler": "hmc", **k}), "mixed": lambda *a, **k: smm(*a, **{"sampler": "mixed", **k}), "flow": flow}


def run(spec, world: World, estimates, seed=0):
    """``spec``: an engine name, optionally with settings, e.g. ``"mixed:steps=200,n_chains=2048"``."""
    import ast
    name, _, opts = spec.partition(":")

    def value(s):
        try:
            return ast.literal_eval(s)
        except (ValueError, SyntaxError):
            return s
    return ENGINES[name](world, estimates, seed=seed, **{k: value(v) for k, v in (o.split("=") for o in opts.split(",") if o)})
