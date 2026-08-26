"""Stress test: #SAT (model counting) through the ``maxent_smm`` solver.

Encodes a random k-CNF instance as a MaxEnt problem: each clause becomes a
``SoftClauseFeature`` (soft indicator that the clause is *violated*) with
target expectation 0.  The maxent distribution subject to "no clause is
violated" is the uniform distribution over satisfying assignments, so its
marginals are the (#P-hard) solution-set marginals and its support size is
the model count.

Two count estimators are read off the fitted energy model and compared with
brute-force enumeration:

* **perplexity** -- ``exp(H)`` of the empirical distribution over discretised
  assignments (orthants).  Equals the model count exactly when the sampler is
  uniform over solutions; degrades gracefully otherwise.
* **JVV chain** -- Jerrum-Valiant-Vazirani self-reducibility:
  ``#SAT = prod_i 1 / P(x_i = v_i | x_<i = v_<i, SAT)`` for any satisfying
  ``v``.  Each factor is a marginal of a *reduced* instance (prefix
  substituted, clauses simplified), so it costs one solver fit per variable.

This is deliberately not an efficient way to count models; the point is to
see where the continuous relaxation + HMC + moment matching break.

Usage::

    python examples/maxent_smm_sat_count.py --n 8 --m 14 --seed 1
    python examples/maxent_smm_sat_count.py --n 8 --m 14 --sharpness 10 40 80
"""

from __future__ import annotations

import argparse
import itertools
import time
from typing import Sequence

import jax
import jax.numpy as jnp
import numpy as np

from calibrated_response.maxent_smm import (
    DistributionBuilder,
    JAXSolverConfig,
    SoftClauseFeature,
    compile_feature_vector,
)
from calibrated_response.models.variable import BinaryVariable

Clause = tuple[tuple[int, bool], ...]          # ((var_idx, positive), ...)


# ---------------------------------------------------------------------------
# SAT instance utilities
# ---------------------------------------------------------------------------

def random_ksat(n: int, m: int, k: int, rng: np.random.Generator) -> list[Clause]:
    clauses = []
    for _ in range(m):
        vars_ = rng.choice(n, size=k, replace=False)
        clauses.append(tuple((int(v), bool(rng.integers(2))) for v in vars_))
    return clauses


def clause_str(c: Clause) -> str:
    return "(" + " v ".join(("" if pos else "~") + f"x{v}" for v, pos in c) + ")"


def is_sat(assign: np.ndarray, clauses: Sequence[Clause]) -> bool:
    return all(any(bool(assign[v]) == pos for v, pos in c) for c in clauses)


def brute_force(n: int, clauses: Sequence[Clause]) -> dict:
    """Enumerate all 2^n assignments; return count, solutions, marginals."""
    sols = []
    for bits in itertools.product([0, 1], repeat=n):
        a = np.array(bits, dtype=np.int8)
        if is_sat(a, clauses):
            sols.append(a)
    sols = np.array(sols, dtype=np.int8).reshape(-1, n)
    marg = sols.mean(axis=0) if len(sols) else np.full(n, np.nan)
    return {"count": len(sols), "solutions": sols, "marginals": marg}


def simplify(n: int, clauses: Sequence[Clause], fixed: dict[int, bool]):
    """Substitute ``fixed`` into ``clauses``; re-index the free variables.

    Returns ``(n_free, clauses_free, free_vars, status)`` where status is
    ``"ok"``, ``"unsat"`` (an empty clause appeared) or ``"trivial"`` (no
    clauses remain -- every assignment of the free vars satisfies).
    """
    free_vars = [v for v in range(n) if v not in fixed]
    remap = {v: i for i, v in enumerate(free_vars)}
    out: list[Clause] = []
    for c in clauses:
        satisfied, lits = False, []
        for v, pos in c:
            if v in fixed:
                if fixed[v] == pos:
                    satisfied = True
                    break
            else:
                lits.append((remap[v], pos))
        if satisfied:
            continue
        if not lits:
            return len(free_vars), [], free_vars, "unsat"
        out.append(tuple(lits))
    status = "trivial" if not out else "ok"
    return len(free_vars), out, free_vars, status


# ---------------------------------------------------------------------------
# MaxEnt encoding / fit
# ---------------------------------------------------------------------------

def fit_instance(n: int, clauses: Sequence[Clause], *, sharpness: float,
                 iterations: int, chains: int, lr: float, l2: float,
                 hmc_step: float, leapfrog: int, seed: int, verbose: bool):
    """Fit the maxent_smm energy model to ``clauses``; return (samples, info).

    ``samples`` is an ``(N, n)`` array in ``[0,1]^n``: the solver's persistent
    chain states at the end of training.  ``info["fresh"]`` holds draws from
    freshly initialised chains run under the final energy, for comparison.
    """
    variables = [BinaryVariable(name=f"x{i}", description=f"SAT variable {i}")
                 for i in range(n)]
    constraints = [(SoftClauseFeature(literals=c, sharpness=sharpness), 0.0)
                   for c in clauses]
    cfg = JAXSolverConfig(
        num_chains=chains, num_iterations=iterations,
        mcmc_steps_per_iteration=3, learning_rate=lr, l2_regularization=l2,
        grad_clip=5.0, tolerance=1e-5, hmc_step_size=hmc_step,
        hmc_leapfrog_steps=leapfrog, indicator_sharpness=sharpness,
        continuous_prior="uniform", seed=seed, verbose=verbose,
    )
    b = DistributionBuilder(variables=variables, estimates=[],
                            solver_config=cfg, extra_feature_constraints=constraints)
    fv = compile_feature_vector(b.feature_specs)
    t0 = time.time()
    _, info = b.run_solver(energy_fn=lambda th, x: jnp.dot(th, fv(x)),
                           init_theta=jnp.zeros(len(b.feature_specs)))
    info["fit_sec"] = time.time() - t0
    em = b.get_energy_model()
    info["fresh"] = em.sample(chains * 8, n_chains=chains, n_warmup=200,
                              n_steps_per_draw=3, seed=seed + 1)
    return np.asarray(info["chain_states"]), info


# ---------------------------------------------------------------------------
# Readouts
# ---------------------------------------------------------------------------

def orthant_stats(samples: np.ndarray, clauses: Sequence[Clause], bf: dict) -> dict:
    """Discretise samples to assignments and compare against brute force."""
    n = samples.shape[1]
    bits = (samples > 0.5).astype(np.int8)
    keys = bits @ (1 << np.arange(n))
    counts = np.bincount(keys, minlength=2 ** n).astype(float)
    p = counts / counts.sum()
    sat_mask = np.zeros(2 ** n, dtype=bool)
    sat_keys = bf["solutions"] @ (1 << np.arange(n))
    sat_mask[sat_keys] = True

    nz = p[p > 0]
    entropy = -(nz * np.log(nz)).sum()
    uniform = np.where(sat_mask, 1.0 / max(bf["count"], 1), 0.0)
    return {
        "p_sat": float(p[sat_mask].sum()),
        "perplexity": float(np.exp(entropy)),
        "distinct_sat_visited": int((counts[sat_mask] > 0).sum()),
        "tv_to_uniform": float(0.5 * np.abs(p - uniform).sum()),
        "marginals": bits.mean(axis=0),
        "marginal_max_abs_err": float(np.max(np.abs(bits.mean(axis=0) - bf["marginals"]))),
        "occupancy_sat": counts[sat_mask],
    }


def jvv_count(n: int, clauses: Sequence[Clause], v: np.ndarray, fit_kw: dict,
              verbose: bool) -> dict:
    """Self-reducibility chain: #SAT = prod_i 1/P(x_i = v_i | x_<i = v_<i)."""
    log_count, factors = 0.0, []
    for i in range(n):
        fixed = {j: bool(v[j]) for j in range(i)}
        n_free, cl, free_vars, status = simplify(n, clauses, fixed)
        local = free_vars.index(i)
        if status == "unsat":
            return {"count": 0.0, "factors": factors}
        if status == "trivial":
            p_i = 0.5
            src = "trivial"
        else:
            samples, _ = fit_kw["fit"](n_free, cl, seed=fit_kw["seed"] + 100 + i)
            m = float((samples[:, local] > 0.5).mean())
            p_i = m if v[i] else 1.0 - m
            src = f"fit(n={n_free}, m={len(cl)})"
        p_i = max(p_i, 1e-6)
        factors.append(p_i)
        log_count += -np.log(p_i)
        if verbose:
            print(f"    step {i}: x{i}={int(v[i])}  P={p_i:.4f}  [{src}]")
    return {"count": float(np.exp(log_count)), "factors": factors}


# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--m", type=int, default=14)
    ap.add_argument("--k", type=int, default=3)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--sharpness", type=float, nargs="+", default=[40.0])
    ap.add_argument("--iterations", type=int, default=400)
    ap.add_argument("--chains", type=int, default=1024)
    ap.add_argument("--lr", type=float, default=0.05)
    ap.add_argument("--l2", type=float, default=0.0)
    ap.add_argument("--hmc-step", type=float, default=0.02)
    ap.add_argument("--leapfrog", type=int, default=8)
    ap.add_argument("--no-jvv", action="store_true")
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    clauses = random_ksat(args.n, args.m, args.k, rng)
    bf = brute_force(args.n, clauses)

    print(f"Random {args.k}-SAT: n={args.n} vars, m={args.m} clauses, seed={args.seed}")
    print("  " + " ^ ".join(clause_str(c) for c in clauses))
    print(f"\nBrute force: #SAT = {bf['count']} / {2 ** args.n}   "
          f"(P_uniform(SAT) = {bf['count'] / 2 ** args.n:.4f})")
    print("  solution marginals P(x_i=1 | SAT): "
          + " ".join(f"{p:.3f}" for p in bf["marginals"]))
    if bf["count"] == 0:
        print("UNSAT instance -- pick another seed.")
        return

    for s in args.sharpness:
        print(f"\n{'=' * 72}\nsharpness = {s}")

        def fit(n_, cl_, seed=args.seed):
            return fit_instance(
                n_, cl_, sharpness=s, iterations=args.iterations,
                chains=args.chains, lr=args.lr, l2=args.l2,
                hmc_step=args.hmc_step, leapfrog=args.leapfrog,
                seed=seed, verbose=args.verbose)

        samples, info = fit(args.n, clauses)
        h = info["history"]
        print(f"  fit: {info['history']['iteration'][-1]} iters in {info['fit_sec']:.1f}s  "
              f"final max|E[f]-0| = {h['max_error'][-1]:.2e}  "
              f"accept = {h['accept_rate'][-1]:.2f}  step = {h['step_size'][-1]:.4f}")
        print(f"  theta (clause multipliers): "
              + " ".join(f"{t:.1f}" for t in np.asarray(info["theta"])))

        for label, smp in (("persistent chains", samples), ("fresh chains", info["fresh"])):
            st = orthant_stats(smp, clauses, bf)
            print(f"\n  [{label}]  N={len(smp)}")
            print(f"    P(sample satisfies all clauses)  = {st['p_sat']:.4f}")
            print(f"    perplexity count estimate exp(H) = {st['perplexity']:.2f}   "
                  f"(true {bf['count']})")
            print(f"    distinct solutions visited       = {st['distinct_sat_visited']} / {bf['count']}")
            print(f"    TV(empirical, uniform-over-sols) = {st['tv_to_uniform']:.3f}")
            print(f"    marginals: " + " ".join(f"{p:.3f}" for p in st["marginals"])
                  + f"   max|err| = {st['marginal_max_abs_err']:.3f}")
            occ = st["occupancy_sat"]
            print(f"    occupancy over solutions (min/median/max) = "
                  f"{occ.min():.0f} / {np.median(occ):.0f} / {occ.max():.0f}"
                  f"   (uniform would be {len(smp) / bf['count']:.0f})")

        if not args.no_jvv:
            # A satisfying assignment from the model's own samples (verifiable in
            # poly time, so this does not lean on the brute-force oracle).
            bits = (samples > 0.5).astype(np.int8)
            keys = bits @ (1 << np.arange(args.n))
            order = np.argsort(-np.bincount(keys, minlength=2 ** args.n))
            v = None
            for kk in order:
                cand = np.array([(kk >> j) & 1 for j in range(args.n)], dtype=np.int8)
                if is_sat(cand, clauses):
                    v = cand
                    break
            print(f"\n  [JVV self-reducibility chain]  anchor v = {''.join(map(str, v))}")
            t0 = time.time()
            res = jvv_count(args.n, clauses, v,
                            {"fit": fit, "seed": args.seed}, verbose=True)
            print(f"    JVV count estimate = {res['count']:.2f}   (true {bf['count']})   "
                  f"[{time.time() - t0:.1f}s, {args.n} fits]")


if __name__ == "__main__":
    main()
