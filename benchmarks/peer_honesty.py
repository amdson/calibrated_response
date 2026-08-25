"""Peer-honesty recovery: a Z2 synchronisation benchmark for the two solvers.

A population of ``pop`` agents, each either honest or not::

    h_i ~ Bernoulli(0.65)

Each agent rates ``n_evals`` random others.  An honest rater reports the
target's honesty; a dishonest one reports its inverse.  So the reported value
depends only on whether the two agents *agree*::

    m_ij = 1{ h_i == h_j }
    s_ij ~ Beta(2, 1) if m_ij else Beta(1, 2)      # density 2s  /  2(1-s)

That collapse is the whole point.  An evaluation carries no information about
either agent individually, only about their agreement, which makes this Z2
synchronisation (a censored block model on the evaluation graph) rather than a
quality-estimation problem.  Three consequences:

* the likelihood is EXACTLY invariant under the global flip ``h -> 1 - h``.
  Only the 0.65 prior breaks it, at a rate set by population size: the log
  odds of the true labelling against its mirror is
  ``(n_honest - n_dishonest) * log(0.65/0.35)``, so ~4:1 at pop=8 (genuinely
  bimodal) and ~1e8:1 at pop=100 (decisively unimodal).  Multimodality and
  scale are therefore the same experiment at different ``pop``.
* the posterior is an Ising model, ``E = -sum_ij J_ij h_i h_j``, which is
  exactly the exponential family an energy backend builds from these
  constraints -- the strongest case for its "family contains the optimum"
  property, and the hardest case for a flow, which must place mass on
  hypercube corners by continuous transport.
* the spectral method is the *right* baseline here, not a heuristic one.

Ground truth is available two ways.  ``h`` is known by construction, and for
``pop <= 16`` :func:`exact_marginals` enumerates all ``2**pop`` labellings for
the exact posterior -- so at small ``pop`` a solver can be scored against the
answer rather than against the sample it was fit from.  That separates solver
error from data uninformativeness, which accuracy against ``h`` alone cannot.

Encoding: two ``ConditionalProbabilityEstimate`` per evaluation --
``P(h_j | h_i) = s`` and ``P(h_j | not h_i) = 1 - s`` -- which together state
"they agree with probability s", plus one ``ProbabilityEstimate`` per agent
for the population prior.

Every estimate carries ``n=1``: an evaluation is ONE draw from a Beta, and the
prior is one bit per agent.  This is not a detail.  A correlation encoding
(``Corr = 2s - 1``) looks natural and is infeasible -- two Bernoulli(0.65)
variables admit correlations only in [-0.54, 1], so 41% of disagreement
observations demand an impossible joint, and both backends fail identically
because the constraint set has no solution.  The same trap sits behind the
default confidence: at the solver's usual ~123 pseudo-counts per probability,
the marginals and the agreements contradict each other (two Bernoulli(0.65)
variables must agree at least 30% of the time).  ``n=1`` makes every belief as
strong as the evidence actually is and lets maxent do the reconciling.

Metrics read the fitted JOINT, not the fitted marginals.  This matters more
than it sounds.  Because the likelihood has an exact global-flip symmetry, the
posterior marginals are near 0.5 by construction -- the exact posterior at
pop=8 sits at 0.68/0.32, and a solver that reproduces it perfectly still
thresholds to ~62% accuracy.  Clustering the fitted joint instead (leading
eigenvector of the sample correlation matrix, the same estimator the spectral
baseline applies to the raw data) recovers the labelling at 100% from the very
same fit.  Marginal readouts are simply the wrong instrument under a gauge
symmetry; ``l1_exact`` is kept as a secondary check on how well the weak
prior-induced tilt between the two modes is reproduced.

Usage::

    from benchmarks.peer_honesty import run
    run(pop=8, n_evals=4, seed=0)      # includes the exact posterior
    run(pop=200, n_evals=4, seed=0)    # scaling regime, no exact reference
"""

from __future__ import annotations

import time
from itertools import product

import numpy as np

from calibrated_response.maxent_sampler import DistributionBuilder as Flow
from calibrated_response.maxent_smm.term_solver import fit_terms
from calibrated_response.models.query import (
    ConditionalProbabilityEstimate, EqualityProposition, ProbabilityEstimate)
from calibrated_response.models.variable import BinaryVariable

PI = 0.65                 # P(honest); also what breaks the mirror symmetry
MAX_ENUM = 16             # 2**16 = 65536 labellings is still instant


def _name(i: int) -> str:
    return f"h{i:03d}"


# ---------------------------------------------------------------------------
def generate(pop: int, n_evals: int, seed: int):
    """-> (h, evals) with ``evals`` a list of ``(i, j, s_ij)``."""
    rng = np.random.default_rng(seed)
    h = (rng.uniform(size=pop) < PI).astype(int)
    evals = []
    for i in range(pop):
        for j in rng.choice(np.delete(np.arange(pop), i), size=n_evals,
                            replace=False):
            j = int(j)
            agree = h[i] == h[j]
            s = rng.beta(2, 1) if agree else rng.beta(1, 2)
            evals.append((i, j, float(s)))
    return h, evals


def exact_marginals(pop: int, evals):
    """Exact posterior ``P(h_i = 1)`` by enumerating all 2**pop labellings.

    log p(s | agree) = log 2s, log p(s | disagree) = log 2(1-s), so the
    log-likelihood of a labelling is ``sum log s`` over agreeing edges plus
    ``sum log(1-s)`` over disagreeing ones (the 2s cancel in normalisation).
    """
    if pop > MAX_ENUM:
        raise ValueError(f"enumeration is only tractable for pop <= {MAX_ENUM}")
    i_idx = np.array([e[0] for e in evals])
    j_idx = np.array([e[1] for e in evals])
    log_s = np.log(np.array([e[2] for e in evals]))
    log_1ms = np.log1p(-np.array([e[2] for e in evals]))

    logp = np.empty(2 ** pop)
    configs = np.array(list(product([0, 1], repeat=pop)), dtype=np.int8)
    for k, h in enumerate(configs):
        agree = h[i_idx] == h[j_idx]
        logp[k] = (np.where(agree, log_s, log_1ms).sum()
                   + h.sum() * np.log(PI) + (pop - h.sum()) * np.log1p(-PI))
    w = np.exp(logp - logp.max())
    w /= w.sum()
    return w @ configs


def spectral(pop: int, evals):
    """Leading eigenvector of the signed agreement matrix -- the standard
    Z2-synchronisation estimator, and the baseline to beat."""
    A = np.zeros((pop, pop))
    for i, j, s in evals:
        w = 2.0 * s - 1.0
        A[i, j] += w
        A[j, i] += w
    return (np.linalg.eigh(A)[1][:, -1] > 0).astype(float)


# ---------------------------------------------------------------------------
def to_problem(pop: int, evals):
    """-> (variables, estimates) through the production elicitation types."""
    variables = [BinaryVariable(name=_name(i), description=f"agent {i} is honest")
                 for i in range(pop)]
    def prop(i, value=True):
        return EqualityProposition(variable=_name(i), variable_type="binary",
                                   value=value)

    estimates = [ProbabilityEstimate(id=f"prior_{i}", probability=PI, n=1,
                                     proposition=prop(i))
                 for i in range(pop)]
    for k, (i, j, s) in enumerate(evals):
        s = float(np.clip(s, 0.02, 0.98))
        estimates.append(ConditionalProbabilityEstimate(
            id=f"e{k}a", probability=s, n=1,
            proposition=prop(j), conditions=[prop(i, True)]))
        estimates.append(ConditionalProbabilityEstimate(
            id=f"e{k}b", probability=1.0 - s, n=1,
            proposition=prop(j), conditions=[prop(i, False)]))
    return variables, estimates


def fit_flow(variables, estimates, seed: int = 0):
    b = Flow(variables, estimates, st_indicators=False, flow_type="sigmix")
    b.fit(steps=800, n_samples=2048, seed=seed)
    return b.sample(40000, seed=seed + 1)


def fit_ebm(variables, estimates, seed: int = 0):
    _, info = fit_terms(variables, estimates, steps=800, n_chains=4096, seed=seed)
    return info["sample"](40000)


# ---------------------------------------------------------------------------
def cluster(x):
    """Labelling from a sample matrix: leading eigenvector of the correlation
    matrix.  The same estimator :func:`spectral` applies to the raw data, so
    the solver and the baseline are read the same way."""
    return (np.linalg.eigh(np.corrcoef(np.asarray(x).T))[1][:, -1] > 0).astype(int)


def _acc(h, g):
    a = float((np.asarray(g) == h).mean())
    return max(a, 1.0 - a)


def score(h, x, p_exact=None):
    """``x`` is an ``(N, pop)`` sample matrix from the fitted joint."""
    x = np.asarray(x)
    out = {"acc": _acc(h, cluster(x))}
    if p_exact is not None:
        p = x.mean(axis=0)
        out["l1_exact"] = float(min(np.abs(p - p_exact).mean(),
                                    np.abs(p - (1.0 - p_exact)).mean()))
    return out


def run(pop: int, n_evals: int, seed: int = 0):
    """One cell of the sweep: generate, fit both backends, score."""
    h, evals = generate(pop, n_evals, seed)
    variables, estimates = to_problem(pop, evals)
    p_exact = exact_marginals(pop, evals) if pop <= MAX_ENUM else None

    row = {"pop": pop, "n_evals": n_evals, "seed": seed,
           "n_constraints": len(estimates),
           "acc_spectral": _acc(h, spectral(pop, evals))}
    if p_exact is not None:
        row["acc_exact_marginal"] = _acc(h, (p_exact > 0.5).astype(int))

    for label, fit in (("flow", fit_flow), ("ebm", fit_ebm)):
        t0 = time.time()
        x = fit(variables, estimates, seed=seed)
        row.update({f"{k}_{label}": v for k, v in score(h, x, p_exact).items()})
        row[f"secs_{label}"] = round(time.time() - t0, 1)
    return row


if __name__ == "__main__":
    for cfg in [(8, 4), (12, 4), (50, 4), (200, 4)]:
        print(run(*cfg, seed=0))
