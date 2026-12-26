"""Fit a maximum-entropy energy model to many noisy statements.

The model minimises ``sum_s penalty_s(moments) - entropy``.  At the optimum every
statement ``s`` adds its own small energy (a push on its event, or on its mean)
and all pushes balance.  Each round:

1. sample the current model for a couple of sweeps;
2. let every statement compute, in closed form, the push it would choose if all
   the others stayed fixed (``_event_update``; a linear response for means and
   correlations);
3. move part of the way, less where several statements push on the same thing.

Two optional extras make the result a better forecast when statements are
noisy: ``outliers`` (some statements are simply wrong) and ``link_prior`` (most
links between events are modest).  Switch both off for the plain objective.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import jax
import numpy as np

from .compile import J_MAX, Objective, Problem, compile_problem
from .sampler import Gibbs


@dataclass
class Fit:
    problem: Problem
    objective: Objective
    gibbs: Gibbs
    theta: np.ndarray
    state: tuple
    moments: np.ndarray                                     # of every statistic, each averaged separately
    joint: np.ndarray                                       # the same from one set of samples (use for correlations)
    history: list = field(default_factory=list)
    credence: np.ndarray = None                             # P(not garbage) per input estimate; nan if it was skipped
    tau: float = float("nan")                               # typical link strength (log-odds)

    def sample(self, n: int, sweeps: int = 2, seed: int = 1) -> np.ndarray:
        """``n`` joint draws in original units (columns follow the input variables)."""
        out, key, chains = [], jax.random.PRNGKey(seed), self.state[0].shape[1]
        for _ in range(-(-n // chains)):
            self.state, _ = self.gibbs.run(self.theta, self.state, sweeps); key, k = jax.random.split(key)
            out.append(self.gibbs.decode(self.state, k))
        return np.concatenate(out)[:n]


def _sig(x):
    return 1 / (1 + np.exp(-np.clip(x, -35, 35)))


def _logit(p):
    return np.log(p) - np.log1p(-p)


def _event_update(m1, mb, u, v, f, least, most, prior, iters=40):
    """Best response of each probability statement to all the others.

    The statement splits the world into "A and B", "B without A" and "not B"
    (no B: just A / not A).  Undo its own energies ``(u, v)`` on the first two
    cells, then minimise ``penalty(P(A|B)) + KL(cells || cells without it)``, plus
    ``prior * u^2 / 2`` for statements whose links are expected to be modest.
    ``least`` and ``most`` bracket the stated log-odds.  Every quantity stays
    bounded, however rare the event or strict the target.
    """
    cond = mb < 1; r = np.clip(m1 / mb, 1e-9, 1 - 1e-9); l0 = _logit(r) + u; rho = _sig(l0)
    # odds of B without the statement: undo v on both B cells and u on the A part
    lb = np.where(cond, np.log(mb / np.maximum(1 - mb, 1e-12)) + v + np.log(r * np.exp(np.clip(u, -30, 30)) + 1 - r), 0.)
    b = np.where(cond, _sig(lb), 1.)
    for _ in range(12):
        lo, hi = np.minimum(l0, least), np.maximum(l0, most)
        for _ in range(iters):
            l = (lo + hi) / 2; q = _sig(l); up = f(l) + (b * q * (1 - q) + prior) * (l - l0) > 0
            hi = np.where(up, l, hi); lo = np.where(up, lo, l)
        l = (lo + hi) / 2; q = _sig(l); kl = q * np.log(q / rho) + (1 - q) * np.log((1 - q) / (1 - rho))
        nb = np.where(cond, _sig(lb - kl), 1.)
        if np.abs(nb - b).max(initial=0) < 1e-10:
            break
        b = nb
    lnb = np.where(cond, np.log(np.maximum(b, 1e-300)) - np.log(np.maximum(1 - b, 1e-300)), 0.)
    return l0 - l, np.where(cond, lb - lnb + np.log((1 - rho) / (1 - q)), 0.)


_SIGN = np.array([1., -1., -1., 1.])                         # cells: both, a only, b only, neither


def _odds_update(p, own, t, w, side, prior, hold, iters=60):
    """Best response of each odds-ratio statement to all the others.

    ``p`` (S, 4) holds the masses of the four cells (within the condition, if
    any) and ``own`` the energies this statement currently adds to them.  Undo
    those, then trade the penalty ``w * (log OR - t)^2`` against the cost of
    moving, plus ``prior * shift^2 / 2``.

    ``hold``: only the link may change.  How often a, b and the condition happen
    stays where everything else puts it, which is what an odds ratio means.
    Otherwise the plain objective is followed, and that finds it cheap to
    satisfy a strong link by making the rarer event rarer still.

    -> new cell energies (S, 4) and the change in log odds ratio (S,).
    """
    mass = p.sum(1, keepdims=True); lr = np.log(p) + own; r = np.exp(lr - lr.max(1, keepdims=True)); r /= r.sum(1, keepdims=True); lr = np.log(r); yr = lr @ _SIGN
    idle = side * (yr - t) < 0                               # a bound that is already met
    if hold:
        A, B, mass = r[:, 0] + r[:, 1], r[:, 0] + r[:, 2], mass[:, 0]

        def table(y):                                        # the table with these margins and log odds ratio y
            o = np.exp(y); near = np.abs(o - 1) < 1e-7; o1 = np.where(near, 1., o - 1); s = 1 + (A + B) * (o - 1)
            x = np.where(near, A * B, 2 * o * A * B / (s + np.sqrt(np.maximum(s * s - 4 * o * o1 * A * B, 0))))
            return np.maximum(np.stack([x, A - x, B - x, 1 - A - B + x], 1), 1e-12)
        lo, hi = np.minimum(yr, t), np.maximum(yr, t)
        for _ in range(iters):
            y = (lo + hi) / 2; up = 2 * w * (y - t) + (mass / (1 / table(y)).sum(1) + prior) * (y - yr) > 0
            hi = np.where(up, y, hi); lo = np.where(up, lo, y)
        y = np.where(idle, yr, (lo + hi) / 2); e = lr - np.log(table(y))
    else:                                                    # whatever is not in the condition counts as a fifth cell
        rest = np.maximum(1 - mass, 0); q = p / mass; lm = np.log(mass) + np.log((p / mass * np.exp(np.clip(own, -30, 30))).sum(1, keepdims=True)); m = mass
        for _ in range(iters):
            inv = 1 / (q * m); sn = inv.sum(1); k = 2 * w * sn
            y = np.where(idle, yr, (yr * (1 + prior * sn) + k * t) / (1 + prior * sn + k)); e = ((yr - y) / sn)[:, None] * _SIGN * inv
            new = lr - e; z = np.log(np.exp(new).sum(1, keepdims=True)); q = np.sqrt(q * np.exp(new - z)); q /= q.sum(1, keepdims=True)
            m = np.where(rest > 0, _sig(lm - np.log(np.maximum(rest, 1e-300)) + z), 1.)
    return np.where(idle[:, None], 0., e), np.where(idle, 0., yr - y)


def _anchored(prob, s):
    """Is anything known about the statement's own variable without the condition?

    Only then is a push in "P(A | B)" a *link*; otherwise it is all we know of A.
    """
    if prob.kinds[s].startswith(("corr", "odds")):
        return True
    given = {v for v, _ in prob.stats[prob.idx[s, 1]]}; own = {v for v, _ in prob.stats[prob.idx[s, 0]]} - given
    alone = {prob.stats[i][0][0] for k, i in zip(prob.kinds, prob.idx[:, 0]) if k in ("prob", "expect") and len(prob.stats[i]) == 1}
    return len(own) == 1 and own <= alone


def fit(variables, estimates, *, chains: int = 4096, rounds: int = 100, settle: float = 0.5, cap: float = 2.0,
        outliers: float = 0.05, outlier_cost: float = 1.5, link_prior: bool = True, hold_rates: bool = True, seed: int = 0,
        groups=None, verbose: int = 0, callback=None, **compile_kw) -> Fit:
    """After the first ``settle`` fraction of ``rounds`` the step size decays, which
    averages out sampling noise.

    ``outliers`` is the prior probability that a statement (other than a plain
    price or a near-certain one) is simply wrong.  A statement that the rest of
    the evidence contradicts by more than chance loses its pull; see
    ``Fit.credence``.  ``link_prior`` expects conditional statements and
    correlations to shift the odds by amounts of a typical size ``tau``,
    estimated from the statements themselves; claims of unusually strong links
    are shrunk.  Conditionals within 1% of 0 or 1 are taken as logic, not
    opinion, and are exempt from both.  With ``link_prior``, a variable that only
    conditional statements mention also gets a weak price implied by them.
    ``hold_rates``: an odds ratio changes only the link between its two events,
    never how likely they are (see ``_odds_update``).
    """
    t0 = time.time(); prob = compile_problem(variables, estimates, **{"implied_price_sd": 1.0 if link_prior else None, **compile_kw}); obj = Objective(prob); g = Gibbs(prob, groups)
    K, S = len(prob.stats), len(prob.kinds); a = prob.par; rows = np.arange(S); idx = np.where(prob.idx >= 0, prob.idx, K)
    kinds = np.array(prob.kinds); ev = np.array(["prob" in k for k in kinds]); con = np.array([k.startswith("cond") for k in kinds])
    corr = np.array([k.startswith("corr") for k in kinds]); ineq = np.array([k.endswith("ineq") for k in kinds])
    odds = np.array([k.startswith("odds") for k in kinds]); given = np.array(["given" in k for k in kinds]); lin = ~ev & ~odds; other = lin.any()
    tgt = np.where(ev, _logit(np.clip(a[:, 0], 1e-4, 1 - 1e-4)), a[:, 0]); logic = con & ev & (np.abs(a[:, 0] - .5) >= .49)

    # statements about the very same event share one push: contradictory ones would otherwise fight each other to infinity
    first = {}; lead_of = np.array([first.setdefault(tuple(idx[s]), s) if ev[s] else s for s in range(S)]); own = lead_of == rows; main = ev & own
    least, most = np.full(S, np.inf), np.full(S, -np.inf); np.minimum.at(least, lead_of, tgt); np.maximum.at(most, lead_of, tgt)

    cred = np.ones(S); fixed = (kinds == "prob") | logic     # statements never doubted
    tau = 1.; linked = link_prior & (con | corr | odds) & ~logic & np.array([(con[s] or corr[s] or odds[s]) and _anchored(prob, s) for s in range(S)])
    noise2 = np.where(kinds == "cond_prob", 1 / np.maximum(a[:, 1] * a[:, 0] * (1 - a[:, 0]), 1e-9), 0.)   # a statement's own noise, log-odds^2
    noise2 = np.where(kinds == "odds", 1 / (2 * a[:, 1]), noise2)
    size = np.ones(S)                                        # what a unit push does, on the scale of a log-odds shift
    for s in np.flatnonzero(lin):
        for v, tab in prob.stats[prob.idx[s, 2 if corr[s] else 0]]:
            if not np.isin(tab, (0., 1.)).all():
                size[s] *= 1.7 * .29                         # 1.7: logistic vs normal scale; .29: sd of a flat variable on [0, 1]

    def pull(y):                                             # penalty slope; y is log-odds for events, else a mean or correlation
        eq = np.where(ev, a[:, 1] * (_sig(y) - a[:, 0]), 2 * a[:, 1] * (y - tgt))
        return cred * np.where(ineq, 2 * a[:, 1] * (y - tgt) * ((y - tgt) * a[:, 2] > 0), eq)

    def pull_events(l):
        y, out = np.zeros(S), np.zeros(S); y[main] = l; np.add.at(out, lead_of, pull(y[lead_of]) * ev); return out[main]

    # start from the stated prices, as if independent
    W, push, p_on, seen_price = np.zeros((S, J_MAX)), np.zeros(S), np.full(prob.n, .5), set()
    for s in np.flatnonzero(kinds == "prob"):
        k = idx[s, 0]; v, tab = prob.stats[k][0]
        if len(prob.stats[k]) == 1 and prob.is_binary[v] and k not in seen_price:
            seen_price.add(k); q = np.clip(a[s, 0], .003, .997); p_on[v] = q if tab[1] > tab[0] else 1 - q; W[s, 0] = -_logit(q)

    def total():
        th = np.zeros(K + 1); np.add.at(th, idx, W); return th[:-1]

    theta = total(); state = g.init(chains, jax.random.PRNGKey(seed), p_on); hist = []; r0 = int(settle * rounds)
    C, seen = None, 0; diag, sdiag = np.diag_indices(K), np.diag_indices(S)
    floor = np.array([1. if all(np.isin(t, (0., 1.)).all() for _, t in st) else .05 for st in prob.stats])
    for r in range(rounds):
        state, m = g.run(theta, state); now = g.means(state); joint = now if r == 0 else .7 * joint + .3 * now
        y, J, phi = obj.linearise(m, joint)
        if outliers and r >= 10:                             # how believable is each statement, given everything else?
            cost = phi + linked * (np.where(ev, W[lead_of, 0], size * push) / tau) ** 2 / 2 - outlier_cost
            z = 1 / (1 + outliers / (1 - outliers) * np.exp(np.minimum(cost, 50))); cred += .3 * (np.where(fixed, 1., z) - cred)
        use = linked & (main & (kinds == "cond_prob") | (kinds == "odds"))
        if use.any() and r >= 10:                            # typical link strength, from the statements we believe
            tau = np.sqrt(np.clip(np.average(np.where(ev, W[:, 0], push)[use] ** 2 + 1 / (1 / tau ** 2 + 1 / noise2[use]), weights=cred[use] + 1e-9), .05, 25.))
        if r % 5 == 0:                                       # how much do statements overlap?
            cov = g.covariance(state); C = cov if C is None else .6 * C + .4 * cov; seen = min(seen + chains, 4 * chains)
            hits = seen * m * (1 - m); q = hits / (hits + 30.); V = C * np.outer(q, q); V[diag] = np.maximum(floor * m * (1 - m), C[diag])
            A = J @ V @ J.T; sd = np.sqrt(np.maximum(A[sdiag], 1e-12)); rho = np.abs(A / np.outer(sd, sd))
            over = np.maximum(np.where(rho > 5 / np.sqrt(seen), rho, 0)[:, own].sum(1), 1.)

        new = W.copy(); ext = np.append(m, 0.)[idx]; gain = min(1., 6 / (r - r0 + 1)) if r >= r0 else 1.
        mb = np.where(con, np.clip(ext[:, 1], 1e-12, 1), 1.); m1 = np.minimum(np.clip(ext[:, 0], 1e-12, 1), mb * (1 - 1e-9))
        new[main, 0], new[main, 1] = _event_update(m1[main], mb[main], W[main, 0], W[main, 1], pull_events, least[main], most[main], (linked / tau ** 2)[main])
        lead = new[:, 0] - W[:, 0]
        if odds.any():                                       # push = change in log odds ratio
            x = np.append(joint, 0.)[idx[odds]]; c = np.where(given[odds], x[:, 3], 1.); u = W[odds]
            cells = np.maximum(np.stack([x[:, 0], x[:, 1] - x[:, 0], x[:, 2] - x[:, 0], c - x[:, 1] - x[:, 2] + x[:, 0]], 1), 1e-5)
            own_e = np.stack([u[:, 0] + u[:, 1] + u[:, 2], u[:, 1], u[:, 2], 0 * u[:, 0]], 1) + u[:, 3:4]
            e, shift = _odds_update(cells, own_e, tgt[odds], cred[odds] * a[odds, 1], np.where(ineq, a[:, 2], 0.)[odds], (linked / tau ** 2)[odds], hold_rates)
            new[odds, :4] = np.stack([e @ _SIGN, e[:, 1] - e[:, 3], e[:, 2] - e[:, 3], np.where(given[odds], e[:, 3], 0.)], 1); lead[odds] = shift - push[odds]
        if other:                                            # one push along dy/dm, linear response
            top = np.maximum(np.abs(J).max(1), 1e-9); D = J / top[:, None]; resp = np.maximum(((J @ V) * D).sum(1), 1e-6); slope = cred * 2 * a[:, 1] * top
            want = (top * pull(y) + slope * resp * push) / (1 + slope * resp + linked * (size / tau) ** 2 * top / resp)
            lead = np.where(lin, size * (want - push), lead)
        d = np.clip(new - W, -cap, cap); d[lin] = 0.; W = W + gain * d / over[:, None]
        push[odds] += gain * np.clip(lead[odds], -cap, cap) / over[odds]
        if other:
            push = np.where(lin, push + gain * np.clip(lead, -cap, cap) / size / over, push)
            # dy/dm itself moves with the model (violently, for a correlation with a rare event), so approach it gradually
            full = push[:, None] * np.hstack([D, np.zeros((S, 1))])[rows[:, None], idx]; W[lin] += .5 * np.clip(full - W, -cap / 2, cap / 2)[lin]
        theta = total(); move = np.clip(lead, -cap, cap)
        if callback:                                         # (round, value of each statement, its push, its credence)
            callback(r, y, np.where(ev, W[lead_of, 0], size * push), cred, over)
        hist.append(dict(round=r, penalty=float(phi.sum()), step=float(np.abs(move).max()), rms=float(np.sqrt(np.mean(move ** 2))), t=time.time() - t0))
        if verbose and (r % verbose == 0 or r == rounds - 1):
            h = hist[-1]; print(f"  {r:3d}  penalty {h['penalty']:9.3f}  step max {h['step']:.3f} rms {h['rms']:.4f}  gain {gain:.2f} overlap max {over.max():.1f}"
                                f"  tau {tau:.2f} doubted {(cred < .5).sum()}  {h['t']:.1f}s", flush=True)
    state, m = g.run(theta, state, 8)
    believed = np.full(len(estimates), np.nan)
    for i, c in zip(prob.source, cred):
        if i >= 0:
            believed[i] = c
    return Fit(prob, obj, g, theta, state, m, joint, hist, believed, float(tau))
