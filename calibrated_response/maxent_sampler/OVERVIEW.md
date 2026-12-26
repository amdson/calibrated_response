# `maxent_sampler` — the flow sampler solver

The current solver. It turns a list of `Variable`s plus LLM-elicited
`Estimate`s into a calibrated joint distribution, by fitting an **invertible
sampler** under a **soft-constrained maximum-entropy** objective.

It supersedes the earlier stacks (`maxent`, `maxent_large`, `maxent_pgmax`,
`maxent_smm`, `tn`), which are kept for head-to-head comparison. `project.md`
and `README.md` at the repo root still describe the older pipeline.

```python
from calibrated_response.maxent_sampler import DistributionBuilder

builder = DistributionBuilder(variables, estimates, flow_type="sigmix")
dist, info = builder.build(target_variable="podium_sweep_occurrence",
                           steps=3000, n_samples=2048)
dist.probability            # P(target = True)
info["report"]              # per-estimate target vs fitted
info["entropy"]             # exact joint differential entropy, nats
builder.get_all_marginals() # {name: Distribution}
```

## 1. The idea

The joint is represented implicitly, as a reparameterised sampler:

    x = lower + span * flow_θ(z),      z ~ N(0, I),    dim(z) = n_sites (+ n_dummy)

Two consequences do all the work.

**Constraints are sample expectations.** Every elicited belief becomes
`E[f(x)] = target`, or a ratio `E[f·cond] / E[cond]` for a conditional, or a
`Cov`/`Corr`, or an equation residual — estimated by Monte Carlo over a latent
batch and differentiated in `θ` by the reparameterisation trick. No bins, no
marginal tables, no MCMC. A scalar expectation has variance `Var[g]/N`
*independent of how many variables `g` touches*, so a 3-way interaction
constraint costs exactly what a 1-D mean costs. (The one thing needing more
than a few scalars — "match this whole marginal" — uses MMD against reference
samples.)

**The entropy is exact.** Because the flow is invertible with
`latent_dim == output_dim`, change of variables gives

    H(x) = H(z) + E_z[ log |det J(z)| ] + Σ log span          # O(D) per sample

so the fit objective is literally maximum entropy under soft constraints:

    loss = Σ constraint penalties  −  entropy_reg * H(x)      # entropy_reg=1.0 is the true objective

This is the reason for the architecture. Sample-statistic entropy proxies do
not scale: 1-D histograms are blind to mass collapsing onto a curve, pairwise
histograms to mass on a higher-order surface, and joint/kNN estimators are
exponential in `D` or noisy and gameable. Here a degenerate joint has
`log|det J| → −∞`, so collapse onto *any* lower-dimensional manifold is
infinitely penalised by construction rather than merely discouraged — at a
cost linear in `D`.

`domain_prior="gaussian"` generalises the term to `+ entropy_reg * KL(p ‖ q0)`
with a per-site `Normal(mid, span / (2·prior_bound_sds))` reference: elicited
bounds are then read as ±k·sd of a default belief, so conservative bounds
*widen* the default instead of flattening it. Same exact-entropy machinery,
one extra O(D) term. Binary sites keep the uniform reference either way.

## 2. Flow through the code

    Variable + EstimateUnion               (models/variable.py, models/query.py;
             │                              written by the LLM in the string DSL,
             │                              parsed by models/natural_response.py)
             ▼
    DistributionBuilder                    distribution_builder.py
      _build_constraints()  ──dispatch──▶  sample_losses.py   (one builder per estimate type)
             │                             equations.py       (equation strings → residual closures)
             ▼
      constraint tuples  ("expect", f, target) / ("cond_prob_nll", …) / ("onoff", …)
             │
             ▼
    FlowSamplerModel.constraint_loss()     flow_model.py   (exact entropy, KL reference, β-anneal)
             │  extends SamplerModel       model.py        (constraint grammar, query API)
             ▼
    fit_adam_stochastic()                  fit.py          (fresh latents every step)
             │
             ▼
      params ──▶ sample() / marginal() / entropy() / constraint_report() / log_prob()

### Module map

| file | role |
| --- | --- |
| `distribution_builder.py` | public entry. Variables → sites, estimates → constraints, fit, marginal readouts, `constraint_report()`. |
| `sample_losses.py` | one `build` function per `EstimateUnion` subtype; dispatched by `isinstance`. Add an estimate type here, not in the builder's control flow. |
| `equations.py` | compiles equation strings (`gap = need - capacity`) into soft (jax) and hard (numpy) residual closures via a whitelisted `ast` walk. |
| `model.py` | `SamplerModel`: the constraint grammar (`_prepare`), robust `onoff` gates, query API (`prob_gt`, `cond_expectation`, `effN`, …), feature factories. |
| `flow_model.py` | `FlowSamplerModel`: swaps in an invertible net; exact entropy, `log_prob`, Gaussian-mixture base, dummy dims, β-annealed loss. |
| `flow_sampler.py` / `spline_sampler.py` / `sigmix_sampler.py` / `dsf_sampler.py` | the four interchangeable flow engines (§4). |
| `sampler_model.py` | the non-invertible `NeuralSampler` + histogram entropy proxies (the pre-flow baseline). |
| `latent_credence.py` | variant where robust credences are sampled latents rather than gate parameters. |
| `sampler_solver.py` | lower-level standalone moment-matching solver. |
| `fit.py` | `fit_adam_stochastic`: Adam over a stochastic `loss(params, key)`. |
| `plotting.py` | corner-style pairwise sample plots. |

## 3. Constraint grammar

Full list in the docstrings of `model.py` (module header) and
`SamplerModel.constraint_loss`. The families:

- **Moment**: `expect`, `cond_expect`, `cov`, `corr`, `mmd`.
- **Odds ratio**: `log_or` / `log_or_ineq`, from `OR(a, b | c) = 5 ~ 0.5` — squared error in log odds.
  Symmetric in a and b and silent about their base rates, but the maxent objective can still make a
  weakly known rare event rarer to satisfy it (`maxent_gibbs` holds base rates fixed instead).
- **Synthetic likelihood** (the defaults): `expect_nll` / `cond_expect_nll`
  (`target ~ N(E[f], Var[f]/k + τ²)`), `prob_nll` / `cond_prob_nll`
  (binomial pseudo-counts, `k·KL(t ‖ p̂)`), `eqn_nll`.
- **Equations**: `eqn_det` (identity), `eqn_dist` (residual `~ N(0, σ)`),
  `eqn_ineq` (support restricted to one side of a surface).
- **One-sided hinges**: `*_ineq` variants with `direction` `"le"`/`"ge"` —
  penalise only the violating side. This is how "necessary prerequisite"
  beliefs should be encoded (`P(ipo | intent = False) < 0.02`), rather than as
  tiny point estimates in a near-empty conditioning slice.
- **Censored likelihood**: `expect_ineq_nll`, `prob_ineq_nll`, … — softplus
  tails with bounded pull, opt-in via a stated `@ k` in the DSL.
- **Robust**: `onoff` — a learnable Bernoulli credence can convict a
  contradicted estimate at a KL price of `−log(p_broken)` instead of dragging
  the whole joint. Read them back with `model.credences(params)`.

Why nll rather than squared residuals: a squared penalty carries the mean
only, so a lone estimate and ten agreeing estimates pin the same marginal
width. The synthetic-likelihood form treats each estimate as *one noisy
observation*, so repeated elicitations compound into precision (`~ sd/√n`) and
conflicting targets resolve toward the max-variance point instead of silently
averaging.

## 4. Flow engines (`flow_type=`)

All four keep the exact-entropy machinery identical, so they are drop-in swaps.

| `flow_type` | what | inverse | notes |
| --- | --- | --- | --- |
| `"affine"` | RealNVP affine couplings + final sigmoid squash | closed form | default, cheapest. Couplings through a fixed sigmoid only bend logistic-shaped marginals per layer. |
| `"spline"` | rational-quadratic neural spline couplings (Durkan et al. 2019) | closed form | `num_bins`, `tail_bound`. More expressive per parameter, better tails. |
| `"sigmix"` | affine couplings interleaved with free-parameter elementwise K-sigmoid monotone transforms | bisection | our own assembly of the Huang et al. 2018 transform unit. Couplings carry dependence, sigmoid blocks carry marginal shape. |
| `"dsf"` | paper-faithful deep sigmoidal flow (Huang et al. 2018): IAF-ordered MADE conditioners emit per-dimension pseudo-params for a stack of sigmoidal transformer layers | bisection | marginal shape is *input-conditioned*. DDSF's dense inter-layer matrices not implemented. |

Measured on a bimodal target (600 steps, CPU, d=1): `worst_err_rel` sigmix
0.004 / dsf 0.014 / affine 0.029, fit time 9 s / 18 s / 32 s. At d=1 the dsf
conditioner buys nothing over sigmix — its regime is *regime-dependent*
conditional marginal shape. **`flow_type="sigmix"` is the setting currently
producing good results**, though the constructor default is still `"affine"`.

Sharp edge: dsf and sigmix invert only by bracketed bisection.
`log_prob` / held-out NLL still work (offline, exact to float tolerance), but
`constraint_loss(with_logq=True)` is refused for both — there is no parameter
gradient through the iterative solve. Implicit-diff `custom_vjp` is the known
fix if score-function features come back.

Multimodality is a separate knob from the engine: `n_components > 1` gives the
flow a uniform-weight Gaussian-mixture base with learnable means and scales.
Competing discrete hypotheses ("reviewer is reliable" vs "reviewer inverts")
then get their own basin and weight can move *between* basins, which a K=1 flow
can only do by transporting mass through a low-density desert (it never does).
Entropy stays exact — `−E[log q_mix(z)]` replaces the analytic `H(z)`.

`n_dummy > 0` adds flow dimensions carrying no variable: pure expressiveness
(wider conditioning input per coupling) at unchanged objective in expectation —
they live on a unit box, so `log span = 0` and maxent keeps them
independent-uniform. Readouts drop them; `entropy()` and `info["entropy"]`
become the extended-joint entropy, and `log_prob` is unavailable.

## 5. Fitting

`fit_adam_stochastic` redraws the latent batch **every step**. This is not an
optimisation detail: a flexible sampler will happily overfit a fixed batch,
learning to place exactly those `z_i` in high-`log|det J|` configurations while
the true entropy collapses between them — the MC estimate stays great and the
distribution is garbage. Consequence: no deterministic backend (L-BFGS) is
available, and `optimize(backend=...)` accepts `"adam"` only.

Defaults worth knowing (`DistributionBuilder.__init__`):

- `prob_penalty="nll"`, `prob_logit_sd=0.3` — probability slack is
  multiplicative in log-odds. An absolute penalty gives tail targets
  (p = 0.02, sd = 0.05) several-× odds of nearly-free slack, which the entropy
  term spends inflating rare events.
- `value_penalty="nll"`, `value_rel_sd=0.05` (fraction of span);
  `eqn_penalty="nll"`, `eqn_conf=10.0`.
- `st_indicators=True`, `sharpness=80` — indicators are straight-through:
  forward is the exact hard event, backward is the sigmoid. This removes the
  soft-leakage floor (a sigmoid at sharpness `s` reads ~`density·ln2/s` of
  spurious event mass per side) that made elicited near-impossibilities prefer
  a vacuous joint. Validated against sharp-soft and pathwise+score on the
  prereq benchmark.
- `fit(anneal_phases=8)` — staircases the likelihood-tempering exponent β from
  1 to 0 across equal blocks of steps, for the `prob_nll` family and
  `eqn_nll`. The defence against the init-slam attractor: a stiff constraint
  whose loss mass dwarfs the entropy term at init crushes structure in the
  first ~100 steps that later gradients cannot rebuild. One optimizer run, one
  jit compile, no Adam-moment resets. No-op for kinds without tempering
  support and under `robust=True`, so it is safe to leave on.
- `**kw` from `build`/`fit` reaches optax untouched: `grad_clip`, `log_every`,
  `b1`/`b2`/`eps`/`eps_root`/`weight_decay`, an optax schedule for `lr`, or a
  prebuilt `optimizer=`. These losses are noisy by construction and some signal
  is genuinely faint (~1e-2 nats, under the per-step MC spread) — `b2=0.9999`
  and `eps=1e-12` are the two knobs that matter when a weakly-constrained
  region refuses to move.

## 6. Reading the fit

`constraint_report()` evaluates every estimate on fresh samples with **hard**
indicators: `{id, estimate, relation, target, fitted, error, error_rel,
p_cond, credence}`.

- `error_rel` is the span-normalised *violation* — a satisfied one-sided bound
  reports 0.0, so sorting by `|error_rel|` surfaces genuine misfits rather than
  large-slack satisfied ceilings.
- `p_cond` is the conditioning-event probability, i.e. the Monte-Carlo budget
  behind a conditional row. Effective sample size is `N·p_cond`; treat rows
  with tiny `p_cond` as noise, not as evidence of misfit.
- `credence` is the robust gate's posterior `P(active)` under `robust=True` — a
  low value means that estimate was convicted during the fit.

`entropy()` is exact; `kl_to_ref()` is meaningful only under
`domain_prior="gaussian"` (under `uniform` it is a constant-shifted `−H`).
`log_prob(x)` gives exact held-out density when `n_dummy == 0`.

## 7. Where to look next

- `solver_additions.md` (repo root) — the running design log: numbered
  sections marked *shipped* / *proposed* / *open*, each with the benchmark
  numbers behind the decision, plus a "Known sharp edges" list. Check here
  before proposing a solver change.
- `.claude/skills/solver-forecast/SKILL.md` — the elicitation-side workflow
  (causal variable design, both-legs conditionals, one-sided prerequisite
  ceilings, anchor ablation, resolution scoring). Distilled from the
  SpaceX-IPO / gas-price / measles post-mortems: the fusion machinery was never
  the failure mode, elicitation was.
- `calibrated_response/models/natural_response.py` — the string DSL
  (`parse_natural_syntax`): `P(a = True | b > 0) = 0.3 ~ 0.9`,
  `E[v | e = True] = 35 ~ 15`, `Corr(a, b) = 0.4 ~ 0.3`,
  `gap = need - capacity`. `~ w` is the informant's uncertainty about the
  number itself; `@ n` is effective sample size (routes to the pseudo-count
  `k`).
- `metaculus/run_flow_solver.py` — the batch driver (cached elicitations in,
  prediction rows out; resume-safe, sharded, with config+SHA manifests).
- `benchmarks/` — reliability, prereq and weak-estimate experiments;
  `tests/maxent_sampler/` — constraint report, Gaussian-KL prior, dummy dims.
