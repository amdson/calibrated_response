# Testing Notes

The project uses a [uv](https://docs.astral.sh/uv/)-managed virtualenv at `.venv`
(Python 3.12). `uv run` activates it automatically, so no `source activate` is
needed.

## First-time setup

```bash
uv venv --python 3.12
uv pip install -e ".[dev,eval]"
```

## Quick checks

```bash
uv run pytest --version
```

```bash
uv run pytest -q
```

## Targeted maxent_large tests

```bash
uv run pytest -q tests/maxent_large
```

```bash
uv run pytest -q tests/maxent_large/test_distribution_builder_smoke.py
```

```bash
uv run pytest -q tests/maxent_large/test_multi_condition_probability.py
```

```bash
uv run pytest -q tests/maxent_large/test_conditional_expectation.py
```

## Suite status

`uv run pytest -q` runs clean: **201 passed, 1 skipped, 5 xfailed** (~78 s).
No ignores or deselects are needed.

### Targeted maxent_smm tests

```bash
uv run pytest -q tests/maxent_smm
```

- `test_smm_gradient.py` — the score-function (covariance) gradient estimator
  against a quadrature ground truth. 1-D, exact inverse-CDF sampling, no HMC,
  runs in <1 s. This is the check to run after touching `compile_grad`: a sign
  error or a missing centring there does not raise, it silently converges to
  the wrong distribution.
- `test_flow_ebm_agreement.py` — differential tests pinning **both** solvers
  to closed-form maxent answers (exponential density for a mean constraint,
  two-level step for a tail constraint, independence for unlinked marginals),
  plus a flow-vs-energy cross-check. Both backends land within ~3 % of the
  analytic variance across seeds.

- `test_term_gradient.py` — the *generalised* estimator
  (`maxent_smm/term_gradient.py`), which takes `dphi/dm` from a
  `ConstraintTerm` instead of the hardwired moment residual. Checks that it
  reduces to `_smm_grad_fn` on the plain squared loss, and that it is correct
  for nonlinear penalties (`logit_expect`, `expect_ineq`, `prob_nll`,
  `expect_nll`) against quadrature finite differences.

- `test_term_solver.py` — phase 2: `maxent_smm/term_solver.py::fit_terms`,
  which routes the *flow* builder's constraints (so the DSL, `sample_losses`
  dispatch and `_add` belief calibration all apply) into an energy fit driven
  by the generalised estimator. Covers analytic-maxent recovery including the
  exponential-family parameter, correlations and equations (both dropped by
  the old builder), original-unit domains, and the refusals.

- `test_phase3.py` — the shared `constraint_report`, multi-condition
  conjunctions, and the conditional effective-sample-size diagnostic.

Shared adapters and the analytic references live in `tests/maxent_smm/_harness.py`.

### Conditional constraints need chains, not steps

A conditional `phi` is a ratio, so its `dphi/dm` carries a finite-sample bias
scaling like `1 / (n_chains * P(cond))`. It is **silent** — the fit looks
converged and the constraint looks satisfied while the joint is wrong — and it
does **not** average out: more steps make it worse. Measured on
`P(x>0.5 | rain AND hol) = 0.9`, against a flow-backend reference of
`P(cond) = 0.207`:

| n_chains | 256 | 1024 | 4096 | 16384 |
|---|---|---|---|---|
| fitted `P(cond)` | 0.014 | 0.103 | 0.175 | 0.184 |

`fit_terms` reports `info["conditional_n_eff"]` (`n_chains * P(cond)`) for
exactly this reason; treat anything under a few hundred as untrustworthy
rather than as a misfit. The default `n_chains` is 1024.

A moment EMA was tried as variance reduction here and **is unsound**: `g` and
the covariance must refer to the same distribution, and a stale `m` breaks the
identity rather than just adding lag. Measured on a correlation fit it
inverted the early gradient (penalty rising 6.7 → 9.1, `|grad|` growing
0.23 → 4.96, `theta` diverging) on 2 of 3 seeds, while `ema=0` converged by
step 50. `test_phase3.py::test_moment_ema_knob_is_gone` guards against
reintroduction.

### Constraint-grammar equivalence

```bash
uv run pytest -q tests/maxent_sampler/test_constraint_terms.py
```

`SamplerModel._prepare` now delegates to
`maxent_sampler/constraint_terms.py::build_term`, which re-expresses each kind
as per-sample statistics `h` plus a penalty `phi` on their batch means. This
test pins all 23 splittable kinds against
`tests/maxent_sampler/_prepare_reference.py` — a **frozen** snapshot of the
pre-split fused implementation — on value, on gradient w.r.t. the samples
(which pins `stop_gradient` placement), and on the chain-rule factorisation
`d(score)/dx == dphi/dm · d(mean h)/dx`.

`_prepare_reference.py` is a test oracle and is never updated to track
behaviour changes: if a kind's semantics change deliberately, delete the
affected case from the parametrisation with a note rather than re-syncing it.

Both new suites were mutation-checked (sign flips, dropped debias and Bessel
terms, removed `stop_gradient`, unfloored conditional denominators) and each
mutation is caught. Two apparent escapes in `term_gradient` — dropping either
centring — are mathematically equivalent forms, not bugs.

## Known failures (all recorded as strict xfail)

Every one of these is a real defect, not environment or flakiness. They are
`@pytest.mark.xfail(strict=True)`, so each turns into a failure the moment it
is fixed — that is the signal to delete the marker.

- `tests/maxent_large/test_{conditional_expectation,multi_condition_probability}.py`
  — **multi-condition conjunctions are silently decomposed.**
  `P(x>t | rain AND holiday) = 0.8` compiles to two independent features,
  `P(x>t|rain)=0.8` and `P(x>t|holiday)=0.8`, which is a different (and
  weaker) constraint. `_build_features` loops `for cond in est.conditions`
  and emits one feature per condition. Nothing lands in `skipped`, so the
  weakening is invisible. **Present in `maxent_smm` too** (same code path).
  The flow builder handles it correctly via `_and_all` in `sample_losses.py`.
- `tests/maxent_sampler/test_gaussian_kl_prior.py::test_degenerate_range_scenario`
  — `domain_prior="gaussian"` combined with `value_penalty="nll"` (the current
  default) lets the N(50, 25) reference overwhelm a single soft expectation
  constraint: E[x]=5 on [0,100] fits to mean 28.4, P(x>50)=0.157, versus mean
  8.7 / P=0.0000 in uniform mode. With `value_penalty="square"` gaussian mode
  behaves (mean 9.7). The failure is the interaction, not either default alone.
- `tests/maxent_smm/test_flow_ebm_agreement.py::test_flow_nll_default_is_maxent_wide`
  — `value_penalty="nll"` fits a marginal ~3x narrower than maxent for a single
  expectation estimate: var 0.019 vs analytic 0.0603 for E[x]=0.7 on [0,1].
  `_add`'s docstring states the opposite. `value_penalty="square"` matches
  maxent (0.062), so the shrink comes from the nll form.
- `tests/maxent_smm/test_flow_ebm_agreement.py::test_default_indicator_sharpness_is_unbiased`
  — `JAXSolverConfig.indicator_sharpness` defaults to 10.0, at which
  `sigmoid(10(x-0.5))` spans 0.007..0.993 on [0,1], so matching `E[sigmoid]`
  is materially not matching `P(x>t)`. For P(x>0.5)=0.8: sharpness 10 gives
  P=0.854 / mean 0.717; 80 gives 0.793 / 0.652 against analytic 0.800 / 0.650.
  The machinery is correct, the default is too soft (the flow builder uses 80).

## If collection/import fails

Run from the repo root, and reinstall the package in editable mode:

```bash
uv pip install -e ".[dev,eval]"
```

## JAX notes (Apple Silicon)

JAX runs on the **CPU** backend on macOS arm64, which is the supported
configuration — `jax.default_backend()` should report `cpu`. Do not install
`jax-metal`.

The reason is not missing ops (measured 2026-08: at an era-matched
`jax==0.4.34` the Metal plugin runs every op these solvers need — matmul,
sort, searchsorted, cumsum, logsumexp, erf, ndtri, scan, while_loop, grad,
jit+grad — and agrees with CPU to float32 tolerance). The blockers are:

- **Version lock.** `jax-metal` 0.1.1 (last release 2024-10-08) cannot parse
  the StableHLO v1.15 bytecode current JAX emits; on `jax` 0.11 the device
  registers and then the first op dies with `unknown attribute code: 22`.
  Using it means pinning `jax` back seven minor versions, dragging `optax`
  and `jaxopt` with it.
- **No float64.** Metal refuses to legalize an f64 identity function. Not
  currently a blocker (the JAX path is f32 throughout; float64 in this repo
  is numpy-side pre/post-processing), but it forecloses `jax_enable_x64`.
- **It only helps the affine flow.** On an M2 at d=1000 the affine engine is
  ~2.3x faster on Metal, but `sigmix` is ~25 % *slower* (2050 vs 1610
  ms/step): the sigmoidal blocks expand activations by K, making them
  memory-bandwidth-bound, and unified memory means the GPU shares the CPU's
  bandwidth ceiling. `sigmix` is the engine currently producing good results.
