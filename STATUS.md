# Project status, 25 December 2026

This repo asks an LLM for many small statements about a forecasting question, such as
`P(ipo | s1_filed) = 0.25`, and has a solver combine them into one consistent joint distribution.
The forecast is read off that distribution.

**Where it stands:**

- Writing about 30 weak statements per question and solving them beat asking the same LLM directly,
  on one test about survey respondents. It has not been shown on future events. In a July pilot on
  Metaculus questions, an earlier version of the method only tied the LLM's direct answer.
- We have several solvers, and which one to keep is undecided. The Gibbs energy model is the most
  faithful so far, on thin evidence.
- We have just built a benchmark with exactly known truth, but have run only a few cases on it.

**Where a second opinion would help most** is in [Open questions](#open-questions).

`README.md` still describes an older pipeline. Trust this file where they differ.

## Objectives

The long-term target is hundreds of loosely linked variables with approximate information, such as
every open Polymarket market joined by statements about how they relate. The current focus is
narrower: many weak, very plausible statements, written to improve one prediction.

The method succeeds if it:

1. **Beats asking directly**, including when the LLM reasons first and is asked several times.
2. **Stacks well.** One more roughly correct statement should reduce error, and never produce a
   strange distribution.
3. **Holds up on real outcomes**, not only on synthetic data.
4. **Scales** to hundreds of variables. An approximate solver is fine.

## How it works

1. **State.** The LLM, or a market price, supplies statements. `~` gives how unsure the statement
   is, in log-odds for probabilities.

   | form | example |
   |---|---|
   | probability | `P(a = True) = 0.2 ~ 0.5` |
   | conditional | `P(a = True \| b = True) = 0.6 ~ 0.5` |
   | average | `E[x \| b = True] = 550 ~ 150` |
   | correlation | `Corr(x, y) = 0.4` |
   | odds ratio | `OR(a, b) = 5 ~ 0.5` (parsed, not yet in the LLM prompts) |
   | equation | `gap = need - capacity` |

2. **Solve.** Find the distribution that minimises `statement penalties - entropy`: fit the
   statements, otherwise stay as random as possible. Solvers can add further regularisation, such
   as shrinking links or a Gaussian base distribution.
3. **Read off** the target's probability, given whatever is already known.

## What we have measured

Errors are KL divergence from the true probability in **millinats** (thousandths of a nat). Lower
is better and 0 is perfect.

### Weak statements about one target: the clearest win

Predict P(target | 3 or 4 known facts) for US adults. The LLM writes about 30 ranges it is 90% sure
of, and an exact solver combines them. 48 questions from the General Social Survey, run once, with
settings chosen on a different survey.

| | statements + solver | writer's own final answer | asked 3 times, with reasoning | asked 3 times, no reasoning |
|---|---|---|---|---|
| Opus 5.6 | **5.2** | 6.0 | 6.9 | 8.2 |
| Haiku 5.5 | **22.1** | 24.7 | 27.8 | 34.7 |

- The gain over asking without reasoning is 3.0 ± 1.2 for Opus and 12.6 ± 6.1 for Haiku.
- The gain over the statement writer's own final answer is small: 0.8 ± 0.6 and 2.6 ± 1.9. Much of
  the benefit comes from writing the statements at all.
- Quantity matters. With 5 statements it was far worse than asking directly, with 10 it was mixed, and
  by 20 it was ahead for both models.
- The "true" answers come from 300 to 860 people each, so even a perfect forecaster would score
  about 2.8 here.

### Statements spread over many facts: no win over asking directly

With links spread across a whole survey, 36 trading days and one month of events, the solver roughly
tied or beat Haiku asked directly, but tied or lost to Opus (`benchmarks/real_world`).

### Metaculus pilot, July 2026: a tie

147 questions with an earlier solver setup. Brier score was 0.1584 against 0.1592 for the direct
answer, a difference of 0.0008 ± 0.0017. Going to 20 general statements per question was no better
and possibly worse (0.0052 ± 0.0033 worse than direct). Details are in `metaculus/experiments.md`.

### Synthetic worlds with known truth: just started

`benchmarks/graph_world` generates worlds from random computational graphs, so any statement's true
value can be counted from 2 million simulated rows. A small 12-fact world can also be solved exactly,
which separates solver error from missing or wrong information.

One world, one run each, 2 link statements per fact, with errors about the size we measured for Opus:

| solver | error against the truth | distance from the exact solution |
|---|---|---|
| ignore all links | 99.6 | 57.6 |
| exact maximum entropy | 33.5 | 0 |
| energy model, Gibbs | 34.1 | 0.8 |
| energy model, mixed sampler, 1,000 steps | 34.5 | 4.5 |
| energy model, HMC, 200 steps (too few to be fair) | 131.8 | 110.0 |
| flow, 1,000 steps | 31.0 | 14.3 |
| flow, 3,000 steps | 39.6 | 8.9 |

All of these ran without extra regularisation, so they show how well each solver solves the plain
problem, not how good it can be. The flow got closer to the exact solution with more training, but
further from the truth.

Exact solver, average of three small worlds:

| statements | error against the truth |
|---|---|
| 2 links per fact, Opus-sized errors | 27 |
| 6 links per fact, Opus-sized errors | 20 |
| 2 links per fact, Haiku-sized errors | 70 |
| 2 links per fact, all as odds ratios, Opus-sized errors | 22 |

### Scale

On four synthetic 300-variable market worlds, the Gibbs solver (with its extra regularisation on) cut
error on unstated same-topic pairs from 53 to 41, compared with using prices alone. In a separate suite, the mixed
sampler clearly helped at 50 and 100 variables but only partly at 200, and HMC fell behind at 100.

## Open questions

1. **Is maximum entropy the right starting point?** It assumes facts are unrelated unless a statement
   says otherwise. In reality facts on the same topic usually are related. Would a hidden variable
   per topic, or regularised links between unstated pairs, do better?
2. **Does this work on future events?** The win so far is on questions about survey respondents.
   What would be a fair, cheap test on events that resolve after the LLM's knowledge cutoff?
3. **What should a stated certainty mean?** Ten statements from one LLM are not ten independent
   observations, but the solver treats their errors as independent.
4. **Should a link be allowed to move a base rate?** Plain maximum entropy sometimes satisfies
   `P(a | b)` by making `b` rarer. Our proposal: fit base rates first, then links with rates held
   fixed, and let rates move only when news arrives.
5. **Which statement forms stack best?** Odds ratios look good. Slopes ("each +1 in x moves y by b")
   work only with an added smoothness rule, and are not in the repo.
6. **Who should choose the statements?** One LLM supplying both the structure and the numbers often
   just reproduces its direct answer. Fixed templates per question type are untested.

**Suggested next step:** add a mode to `graph_world` that aims about 30 statements at one target, then
sweep the number of statements, their accuracy, and the regularisation.

## Repo map

### Solvers, in `calibrated_response/`

| package | what it is | status |
|---|---|---|
| `maxent_sampler` | flow: an invertible network trained by gradient descent | main solver since summer; its `OVERVIEW.md` is the best technical introduction |
| `maxent_smm` | energy model, sampled by HMC or a mixed Gibbs/Metropolis sampler | active; reuses `maxent_sampler` to compile statements |
| `maxent_gibbs` | energy model, exact one-variable-at-a-time sampling and closed-form updates | new in December |
| `tn` | tensor networks | not active, but `maxent_sampler` imports parts of it |
| `maxent_large` | earlier HMC energy model | superseded; `maxent_smm` imports one type from it |
| `maxent` | original grid solver | superseded, but `pipeline.py` still uses it |
| `maxent_pgmax`, `pc`, `energy_models` | belief propagation, probabilistic circuits, other energies | experiments; `pgmax` is not installed |

Consolidating these is planned. The imports noted above have to be untangled first.

### Benchmarks, in `benchmarks/`

| path | truth comes from | purpose |
|---|---|---|
| `graph_world/` | random computational graphs | compare solvers, statement forms and regularisation |
| `real_world/` | two health and social surveys, trading days, one month of events | compare LLM statements + solver with asking directly |
| `market_world.py` | synthetic prediction markets | scale, up to 300 variables |
| `run.py` and its modules | public data tables | older constraint-reconstruction benchmark, barely run |
| `ebm_*.py`, `polymarket_dag_suite.py` | small exact problems and a synthetic exchange | energy-model samplers |

### Everything else

- `models/`, `generation/`, `llm/`: statement types and their text syntax, prompts, LLM clients.
- `metaculus/`: question sets, cached LLM answers, and the July and August experiments.
- `.claude/skills/solver-forecast/`: a step-by-step guide to building one forecast by hand.

## Known problems

- **The December work is not committed.** That covers `maxent_gibbs`, `graph_world`, `real_world`,
  odds ratios, and large changes to `maxent_smm`. A fresh clone will not have any of it.
- `benchmarks/real_world/cache` is 95 MB of downloaded data and is not git-ignored.
- `solver_additions.md`, the solver design log, is staged for deletion, but the forecasting skill
  still refers to it. `README.md` refers to `TESTING_NOTES.md`, which is also staged for deletion.
- Most of the December code was written by AI agents: Claude (`maxent_gibbs`, `graph_world`,
  `real_world`, `market_world`, odds ratios) and Gemini (the `maxent_smm` changes, `ebm_*`,
  `polymarket_dag_suite`). Code review is as welcome as ideas.
- The social survey, trading-day and event questions have already been used as final tests, so
  anything tuned from here on needs fresh questions.

## Running it

```bash
uv venv --python 3.12 && uv pip install -e ".[dev,eval]"

# compare solvers on a world with known truth
python -m benchmarks.graph_world.run --world small:0 --engine levels exact gibbs "mixed:steps=1000" "flow:steps=1000"

# the weak-statement result, from saved LLM answers
python -m benchmarks.real_world.weak gss opus

# tests
python -m pytest tests
```

The full suite last ran on 25 December 2026, on the uncommitted working tree: 255 passed, 1 skipped,
and 5 failed that are marked as known failures. It took 15 minutes in two parallel halves on a laptop
in Low Power Mode.
