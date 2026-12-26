# Real-world joints from LLM statements

Can a solver turn an LLM's base rates and conditional probabilities into a joint that holds up in reality?

| set | one row is | facts | rows | use |
|---|---|---|---|---|
| `nhanes` | a US adult, health survey 2017-20 | 110 | 8,544 | tuning |
| `gss` | a US adult, General Social Survey 2024 | 128 | 3,986 | final test |
| `days` | a US trading day, 2 Nov - 22 Dec 2026 | 59 | 36 | final test, after the models' cutoffs |
| `month` | 1 Nov - 15 Dec 2026 itself | 160 | 1 | final test, after the models' cutoffs |

`month` has 164 questions, written and hashed (`month_questions.sha256`) before any outcome was looked up.
`month_outcomes.json` holds every answer with its source. Four are void because the sources did not settle them.

## Fairness rules
- Forecasters see `name: fact` descriptions only, and may only read their prompt and write their answer.
- The forecaster that writes statements never sees the held-out questions, which code picks at random.
- Survey rows are split in half: "true" inputs come from one half, scores from the other.
- Tune on `nhanes` only. `gss`, `days` and `month` have now been used once; "solver, normal trust" was chosen after
  seeing them, so it needs a new test (another month, or another survey wave).

## Run
```
python -m benchmarks.real_world.run nhanes who=opus     # one forecaster per process is quicker; results/ gets the scores
python -m benchmarks.real_world.run gss who=haiku
python -m benchmarks.real_world.run days month
python -m benchmarks.real_world.elicit OUTDIR            # prompts for a new forecaster; add `month_ask` for the half-revealed month
python -m benchmarks.real_world.month_resolve            # recompute outcomes
```
To test another solver, add `engine(names, prices, links, link_sd) -> {"x": bool samples, "b":, "W":}` to `engines.py`.
Without `b, W` (a pairwise energy) the reveal-half scores are skipped. A new forecaster also needs an entry in `LINK_SD`.

## Odds ratios (`pairs.py`)
Forecasters give both sides of a link, `[a, b, P(a | b), P(a | not b)]`, and the same answers are read as one conditional,
as two, or as `OR(a, b)`. `python -m benchmarks.real_world.pairs gss opus [true]`; `true` swaps in true base rates, as if
markets supplied them. Settings were fixed on `nhanes`; `gss` and `days` ran once.
`haiku_gss_pairs.json` is answered backwards throughout (P(b | a) instead of P(a | b)). It is kept as written: that is a mistake
forecasters make, and an odds ratio does not notice it.

## Many weak statements, one prediction (`weak.py`)
P(target | 3 or 4 facts about a person), 24 `nhanes` questions for tuning and 48 `gss` questions for the test. A forecaster writes
about 30 ranges per question that it is 90% sure of, never the target given more than two facts; an exact solver turns them into the answer.
`python -m benchmarks.real_world.weak gss opus [stack]`. Error on the test (millinats, lower is better):

| | solver, statements only | writer's own final | three reasoned | three direct |
|---|---|---|---|---|
| Opus | 5.2 | 6.0 | 6.9 | 8.2 |
| Haiku | 22.1 | 24.7 | 27.8 | 34.7 |

The gain over direct answers is clear; the gain over the statement writer's own final answer is small (0.8 +- 0.6 and 2.6 +- 1.9).
With every statement made exactly true the solver reaches 2.0, so accuracy of the statements is the limit. `gss` questions are now used.

## Scores (millinats, lower is better)
- `single`, `stated`, `pairs`, `two`, `three`: KL from the true probability given 0, 1, 1, 2 or 3 known facts.
- `half`: reveal a random half of a row, predict the rest; mean log loss per fact.
- `(8)` / "same cases as asked directly": `half` on the few rows the LLM also answered directly.
