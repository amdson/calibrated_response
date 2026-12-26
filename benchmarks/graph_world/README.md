# Graph worlds: ground-truth statements about a known distribution

A world is a random computational graph over random numbers (`world.py`). Each
node starts as a random number, then nodes are repeatedly replaced by a mix of
themselves and a random function of two others. The last version of every node
is read out as yes/no facts or numbers; earlier versions and three shared
drivers stay hidden. Rows are independent, so the truth of any statement is a
count over 2 million of them.

A solver is told a noisy level for every fact, the logic (date ladders,
single-winner groups), and some noisy link statements. It is scored on
questions it was not told about.

| world | what it is | median same-topic link | cross-topic |
|---|---|---|---|
| `loose` | 5 topics of 12, 1.5 updates per node | 0.41 | 0.02 |
| `medium` | 4 updates | about 0.8 | about 0.09 |
| `tight` | 8 updates | above 1.0 | about 0.2 |
| `survey` | 60 facts, no topics or logic, links as strong as in a social survey | about 0.25 | |
| `small` | one 12-fact `medium` topic, small enough to solve exactly | about 1.0 | |

Links are sizes of the log odds ratio. The survey one is measured on real data;
the event-like ones are judgement, so a solver is only better if it wins on all.

## Scores

Mean KL(truth || model) in thousandths of a nat, 0 is perfect.

* `target`: P(target | 2-4 known facts). The headline.
* `level`, `stated`, `unstated`, `cross`: single facts, pairs with and without a statement, pairs from different topics.
* `vs_exact` (`small` only): distance from the exact maximum-entropy answer to the same statements. This part is the solver's fault; the rest of `target` is missing or wrong information.
* `broken_logic`: largest probability given to something impossible on a date ladder.

## Running it

    python -m benchmarks.graph_world.run --world medium:0-2 --engine levels gibbs mixed "flow:steps=3000,lr=.002" --out benchmarks/results/graph_world/x.jsonl
    python -m benchmarks.graph_world.run --show benchmarks/results/graph_world/x.jsonl
    python -m pytest tests/graph_world

`--per-var` sets how many statements, `--noise` how wrong they are (about .25
for Opus and .8 for Haiku in earlier tests), `--form` how links are phrased
(`given`, `both`, `or`, `mix`) and `--trust` whether the solver is told the
right error size. Finished runs in `--out` are skipped, so a run can be resumed.
Delete `benchmarks/results/graph_world_cache` after changing `world.py`.

Engines: `levels` (ignores links), `exact`, `gibbs` (`maxent_gibbs`), `mixed`
and `hmc` (`maxent_smm`), `flow` (`maxent_sampler`).
