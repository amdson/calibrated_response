"""Fit maxent_gibbs to synthetic prediction-market worlds and score its answers.

    python -m benchmarks.run_market_world --n 300 --seeds 5 6

Scores are mean KL(truth || model) in thousandths of a nat, lower is better:
single markets, pairs a statement was made about, pairs without one, triples,
and pairs from different topics.  "prices only" ignores every joint statement.
"""
import argparse
import json
import pathlib
import time

from benchmarks.market_world import load_world, model_answers, price_answers, score
from calibrated_response.maxent_gibbs import fit

if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--n", type=int, default=300); a.add_argument("--seeds", type=int, nargs="+", default=[0]); a.add_argument("--rounds", type=int, default=100)
    a.add_argument("--plain", action="store_true", help="no outlier handling, no link prior"); a.add_argument("--cache", default="benchmarks/results/market_world_cache"); a.add_argument("--out")
    a = a.parse_args(); rows = []
    for seed in a.seeds:
        w = load_world(a.cache, a.n, seed); t = time.time()
        f = fit(w.variables, w.estimates, rounds=a.rounds, **(dict(outliers=0, link_prior=False) if a.plain else {})); t = time.time() - t
        for name, ans in (("prices only", price_answers(w)), ("gibbs", model_answers(w, f.sample(200_000)))):
            rows.append(dict(n=a.n, seed=seed, model=name, fit_seconds=round(t, 1) if name == "gibbs" else None, **{k: round(float(v), 2) for k, v in score(w, ans).items()})); print(rows[-1], flush=True)
    if a.out:
        pathlib.Path(a.out).parent.mkdir(parents=True, exist_ok=True); pathlib.Path(a.out).write_text(json.dumps(rows, indent=1))
