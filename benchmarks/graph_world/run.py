"""Tell solvers noisy statements about a world with a known truth, and score what they believe.

    python -m benchmarks.graph_world.run --world medium:0 small:0-3 --engine gibbs mixed "flow:steps=1000" --per-var 2 --noise .25
    python -m benchmarks.graph_world.run --show benchmarks/results/graph_world/*.jsonl

Scores are mean KL(truth || model) in thousandths of a nat; 0 is perfect.
``target`` is the headline: P(target | 2-4 known facts).
"""
import argparse
import json
import os
import time
from itertools import product

import numpy as np

COLUMNS = ["target", "level", "stated", "unstated", "cross", "vs_exact", "broken_logic", "fit", "sample"]


def seeds(spec):
    name, _, s = spec.partition(":"); a, _, b = (s or "0").partition("-"); return [(name, i) for i in range(int(a), int(b or a) + 1)]


def show(rows, by=("world", "per_var", "noise", "form", "trust", "engine")):
    groups = {}
    for r in rows:
        groups.setdefault(tuple(str(r[k]) for k in by), []).append(r)
    vary = [i for i in range(len(by)) if len({k[i] for k in groups}) > 1 or by[i] == "engine"]; print("  ".join(f"{by[i]:>{max(9, *(len(k[i]) for k in groups))}}" for i in vary), "  n", "".join(f"{c:>13}" for c in COLUMNS))
    for k, rs in groups.items():
        print("  ".join(f"{k[i]:>{max(9, *(len(j[i]) for j in groups))}}" for i in vary), f"{len(rs):3d}", "".join(f"{np.mean([r[c] for r in rs if r.get(c) is not None] or [np.nan]):13.3f}" if c == "broken_logic" else
              f"{np.mean([r[c] for r in rs if r.get(c) is not None] or [np.nan]):13.1f}" for c in COLUMNS))


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--world", nargs="+", default=["medium:0"], help="name:seed or name:first-last"); a.add_argument("--engine", nargs="+", default=["levels", "gibbs"])
    a.add_argument("--per-var", type=float, nargs="+", default=[2.], help="link statements per variable"); a.add_argument("--noise", type=float, nargs="+", default=[.25])
    a.add_argument("--form", nargs="+", default=["mix"]); a.add_argument("--trust", type=float, nargs="+", default=[1.]); a.add_argument("--seed", type=int, default=0, help="solver seed")
    a.add_argument("--out", help="append results to this .jsonl; finished runs in it are skipped"); a.add_argument("--show", nargs="+"); a = a.parse_args()
    if a.show:
        return show([json.loads(l) for f in a.show for l in open(f)])
    import jax
    jax.config.update("jax_compilation_cache_dir", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".jax_cache")); jax.config.update("jax_persistent_cache_min_compile_time_secs", .3)   # most of a short run is compiling
    from .engines import run
    from .world import kl, load_world
    key = lambda r: tuple(str(r[k]) for k in ("world", "world_seed", "per_var", "noise", "form", "trust", "engine", "seed")); done = {key(json.loads(l)) for l in open(a.out)} if a.out and os.path.exists(a.out) else set(); rows = []
    for (name, ws), pv, noise, form, trust in product([s for w in a.world for s in seeds(w)], a.per_var, a.noise, a.form, a.trust):
        w = load_world(name, ws); est, stated = w.statements(pv, noise, form, trust); ref = None
        for spec in a.engine:
            row = dict(world=name, world_seed=ws, per_var=pv, noise=noise, form=form, trust=trust, engine=spec, seed=a.seed)
            if key(row) in done:
                continue
            t = time.time()
            try:
                if name == "small" and ref is None:                             # what the statements imply, solved exactly
                    e = run("exact", w, est); ref = w.answer(e["x"], e["w"])["target"], e["gap"]
                f = run(spec, w, est, a.seed); ans = w.answer(f["x"], f["w"]); row.update(w.score(ans, stated), statements=len(est), **{k: f[k] for k in ("fit", "sample", "skipped", "gap") if k in f}, wall=time.time() - t)
                if ref:
                    row.update(vs_exact=float(1e3 * kl(ref[0], ans["target"]).mean()), exact_gap=ref[1])
            except Exception as err:                                            # a solver that crashes is a result too
                row.update(error=f"{type(err).__name__}: {err}"[:300])
            rows.append(row); print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in row.items()}, flush=True)
            if a.out:
                os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True); open(a.out, "a").write(json.dumps(row) + "\n")
    if len(rows) > 1:
        print(); show(rows)


if __name__ == "__main__":
    main()
