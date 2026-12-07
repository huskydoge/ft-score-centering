"""Markdown tables (mean ± SE over seeds, plus relative error and median step seconds) for the added groups,
and seed-paired TIS+SC − TIS differences, built on ft/analysis/tables.py.

    python -m ft.analysis.additions_tables --outputs outputs ft-todo:ft-t1- ft-todo:ft-t2- ft-todo-sq:ft-sq-replay-
"""

import argparse
import json
import math
import statistics as st
from pathlib import Path

from ft.analysis import tables as T

T.PROBE["relerr"] = "bias/relative_error"
_base = T.run_values


def run_values(path: Path) -> dict:
    out = _base(path)
    seconds = [r["time/step"] for r in map(json.loads, open(path / "metrics.jsonl")) if r.get("time/step") is not None]
    out["sec"] = st.median(seconds) if seconds else math.nan
    return out


T.run_values = run_values
COLS = ["cos", "drift", "reweight", "score", "relerr", "kl", "eval", "greedy", "sec"]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--outputs", type=Path, default=Path("outputs"))
    parser.add_argument("specs", nargs="+", help="FOLDER:PREFIX")
    args = parser.parse_args()
    root = args.outputs / "fbt_rl/nanochat"
    for spec in args.specs:
        folder, prefix = spec.split(":")
        g = T.load(root / folder, prefix)
        print(f"\n### {folder}/{prefix}*\n\nMean ± SE over seeds (DONE runs only); sec = median s/step.\n")
        print("| group | n | " + " | ".join(COLS) + " |\n|---|---|" + "---|" * len(COLS))
        for k in sorted(g):
            r = g[k].values()
            print(f"| {k} | {len(r)} | " + " | ".join(T.mean_se([x[c] for x in r]) for c in COLS) + " |")
        rows = []
        for k in sorted(g):
            o = k[:-3] + "tissc" if k.endswith("-tis") else None
            if o and o in g:
                seeds = sorted(set(g[k]) & set(g[o]))
                cells = []
                for c in ("cos", "score", "eval", "greedy"):
                    d = [g[o][s][c] - g[k][s][c] for s in seeds]
                    se = st.stdev(d) / math.sqrt(len(d)) if len(d) > 1 else math.nan
                    cells.append(f"{st.mean(d):+.3f} ± {se:.3f}" + (" **" if se == se and abs(st.mean(d)) > 2 * se else ""))
                rows.append(f"| {o} − {k} | {len(seeds)} | " + " | ".join(cells) + " |")
        if rows:
            print("\nSeed-paired TIS+SC − TIS, mean ± SE; ** = |mean| > 2 SE.\n\n"
                  "| difference | seeds | cos | score | eval | greedy |\n|---|---|---|---|---|---|")
            print("\n".join(rows))


if __name__ == "__main__":
    main()
