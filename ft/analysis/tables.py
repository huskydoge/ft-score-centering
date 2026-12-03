"""Seed-mean tables with standard errors for the final-report blocks on M2, and seed-paired differences.

Groups are run names without the -sSEED suffix; per-run metrics are means over probes after step 0, and eval
is the last evaluation. Paired differences match seeds, which share prompts and the first rollouts.

    python ft/analysis/tables.py --outputs outputs > tables.md
"""

import argparse
import json
import math
import statistics as st
from collections import defaultdict
from pathlib import Path

PROBE = {"cos": "bias/cosine", "drift": "decompose/drift_share", "reweight": "decompose/reweight_share",
         "score": "decompose/score_share", "tis.drift": "decompose_tis/drift_share",
         "tis.clip": "decompose_tis/clip_share", "tis.score": "decompose_tis/score_share",
         "kl": "mismatch/kl_sampler_trainer"}
BLOCKS = [("Block 1: replay, batch baseline, lag x TIS cap", "mbz-final", "mbz-b1-"),
          ("Block 1 reference: replay, group baseline (mbz-sc-replay, job 3037089)", "mbz-sc-replay", "mbz-scr-"),
          ("Block 2: K-pass K=1, group baseline, lag", "mbz-final", "mbz-b2-"),
          ("Block 3: fixed sampler weight offset eps 0.01, sync replay", "mbz-final", "mbz-b3-"),
          ("Accumulation check: batch baseline, probe every 5 steps", "mbz-final", "mbz-b5-acc-")]
PAIRS = [("tis", "tissc"), ("none", "sc")]


def run_values(path: Path) -> dict:
    rows = [json.loads(line) for line in open(path / "metrics.jsonl")]
    out = {}
    for short, key in PROBE.items():
        v = [r[key] for r in rows if r.get(key) is not None and r["step"] > 0]
        out[short] = st.mean(v) if v else math.nan
    evals = [r for r in rows if "eval/sampled" in r]
    out["eval"], out["greedy"] = evals[-1]["eval/sampled"], evals[-1]["eval/greedy"]
    return out


def mean_se(xs) -> str:
    xs = [x for x in xs if not math.isnan(x)]
    if not xs:
        return "–"
    if len(xs) == 1:
        return f"{xs[0]:.3f}"
    return f"{st.mean(xs):.3f} ± {st.stdev(xs) / math.sqrt(len(xs)):.3f}"


def load(root: Path, prefix: str) -> dict:
    groups = defaultdict(dict)
    for d in sorted(root.glob(prefix + "*")):
        if (d / "DONE").exists():
            name, seed = d.name.removeprefix(prefix).rsplit("-s", 1)
            groups[name][int(seed)] = run_values(d)
    return groups


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--outputs", type=Path, default=Path("outputs"))
    args = parser.parse_args()
    cols = ["cos", "drift", "reweight", "score", "tis.drift", "tis.clip", "tis.score", "kl", "eval", "greedy"]
    for title, folder, prefix in BLOCKS:
        groups = load(args.outputs / "fbt_rl/nanochat" / folder, prefix)
        print(f"\n### {title}\n\nMean ± SE over seeds; shares are of the summed squared error norms.\n")
        print("| group | n | " + " | ".join(cols) + " |\n|---|---|" + "---|" * len(cols))
        for g in sorted(groups):
            runs = groups[g].values()
            print(f"| {g} | {len(runs)} | " + " | ".join(mean_se([r[c] for r in runs]) for c in cols) + " |")
        rows = []
        for g in sorted(groups):
            for a, b in PAIRS:
                if g.endswith(a) and g.removesuffix(a) + b in groups or f"-{a}-" in g and g.replace(f"-{a}-", f"-{b}-") in groups:
                    other = g.removesuffix(a) + b if g.endswith(a) else g.replace(f"-{a}-", f"-{b}-")
                    seeds = sorted(set(groups[g]) & set(groups[other]))
                    cells = []
                    for c in ("cos", "eval", "greedy"):
                        d = [groups[other][s][c] - groups[g][s][c] for s in seeds]
                        se = st.stdev(d) / math.sqrt(len(d)) if len(d) > 1 else math.nan
                        flag = " **" if se == se and abs(st.mean(d)) > 2 * se else ""
                        cells.append(f"{st.mean(d):+.3f} ± {se:.3f}{flag}")
                    rows.append(f"| {other} − {g} | {len(seeds)} | " + " | ".join(cells) + " |")
        if rows:
            print("\nSeed-paired differences, mean ± SE; ** marks |mean| > 2 SE.\n")
            print("| difference | seeds | cos | eval | greedy |\n|---|---|---|---|---|")
            print("\n".join(rows))


if __name__ == "__main__":
    main()
