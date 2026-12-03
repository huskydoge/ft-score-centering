"""CSV tables of the final-report runs on M2: per run, per cell (mean and SE over seeds) and seed-paired differences.

A cell is a run name without its seed. `*_late` columns average probes from step 40, once lag 32's sampler has
reached its full staleness; the other probe columns average every probe after step 0. Unfinished runs are skipped.

    python ft/analysis/export.py --outputs outputs --out results
"""

import argparse
import csv
import json
import math
import re
import statistics as st
from collections import defaultdict
from pathlib import Path

PROBES = {
    "cos": "bias/cosine", "relative_error": "bias/relative_error",
    "drift_share": "decompose/drift_share", "reweight_share": "decompose/reweight_share",
    "score_share": "decompose/score_share", "drift_norm": "decompose/drift_norm",
    "tis_drift_share": "decompose_tis/drift_share", "tis_clip_share": "decompose_tis/clip_share",
    "tis_score_share": "decompose_tis/score_share", "tis_cos": "decompose_tis/cosine_tis_exact",
    "tis_centered_cos": "decompose_tis/cosine_tis_centered_exact",
    "epoch2_cos": "bias_epoch1/cosine", "epoch2_drift_share": "decompose_epoch1/drift_share",
    "epoch2_drift_norm": "decompose_epoch1/drift_norm", "epoch2_score_norm": "decompose_epoch1/score_norm",
    "epoch2_cos_plain": "decompose_epoch1/cosine_plain_exact",
    "epoch2_cos_centered": "decompose_epoch1/cosine_centered_exact",
}
STEPS = {
    "kl": "mismatch/kl_sampler_trainer", "abs_log_ratio": "mismatch/abs_log_ratio",
    "tis_clipped": "mismatch/clipped", "ppo_clipped": "mismatch/ppo_clipped",
    **{f"ppo_{k}_epoch{e}": f"ppo/{k}_epoch{e}" for k in ("kl", "clipped") for e in (1, 2, 3)},
}


def mean(values) -> float:
    values = list(values)
    return st.mean(values) if values else math.nan


def se(values) -> float:
    return st.stdev(values) / math.sqrt(len(values)) if len(values) > 1 else math.nan


def read(path: Path) -> tuple[list[dict], list[dict]]:
    rows = [json.loads(line) for line in open(path / "metrics.jsonl")]
    return [r for r in rows if "train/reward" in r], [r for r in rows if "eval/sampled" in r]


def run_values(path: Path) -> dict:
    train, evals = read(path)
    out = {}
    for name, key in PROBES.items():
        out[name] = mean(r[key] for r in train if key in r)
        out[name + "_late"] = mean(r[key] for r in train if key in r and r["step"] >= 40)
    for name, key in STEPS.items():
        out[name] = mean(r[key] for r in train if key in r)
    last = train[-1]["step"]
    out["steps"] = last
    out["train_reward_last50"] = mean(r["train/reward"] for r in train if r["step"] > last - 50)
    out["step_seconds_median"] = st.median(r["time/step"] for r in train)
    out["eval_start"] = evals[0]["eval/sampled"]
    out["eval"], out["greedy"] = evals[-1]["eval/sampled"], evals[-1]["eval/greedy"]
    out["eval_last50_steps"] = mean(e["eval/sampled"] for e in evals if e["step"] >= last - 50)
    return out


def done(directory: Path, pattern: str):
    for path in sorted(directory.glob("*")):
        if (path / "DONE").exists() and (match := re.fullmatch(pattern, path.name)):
            yield path, match


def collect(nanochat: Path) -> dict[str, dict[str, dict[int, dict]]]:
    """block -> cell -> seed -> metrics."""
    blocks = defaultdict(lambda: defaultdict(dict))
    sources = [
        ("block0_group_clip_sweep", "mbz-sc-replay", r"mbz-scr-(.+)-s(\d+)"),
        ("block0_ppo_replay", "mbz-sc-replay", r"mbz-ppo-replay1-(none|sc)-s(\d+)"),
        ("block0_ppo_replay", "mbz-final", r"mbz-ppo-replay1-(sc-token)-s(\d+)"),
        ("block1_batch_grid", "mbz-final", r"mbz-b1-(.+)-s(\d+)"),
        ("block1_accumulation", "mbz-final", r"mbz-b5-acc-(.+)-s(\d+)"),
        ("block2_kpass_lag", "mbz-final", r"mbz-b2-(.+)-s(\d+)"),
        ("block3_weight_offset", "mbz-final", r"mbz-b3-(.+)-s(\d+)"),
    ]
    for block, folder, pattern in sources:
        for path, match in done(nanochat / folder, pattern):
            cell = {"sc": "sc-entry"}.get(match[1], match[1]) if block == "block0_ppo_replay" else match[1]
            blocks[block][cell][int(match[2])] = run_values(path)
    # Block 5: a cell is start checkpoint, rollout reuse or on-policy, lr, method and PPO centering gate.
    for start, folder in (("k3cont", "mbz-reuse-fix-k3cont"), ("k3cont", "mbz-reuse-fix-k3cont-token"),
                          ("k3cont", "mbz-reuse-fix-k3cont-seeds"), ("k3", "mbz-reuse-fix-k3-token")):
        for path, match in done(nanochat / folder, r"(reuse4|onpolicy)(-lr5e-6)?-(.+)-s(\d+)"):
            method = match[3] if match[3] in ("none", "tis") or match[3].endswith("-token") else match[3] + "-entry"
            cell = f"{start}/{match[1]}/lr{'5e-6' if match[2] else '2e-6'}/{method}"
            blocks["block5_reuse"][cell][int(match[4])] = run_values(path)
    return blocks


def pairs(cells: dict):
    """(a, b) cells that differ only in adding score centering, or in its PPO gate."""
    swaps = (("tis", "tissc"), ("none", "sc"), ("sc-entry", "sc-token"), ("none", "sc-entry"), ("none", "sc-token"),
             ("tis", "sctis-token"), ("tis", "sctis-entry"), ("none", "tis"), ("sctis-entry", "sctis-token"))
    for a in sorted(cells):
        for old, new in swaps:
            b, n = re.subn(rf"(^|[-/]){old}$", rf"\g<1>{new}", a)
            if n and b in cells:
                yield a, b


def write(path: Path, header: list[str], rows: list[list]) -> None:
    with open(path, "w", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(header)
        writer.writerows([["" if isinstance(v, float) and math.isnan(v) else
                           f"{v:.6g}" if isinstance(v, float) else v for v in row] for row in rows])


def export_block(out: Path, block: str, cells: dict) -> None:
    metrics = [m for m in next(iter(next(iter(cells.values())).values()))
               if any(not math.isnan(r[m]) for runs in cells.values() for r in runs.values())]
    write(out / f"{block}_runs.csv", ["cell", "seed", *metrics],
          [[c, s, *[cells[c][s][m] for m in metrics]] for c in sorted(cells) for s in sorted(cells[c])])
    rows = []
    for c in sorted(cells):
        row = [c, len(cells[c])]
        for m in metrics:
            values = [r[m] for r in cells[c].values() if not math.isnan(r[m])]
            row += [mean(values), se(values)]
        rows.append(row)
    write(out / f"{block}_cells.csv", ["cell", "n", *[f"{m}_{k}" for m in metrics for k in ("mean", "se")]], rows)
    rows = []
    for a, b in pairs(cells):
        for m in metrics:
            seeds = sorted(set(cells[a]) & set(cells[b]))
            diffs = [cells[b][s][m] - cells[a][s][m] for s in seeds]
            diffs = [d for d in diffs if not math.isnan(d)]
            if diffs:
                rows.append([b, a, m, len(diffs), mean(diffs), se(diffs)])
    if rows:
        write(out / f"{block}_paired.csv", ["cell", "minus_cell", "metric", "n", "mean", "se"], rows)


def export_reward_vs_compute(out: Path, nanochat: Path) -> None:
    nominal = {"kpass1": 1.19, "replay1": 1.19, "kpass2": 1.84, "kpass3": 2.47, "exact": 17.2}
    budgets, window = (714.0, 1482.0, 7200.0, 10320.0), 25
    groups = defaultdict(list)
    for path, match in done(nanochat / "mbz-e1", r"mbz-e1-(.+)-(group|batch)-s(\d+)"):
        groups[match[1], match[2]].append(read(path))
    rows = []
    for (method, baseline), runs in sorted(groups.items()):
        per_step = nominal[method.split("-")[0]]
        values = defaultdict(list)
        for train, evals in runs:
            clocks = {"nominal": [per_step * r["step"] for r in train], "measured": []}
            for r in train:
                clocks["measured"].append((clocks["measured"][-1] if clocks["measured"] else 0) + r["time/step"])
            values["step_seconds_mean"].append(mean(r["time/step"] for r in train))
            values["step_seconds_median"].append(st.median(r["time/step"] for r in train))
            values["eval_at_600"].append(evals[-1]["eval/sampled"])
            values["train_reward_551_600"].append(mean(r["train/reward"] for r in train if r["step"] > 550))
            for clock, seconds in clocks.items():
                for budget in budgets:
                    index = max((i for i, t in enumerate(seconds) if t <= budget), default=None)
                    values[f"reward_{clock}_{budget:.0f}s"].append(
                        math.nan if index is None else
                        mean(r["train/reward"] for r in train[max(0, index - window + 1): index + 1]))
        row = [method, baseline, len(runs), per_step]
        for v in values.values():
            row += [mean(v), se(v)]
        rows.append(row)
    write(out / "reward_vs_compute.csv",
          ["method", "baseline", "n", "step_seconds_nominal", *[f"{m}_{k}" for m in values for k in ("mean", "se")]],
          rows)


def export_accumulation(out: Path, nanochat: Path) -> None:
    rows = []
    for path, match in done(nanochat / "mbz-final", r"mbz-b5-acc-(.+)-s(\d+)"):
        for r in read(path)[0]:
            if "accumulate/cosine_total" in r:
                rows.append({"cell": match[1], "seed": int(match[2]), "step": r["step"], "cos": r["bias/cosine"],
                             **{k.split("/")[1]: v for k, v in r.items() if k.startswith("accumulate/")}})
    write(out / "block1_accumulation_probes.csv", list(rows[0]), [list(r.values()) for r in rows])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--outputs", type=Path, default=Path("outputs"))
    parser.add_argument("--out", type=Path, default=Path("docs/final_results/tables"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    nanochat = args.outputs / "fbt_rl/nanochat"
    for block, cells in collect(nanochat).items():
        export_block(args.out, block, cells)
        print(block, {c: len(v) for c, v in sorted(cells.items())})
    export_reward_vs_compute(args.out, nanochat)
    export_accumulation(args.out, nanochat)


if __name__ == "__main__":
    main()
