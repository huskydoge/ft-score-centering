"""CSV tables for the four experiment groups added to the final report (12-06/07).

    Group 1 (block6_kpass_replay_lag): K-pass K=1/2/3 vs hidden-state replay K=1, group baseline, TIS c=2 (+SC).
    Group 2 (block7_clip_sweep): TIS cap c in {1.2, 2, 5} x lag {8, 32}, batch baseline, K-pass K=1 and K=2.
    Group 3 (block8_fixed_length): fixed response length T=256/1024 (rl.ignore_stop), replay vs K=1 vs K=2;
        per-run curves of eval vs cumulative sampling/trainer seconds, logged transfer bytes, and the
        link speed at which shipping the replay states costs as much as the second pass of K=2.
    Group 4 (block9_state_quant): replay with states fake-quantized to bf16/fp8/int8/int4, lags 8/32.

Also writes per-cell step timings (rollout vs score+backward) and the seed-paired replay vs no-replay
(K-pass K=1) comparison at lags 8/32, which needs the released ft-final and ft-sc-replay runs.
Run lists: ft/runs/final/t1-*, t2-*, t3-*, sq-*. Groups 3 and 4 use rl.ignore_stop, rl.sample_chunk and method.state_quant.

    python -m ft.analysis.additions --outputs outputs --out results
"""

import argparse
import csv
import json
import math
import re
import statistics as st
from collections import defaultdict
from pathlib import Path

from ft.analysis.export import done, export_block, mean, read, run_values, se, write

SOURCES = [
    ("block6_kpass_replay_lag", "ft-todo", r"ft-t1-(.+)-s(\d+)"),
    ("block7_clip_sweep", "ft-todo", r"ft-t2-(.+)-s(\d+)"),
    ("block8_fixed_length", "ft-todo3", r"ft-t3-(.+)-s(\d+)"),
    ("block9_state_quant", "ft-todo-sq", r"ft-sq-(.+)-s(\d+)"),
]


def fmt(xs) -> str:
    xs = [x for x in xs if not math.isnan(x)]
    return f"{mean(xs):.3f} ± {se(xs):.3f}" if len(xs) > 1 else (f"{xs[0]:.3f}" if xs else "")


def last_attempt(path: Path) -> list[dict]:
    """metrics.jsonl rows of the last attempt (a retried run appends from step 0 again)."""
    rows = [json.loads(line) for line in open(path / "metrics.jsonl")]
    return rows[max(i for i, r in enumerate(rows) if r["step"] == 0):]


def export_timing(out: Path, nanochat: Path) -> None:
    times = defaultdict(lambda: defaultdict(list))
    for block, folder, pattern in SOURCES[:2] + SOURCES[3:]:
        for path, match in done(nanochat / folder, pattern):
            train, _ = read(path)
            for key in ("time/rollout", "time/score_backward", "time/step"):
                times[(block, match[1])][key].append(st.median(r[key] for r in train if key in r))
    write(out / "additions_step_seconds.csv", ["block", "cell", "n", "rollout_s", "score_backward_s", "step_s"],
          [[b, c, len(v["time/step"]), *[st.median(v[k]) for k in ("time/rollout", "time/score_backward", "time/step")]]
           for (b, c), v in sorted(times.items())])


def export_replay_vs_kpass(out: Path, nanochat: Path) -> None:
    """Replay K=1 vs K-pass K=1 (no replay), c=2, seed-paired, at lags 8/32 for each baseline."""
    sides = {"batch": (("ft-final", "ft-b1-lag{}-c2-{}"), ("ft-todo", "ft-t2-kpass1-lag{}-c2-{}")),
             "group": (("ft-sc-replay", "ft-scr-lag{}-c2-{}"), ("ft-final", "ft-b2-kpass1-lag{}-{}"))}
    rows = []
    for baseline, ((f1, p1), (f2, p2)) in sides.items():
        for lag in (8, 32):
            for c in ("tis", "tissc"):
                a = {int(m[1]): run_values(p) for p, m in done(nanochat / f1, re.escape(p1.format(lag, c)) + r"-s(\d+)")}
                b = {int(m[1]): run_values(p) for p, m in done(nanochat / f2, re.escape(p2.format(lag, c)) + r"-s(\d+)")}
                seeds = sorted(set(a) & set(b))
                if not seeds:
                    continue
                d = [b[s]["eval"] - a[s]["eval"] for s in seeds]
                rows.append([baseline, lag, c, len(a), mean(v["eval"] for v in a.values()), mean(v["cos"] for v in a.values()),
                             len(b), mean(v["eval"] for v in b.values()), mean(v["cos"] for v in b.values()),
                             len(seeds), mean(d), se(d)])
    if rows:
        write(out / "additions_replay_vs_kpass1.csv",
              ["baseline", "lag", "correction", "replay_n", "replay_eval", "replay_cos", "kpass1_n", "kpass1_eval",
               "kpass1_cos", "paired_n", "eval_kpass1_minus_replay_mean", "eval_kpass1_minus_replay_se"], rows)


def export_fixed_length(out: Path, nanochat: Path) -> None:
    curves = out / "fixed_length_curves"
    curves.mkdir(parents=True, exist_ok=True)
    cells = defaultdict(list)
    for path, match in done(nanochat / "ft-todo3", r"ft-t3-(T\d+)-(replay1|kpass\d)-(.+)-s(\d+)"):
        rows = last_attempt(path)
        cum_s = cum_t = 0.0
        steps = []
        with open(curves / f"{path.name}.csv", "w", newline="") as f:
            w = csv.writer(f, lineterminator="\n")
            w.writerow(["step", "cum_sampling_s", "cum_trainer_s", "bytes_states", "bytes_topk", "eval_sampled", "eval_greedy"])
            for r in rows:
                if "time/rollout" in r:
                    cum_s += r["time/rollout"]
                    cum_t += r["time/score_backward"]
                    steps.append(r)
                if "eval/sampled" in r:
                    w.writerow([r["step"], f"{cum_s:.2f}", f"{cum_t:.2f}", "", "", r["eval/sampled"], r["eval/greedy"]])
                elif "time/rollout" in r:
                    w.writerow([r["step"], f"{cum_s:.2f}", f"{cum_t:.2f}", r["bytes/states"], r["bytes/topk"], "", ""])
        evals = [r for r in rows if "eval/sampled" in r]
        cells[(match[1], match[2])].append({
            "sampling_s": st.median(r["time/rollout"] for r in steps),
            "trainer_s": st.median(r["time/score_backward"] for r in steps),
            "states_mb": st.median(r["bytes/states"] for r in steps) / 1e6,
            "topk_mb": st.median(r["bytes/topk"] for r in steps) / 1e6,
            "eval_start": evals[0]["eval/sampled"], "eval_final": evals[-1]["eval/sampled"]})
    keys = ["sampling_s", "trainer_s", "states_mb", "topk_mb", "eval_start", "eval_final"]
    rows = []
    for (length, method), runs in sorted(cells.items()):
        row = [length, method, len(runs)]
        for k in keys:
            row += [mean(r[k] for r in runs), se([r[k] for r in runs])]
        # Break-even link speed: replay ships the states instead of running K=2's second pass, so the two cost the
        # same when states_bytes / speed = trainer_s(K=2) - trainer_s(replay).
        if method == "replay1" and (length, "kpass2") in cells:
            saved = mean(r["trainer_s"] for r in cells[(length, "kpass2")]) - mean(r["trainer_s"] for r in runs)
            row.append(mean(r["states_mb"] for r in runs) * 8e6 / saved / 1e9 if saved > 0 else math.nan)
        else:
            row.append(math.nan)
        rows.append(row)
    write(out / "block8_fixed_length_summary.csv",
          ["T", "method", "n", *[f"{k}_{s}" for k in keys for s in ("mean", "se")], "break_even_gbps_vs_kpass2"], rows)


def export_state_quant_bytes(out: Path, nanochat: Path) -> None:
    rows = {}
    for path, match in done(nanochat / "ft-todo-sq", r"ft-sq-replay-lag\d+-(\w+)-.+-s\d+"):
        if (path / "state_quant.json").exists():
            rows[match[1]] = json.loads((path / "state_quant.json").read_text())["bytes_per_token"]
    if rows:
        write(out / "block9_state_quant_bytes.csv", ["state_quant", "bytes_per_token"],
              [[k, rows[k]] for k in ("bf16", "fp8", "int8", "int4") if k in rows])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--outputs", type=Path, default=Path("outputs"))
    parser.add_argument("--out", type=Path, default=Path("results"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    nanochat = args.outputs / "fbt_rl/nanochat"
    for block, folder, pattern in SOURCES:
        cells = defaultdict(dict)
        for path, match in done(nanochat / folder, pattern):
            cells[match[1]][int(match[2])] = run_values(path)
        if cells:
            export_block(args.out, block, cells)
            print(block, {c: len(v) for c, v in sorted(cells.items())})
    export_timing(args.out, nanochat)
    export_replay_vs_kpass(args.out, nanochat)
    export_fixed_length(args.out, nanochat)
    export_state_quant_bytes(args.out, nanochat)


if __name__ == "__main__":
    main()
