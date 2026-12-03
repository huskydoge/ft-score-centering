#!/usr/bin/env python
"""NP Stage 2 mechanism checks from logged per-round metrics (no env steps). See configs/next_phase/STAGE2_PLAN.md.

For each run: metrics.jsonl rows are binned by env_steps / N into 10 bins and averaged within the bin.
For each cell x arm: mean and SE over complete runs of each bin value, plus the whole-run mean.
For each cell: the paired per-seed difference (SC-on minus SC-off) of the whole-run means, with a t CI.

Cell ids follow the frozen analysis convention: task.algo.L<lag>.c<cap>.<N|W|Z>. The resolved weak level D1/D2
maps to W, using configs/next_phase/gates.json. The K token is dropped.

Usage:
  .venv/bin/python scripts/next_phase/mechanism.py --glob 'results/next_phase/runs/fu.np_*' \
      --out results/next_phase/stage2/mechanism.json [--fig-dir results/next_phase/stage2/figures]
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import os
import re
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
METRICS = ["entropy", "log_std_mean", "tail_mass", "taken_tail_mass", "kl_q_p_mean", "clip_fraction",
           "rel_center_grad_unbiased", "center_grad_norm_unbiased", "main_grad_norm", "main_center_cos",
           "value_ev_vs_mc", "actor_grad_norm_raw", "grad_clip_scale", "actor_step_norm", "step_kl",
           "batch_undisc_return", "batch_mean_length", "adv_raw_std", "ess_weight_frac"]
NBINS = 10
RUN_RE = re.compile(r"^fu\.(?P<block>[^.]+)\.(?P<task>[a-z]+)\.(?P<method>[a-z_]+)\.L(?P<lag>\d+)\.c(?P<cap>[0-9.]+)"
                    r"\.(?P<level>Nplus|N|D1|D2|Z)(?:\.K\d+)?(?:\.lr(?P<lr>[0-9.e-]+))?\.s(?P<seed>\d+)$")


IGNORE_LR = False                            # --ignore-lr: pair arms run at different lrs (the lr confirm)


def weak_map() -> dict:
    p = ROOT / "configs" / "next_phase" / "gates.json"
    out = {}
    if p.exists():
        g = json.load(open(p))
        for task, t in g.get("resolved", {}).get("tasks", {}).items():
            out[task] = t.get("W")
    return out


def parse(run_id: str, wmap: dict) -> dict | None:
    m = RUN_RE.match(run_id)
    if not m:
        return None
    d = m.groupdict()
    algo = "vtrace" if d["method"].startswith("vtrace") else "tis_gae"
    arm = "on" if d["method"].endswith("_sc") else "off"
    lvl = d["level"]
    if d["block"] != "pilot_stress" and lvl in ("D1", "D2") and wmap.get(d["task"]) == lvl:
        lvl = "W"
    cap = d["cap"].rstrip("0").rstrip(".") if "." in d["cap"] else d["cap"]
    cell = f"{d['task']}.{algo}.L{d['lag']}.c{cap}.{lvl}"
    if d.get("lr") and not IGNORE_LR:
        cell += f".lr{d['lr']}"
    return {"block": d["block"], "task": d["task"], "algo": algo, "arm": arm, "cell": cell, "seed": int(d["seed"]),
            "lr": d.get("lr")}


def run_summary(run_dir: str) -> dict | None:
    rd = Path(run_dir)
    try:
        st = json.load(open(rd / "status.json"))
    except Exception:  # noqa: BLE001
        return None
    if st.get("state") != "complete":
        return {"run_id": rd.name, "state": st.get("state")}
    N = json.load(open(rd / "manifest.json"))["config"]["nominal_steps"]
    acc = defaultdict(lambda: defaultdict(list))
    whole = defaultdict(list)
    with open(rd / "metrics.jsonl") as f:
        for line in f:
            r = json.loads(line)
            b = min(NBINS - 1, int(NBINS * r["env_steps"] / N))
            for k in METRICS:
                v = r.get(k)
                if isinstance(v, (int, float)) and v is not None and math.isfinite(v):
                    acc[k][b].append(float(v))
                    whole[k].append(float(v))
    bins = {k: [float(np.mean(acc[k][b])) if acc[k][b] else None for b in range(NBINS)] for k in acc}
    return {"run_id": rd.name, "state": "complete", "bins": bins,
            "whole": {k: float(np.mean(v)) for k, v in whole.items()}}


def mean_se(xs):
    xs = [x for x in xs if x is not None and math.isfinite(x)]
    if not xs:
        return None
    a = np.asarray(xs)
    return {"mean": float(a.mean()), "se": float(a.std(ddof=1) / math.sqrt(len(a))) if len(a) > 1 else None,
            "n": int(len(a))}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--glob", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--fig-dir", default=None)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--ignore-lr", action="store_true", help="drop the .lr tag from the cell name (pairs arms at different lrs)")
    a = ap.parse_args()
    global IGNORE_LR
    IGNORE_LR = a.ignore_lr
    wmap = weak_map()
    dirs = sorted(glob.glob(a.glob))
    with ProcessPoolExecutor(a.workers) as ex:
        sums = [s for s in ex.map(run_summary, dirs, chunksize=8) if s]
    cells = defaultdict(lambda: {"off": {}, "on": {}})
    states = defaultdict(lambda: defaultdict(int))
    lrs = defaultdict(lambda: {"off": set(), "on": set()})
    for s in sums:
        p = parse(s["run_id"], wmap)
        if p is None:
            continue
        states[p["cell"]][f"{p['arm']}:{s['state']}"] += 1
        if s["state"] == "complete":
            if p["seed"] in cells[p["cell"]][p["arm"]]:
                raise ValueError(f"duplicate (cell, arm, seed) {p['cell']} {p['arm']} {p['seed']}: narrow the glob")
            cells[p["cell"]][p["arm"]][p["seed"]] = s
            lrs[p["cell"]][p["arm"]].add(p.get("lr") or "default")
    out = {"glob": a.glob, "nbins": NBINS, "metrics": METRICS, "weak_map": wmap, "ignore_lr": bool(a.ignore_lr),
           "cells": {}}
    from scipy import stats as sst
    for cell, arms in sorted(cells.items()):
        c = {"states": dict(states[cell]), "arms": {}, "paired_whole": {},
             "lr_by_arm": {k: sorted(v) for k, v in lrs[cell].items()}}
        for arm, runs in arms.items():
            if not runs:
                continue
            c["arms"][arm] = {"n": len(runs), "bins": {}, "whole": {}}
            for k in METRICS:
                c["arms"][arm]["bins"][k] = [mean_se([r["bins"].get(k, [None] * NBINS)[b] for r in runs.values()])
                                             for b in range(NBINS)]
                c["arms"][arm]["whole"][k] = mean_se([r["whole"].get(k) for r in runs.values()])
        common = sorted(set(arms["off"]) & set(arms["on"]))
        for k in METRICS:
            d = [arms["on"][s]["whole"].get(k) - arms["off"][s]["whole"].get(k) for s in common
                 if arms["on"][s]["whole"].get(k) is not None and arms["off"][s]["whole"].get(k) is not None]
            if len(d) >= 3:
                d = np.asarray(d)
                h = float(sst.t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / math.sqrt(len(d)))
                c["paired_whole"][k] = {"n": int(len(d)), "mean": float(d.mean()), "ci": [float(d.mean() - h),
                                                                                          float(d.mean() + h)]}
        out["cells"][cell] = c
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w") as f:
        json.dump(out, f, indent=1)
    print(f"wrote {a.out}: {len(out['cells'])} cells from {len(sums)} runs")
    if a.fig_dir:
        figures(out, Path(a.fig_dir))


def figures(out: dict, fig_dir: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig_dir.mkdir(parents=True, exist_ok=True)
    show = ["entropy", "log_std_mean", "tail_mass", "kl_q_p_mean", "rel_center_grad_unbiased", "value_ev_vs_mc",
            "grad_clip_scale", "batch_undisc_return"]
    x = (np.arange(NBINS) + 0.5) / NBINS
    for cell, c in out["cells"].items():
        ks = [k for k in show if any(c["arms"].get(arm, {}).get("bins", {}).get(k) and
                                     any(v for v in c["arms"][arm]["bins"][k]) for arm in ("off", "on"))]
        if not ks:
            continue
        fig, axs = plt.subplots(1, len(ks), figsize=(2.6 * len(ks), 2.4))
        axs = np.atleast_1d(axs)
        for ax, k in zip(axs, ks):
            for arm, col in (("off", "#4C72B0"), ("on", "#DD8452")):
                bins = c["arms"].get(arm, {}).get("bins", {}).get(k)
                if not bins:
                    continue
                m = np.array([b["mean"] if b else np.nan for b in bins])
                se = np.array([b["se"] if b and b["se"] is not None else 0.0 for b in bins])
                ax.plot(x, m, color=col, label=f"SC-{arm}")
                ax.fill_between(x, m - se, m + se, color=col, alpha=0.25, lw=0)
            ax.set_title(k, fontsize=7)
            ax.tick_params(labelsize=6)
            ax.set_xlabel("fraction of N", fontsize=6)
        axs[0].legend(fontsize=6)
        fig.suptitle(cell, fontsize=8)
        fig.tight_layout()
        fig.savefig(fig_dir / f"mechanism_{cell}.png", dpi=150)
        plt.close(fig)


if __name__ == "__main__":
    main()
