"""Aggregate the control lr diagnostic per (task, lr, SC): seed mean +- SE, and SC on - off paired by seed.

AUC, final return and instability use the follow-up analysis code (instability: the NP pre-registered rule,
sc_rl.next_phase.stats.unstable, with the NP J_random). Diagnostics are per-update metrics.jsonl means over
the run and over its last quarter of updates; ps_* are logged every 10 rounds.

    python ctrl_1203/aggregate.py --md ~/report-data-1203-control-lr.md --csv ~/report-data-1203-control-lr.csv
"""

import argparse
import csv
import json
import math
import sys
from pathlib import Path

import numpy as np
from scipy import stats as sps

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sc_rl.followup.analysis import load, summarize  # noqa: E402
from sc_rl.followup.config import load_matrix  # noqa: E402
from sc_rl.next_phase.stats import unstable  # noqa: E402

HERE = Path(__file__).resolve().parent
DIAG = ["clip_fraction", "center_grad_norm", "rel_center_grad", "main_center_cos",
        "ps_mean_norm_of_A_m", "ps_norm_of_mean_A_m", "ps_mean_norm_of_A_m_unbiased", "ps_norm_of_mean_A_m_unbiased"]
OUTCOME = ["undisc_auc", "final_return", "det_final_return"]


def diag_means(path: Path) -> dict:
    rows = [json.loads(line) for line in open(path)]
    out = {}
    for k in DIAG:
        v = [r[k] for r in rows if isinstance(r.get(k), (int, float)) and math.isfinite(r[k]) and r.get("learner_round", 1) != 0]
        if k.startswith("ps_"):  # round 0 has no lag yet; the k-th ps record is at round 10k
            v = [r[k] for r in rows if isinstance(r.get(k), (int, float)) and math.isfinite(r[k])][1:]
        q = v[len(v) * 3 // 4:]
        out[k] = float(np.mean(v)) if v else math.nan
        out[k + "@last25"] = float(np.mean(q)) if q else math.nan
    return out


def mse(xs):
    xs = [x for x in xs if math.isfinite(x)]
    if not xs:
        return math.nan, math.nan, 0
    return float(np.mean(xs)), float(np.std(xs, ddof=1) / math.sqrt(len(xs))) if len(xs) > 1 else math.nan, len(xs)


def fmt(m, se, digits=3):
    if not math.isfinite(m):
        return "–"
    g = lambda x: f"{x:.{digits}g}" if abs(x) < 1e-2 or abs(x) >= 1e4 else f"{x:.{digits}f}"  # noqa: E731
    return g(m) if not math.isfinite(se) else f"{g(m)} ± {g(se)}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--md", required=True)
    ap.add_argument("--csv", required=True)
    a = ap.parse_args()
    M = load_matrix(HERE / "configs" / "experiment_matrix.yaml")
    J = {t: float(v["J_random"]) for t, v in M["next_phase"]["reference"].items()}
    runs = {}
    for d in sorted((HERE / "results" / "runs").iterdir()):
        r = load(d)
        cfg = (r["manifest"] or {}).get("config", {})
        if not cfg:
            continue
        key = (cfg["task"], float(cfg["actor_lr"]), "on" if cfg["method"].endswith("_sc") else "off")
        v = {"state": r["status"], "seed": int(cfg["seed"])}
        if r["status"] == "complete":
            s = summarize(r)
            v.update({k: float(s[k]) for k in OUTCOME})
            v["unstable"] = unstable(r["evals"], J[cfg["task"]])
            v.update(diag_means(d / "metrics.jsonl"))
        runs.setdefault(key, {})[v["seed"]] = v

    cols = OUTCOME + [k for d in DIAG for k in (d, d + "@last25")]
    rows, md = [], []
    md.append("# Control lr diagnostic (2026-12-03)\n")
    md.append("TIS+GAE, fitted critic N, TIS cap c = 1, aux_k 16; Hopper-v5 lag 4, 2M steps; LunarLander-v3 lag 16, "
              "1M steps; seeds 900-909; job 4621037 on one M2 CPU node. Mean ± SE over seeds. Diagnostics are run means "
              "over updates (round 0 excluded), `@last25` over the last quarter. unstable: NP pre-registered rule "
              "(final improvement over J_random < half the best interval improvement).\n")
    md.append("## Per cell\n")
    head = ["task", "lr", "SC", "n done", "unstable", "AUC", "final", "det final", "clip frac", "clip frac last25",
            "‖g_c‖", "rel ‖g_c‖", "rel ‖g_c‖ last25", "cos(g_m,g_c)", "mean‖A m‖", "‖mean A m‖"]
    md.append("| " + " | ".join(head) + " |")
    md.append("|" + "---|" * len(head))
    for key in sorted(runs, key=lambda k: (k[0], k[1], k[2])):
        arm = runs[key]
        done = [v for v in arm.values() if v["state"] == "complete"]
        row = {"task": key[0], "lr": key[1], "sc": key[2], "n_runs": len(arm), "n_complete": len(done),
               "n_unstable": sum(bool(v.get("unstable")) for v in done),
               "failed": ";".join(f"s{s}:{v['state']}" for s, v in arm.items() if v["state"] != "complete")}
        for c in cols:
            m, se, _ = mse([v[c] for v in done])
            row[c + "_mean"], row[c + "_se"] = m, se
        rows.append(row)
        f = lambda c: fmt(row[c + "_mean"], row[c + "_se"])  # noqa: E731
        md.append(f"| {key[0]} | {key[1]:g} | {key[2]} | {len(done)}/{len(arm)} | {row['n_unstable']} | "
                  f"{f('undisc_auc')} | {f('final_return')} | {f('det_final_return')} | {f('clip_fraction')} | "
                  f"{f('clip_fraction@last25')} | {f('center_grad_norm')} | {f('rel_center_grad')} | "
                  f"{f('rel_center_grad@last25')} | {f('main_center_cos')} | {f('ps_mean_norm_of_A_m_unbiased')} | "
                  f"{f('ps_norm_of_mean_A_m_unbiased')} |")

    md.append("\n## SC on − off, paired by seed (mean, 95% t-CI)\n")
    md.append("| task | lr | n pairs | ΔAUC | Δfinal | Δunstable | Δclip frac |")
    md.append("|---|---|---|---|---|---|---|")
    pair_rows = []
    for task, lr in sorted({(k[0], k[1]) for k in runs}):
        on, off = runs.get((task, lr, "on"), {}), runs.get((task, lr, "off"), {})
        seeds = [s for s in sorted(set(on) & set(off)) if on[s]["state"] == off[s]["state"] == "complete"]
        cells = []
        prow = {"task": task, "lr": lr, "n_pairs": len(seeds)}
        for c in ("undisc_auc", "final_return", "unstable", "clip_fraction"):
            d = np.array([float(on[s][c]) - float(off[s][c]) for s in seeds])
            if len(d) > 1:
                h = sps.t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / math.sqrt(len(d))
                prow[f"d_{c}"], prow[f"d_{c}_lo"], prow[f"d_{c}_hi"] = d.mean(), d.mean() - h, d.mean() + h
                cells.append(f"{d.mean():.3g} [{d.mean() - h:.3g}, {d.mean() + h:.3g}]")
            else:
                cells.append("–")
        pair_rows.append(prow)
        md.append(f"| {task} | {lr:g} | {len(seeds)} | " + " | ".join(cells) + " |")

    Path(a.md).expanduser().write_text("\n".join(md) + "\n")
    with open(Path(a.csv).expanduser(), "w", newline="") as fh:
        keys = list(rows[0])
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    with open(Path(a.csv).expanduser().with_name(Path(a.csv).stem + "-paired.csv"), "w", newline="") as fh:
        keys = sorted({k for r in pair_rows for k in r}, key=lambda k: (k not in ("task", "lr", "n_pairs"), k))
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(pair_rows)
    print("\n".join(md))


if __name__ == "__main__":
    main()
