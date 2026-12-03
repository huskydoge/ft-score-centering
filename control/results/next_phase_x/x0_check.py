"""X0 manipulation check (configs/next_phase_x/X_DESIGN.md): S(N+) with the frozen G2 statistic vs S(N)."""
import json, glob, sys
from pathlib import Path
import numpy as np
from sc_rl.next_phase import drift as DR
from sc_rl.followup.analysis import load, summarize
names = ["diag_%03d" % int(round(100 * f)) for f in
         [0.1, 0.2, 0.3, 0.4, 0.5, 0.51, 0.52, 0.53, 0.6, 0.7, 0.8, 0.9, 0.91, 0.92, 0.93]]
def rows_for(pattern):
    runs = sorted(glob.glob(pattern))
    jobs = [(r, n, 4, 1024, 5, True) for r in runs for n in names]
    rows = DR.run_pool(DR.split_checkpoint, jobs, workers=4)
    for row, (r, *_ ) in zip(rows, jobs):
        row["seed"] = int(Path(r).name.rsplit(".s", 1)[1])
    return runs, rows
def main():
    out = {}
    for key, pat in (("N+", "results/next_phase_x/runs/fu.pilot_stress.hopper.tis_gae.L4.c1.Nplus.K16.s*"),
                     ("N", "results/next_phase/runs/fu.pilot_stress.hopper.tis_gae.L4.c1.N.K16.s*")):
        runs, rows = rows_for(pat)
        p = DR.pooled(rows, n_boot=10000, lower_q=0.10, seed=0)
        ev = []
        aucs = [summarize(load(Path(r)))["undisc_auc"] for r in runs]
        for r in runs:
            v = [json.loads(l).get("value_ev_vs_mc") for l in open(Path(r) / "metrics.jsonl")]
            ev.append(float(np.nanmean([x for x in v if x is not None])))
        out[key] = {"S": p["S"], "S_lb10": p["bootstrap"]["lower_bound"], "S_by_seed": p["S_by_seed"],
                    "n_checkpoints": p["n_checkpoints"], "noise_var_ratio": p["noise_var_ratio_sc_over_base"],
                    "value_ev_mean": float(np.mean(ev)), "auc": aucs, "auc_median": float(np.median(aucs))}
        print(key, json.dumps(out[key]))
    json.dump(out, open("results/next_phase_x/x0_check.json", "w"), indent=1)


if __name__ == "__main__":
    main()
