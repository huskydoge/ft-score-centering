"""Per-step sampler-trainer KL (and train reward) of block-1 TIS vs TIS+SC runs, seed means, 10-step smoothing."""
import json, sys, statistics as st
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(sys.argv[1] if len(sys.argv) > 1 else "outputs")  # the outputs directory; tables and plots go there
RUNS = ROOT / "fbt_rl/nanochat/mbz-final"
W = 10

def curve(name, key):
    per_seed = []
    for s in range(3):
        rows = [json.loads(l) for l in open(RUNS / f"mbz-b1-{name}-s{s}/metrics.jsonl")]
        v = [r[key] for r in rows if key in r]
        per_seed.append([st.mean(v[max(0, i - W + 1): i + 1]) for i in range(len(v))])
    n = min(map(len, per_seed))
    return [st.mean(p[i] for p in per_seed) for i in range(n)]

configs = [f"lag{l}-c{c}" for l in (8, 32) for c in (1.2, 2, 5)]
fig, axes = plt.subplots(2, len(configs), figsize=(3.2 * len(configs), 6), sharex=True)
rows = []
for j, cfg in enumerate(configs):
    for m, color in (("tis", "#dd8452"), ("tissc", "#4c72b0")):
        kl, reward = curve(f"{cfg}-{m}", "mismatch/kl_sampler_trainer"), curve(f"{cfg}-{m}", "train/reward")
        axes[0, j].plot(range(1, len(kl) + 1), kl, color=color, label=m)
        axes[1, j].plot(range(1, len(reward) + 1), reward, color=color, label=m)
        rows.append((cfg, m, [kl[i - 1] for i in (25, 50, 100, 150, 200)]))
    axes[0, j].set_title(cfg); axes[0, j].set_yscale("log")
    axes[1, j].set_xlabel("step")
axes[0, 0].set_ylabel("KL(sampler||trainer) / token"); axes[1, 0].set_ylabel("train reward")
axes[0, 0].legend()
fig.tight_layout(); fig.savefig(ROOT / "final_kl_curves.png", dpi=130)
print("| config | method | KL@25 | @50 | @100 | @150 | @200 |\n|---|---|---|---|---|---|---|")
for cfg, m, v in rows:
    print(f"| {cfg} | {m} | " + " | ".join(f"{x:.4f}" for x in v) + " |")
