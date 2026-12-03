"""Reward vs trainer compute for the E1 K-sweep (mbz-e1): final eval and train reward at matched seconds."""
import glob, json, sys, statistics as st
from collections import defaultdict
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(sys.argv[1] if len(sys.argv) > 1 else "outputs")  # the outputs directory; tables and plots go there
RUNS = ROOT / "fbt_rl/nanochat/mbz-e1"
NOMINAL = {"kpass1": 1.19, "replay1": 1.19, "kpass2": 1.84, "kpass3": 2.47, "exact": 17.2}
WINDOW = 25

def load(path):
    rows = [json.loads(l) for l in open(path)]
    train = [r for r in rows if "train/reward" in r]
    evals = [(r["step"], r["eval/sampled"]) for r in rows if "eval/sampled" in r]
    return train, evals

def smoothed_at(train, seconds, budget):
    """Mean train reward of the WINDOW steps ending at the last step within the budget."""
    idx = max((i for i, t in enumerate(seconds) if t <= budget), default=None)
    if idx is None:
        return float("nan")
    return st.mean(r["train/reward"] for r in train[max(0, idx - WINDOW + 1): idx + 1])

groups = defaultdict(list)
for f in sorted(RUNS.glob("*/metrics.jsonl")):
    name = f.parent.name.removeprefix("mbz-e1-")
    key = name.rsplit("-s", 1)[0]
    train, evals = load(f)
    lik = key.split("-")[0]
    measured, total = [], 0.0
    for r in train:
        total += r["time/step"]
        measured.append(total)
    nominal = [NOMINAL[lik] * r["step"] for r in train]
    groups[key].append({"train": train, "evals": evals, "measured": measured, "nominal": nominal})

budgets = [("K=1 run (714 s)", 600 * 1.19), ("K=3 run (1482 s)", 600 * 2.47), ("2 h (7200 s)", 7200.0),
           ("exact run (10320 s)", 600 * 17.2)]

def mean_sd(xs):
    xs = [x for x in xs if x == x]
    if not xs:
        return "–"
    return f"{st.mean(xs):.3f} ± {st.stdev(xs) / len(xs) ** 0.5:.3f}" if len(xs) > 1 else f"{xs[0]:.3f}"

order = lambda k: (["exact", "kpass1", "kpass2", "kpass3", "replay1"].index(k.split("-")[0]),
                   k.split("-")[-1], ["none", "tis", "sc"].index(k.split("-")[1]) if k.count("-") == 2 else -1)
keys = sorted(groups, key=order)
lines = ["# Reward vs compute (E1 K-sweep, mbz-e1, chain_sum t3-4 d2, 600 steps, 5 seeds)", "",
         "Compute is trainer wall time on one H200, excluding bias probes and evaluation. Train reward is the "
         f"mean over the {WINDOW} steps ending at the budget (the sampler is the exact decoder, so it is the "
         "policy's own reward); a run that finishes before the budget contributes its last window. "
         "Nominal uses fixed s/step (K=1 and replay 1.19, K=2 1.84, K=3 2.47, exact 17.2); measured sums each run's "
         "logged time/step, which also charges longer responses. Values are mean ± SE over seeds.", ""]
for clock in ("nominal", "measured"):
    lines += [f"## {clock} seconds", "",
              "| method | baseline | s/step | eval sampled @600 | " + " | ".join(b for b, _ in budgets) + " |",
              "|---|---|---|---|" + "---|" * len(budgets)]
    for k in keys:
        runs = groups[k]
        parts = k.split("-")
        method, baseline = "-".join(parts[:-1]), parts[-1]
        sps = st.mean(r[clock][-1] / r["train"][-1]["step"] for r in runs)
        final = [r["evals"][-1][1] for r in runs]
        cells = [mean_sd([smoothed_at(r["train"], r[clock], b) for r in runs]) for _, b in budgets]
        lines.append(f"| {method} | {baseline} | {sps:.2f} | {mean_sd(final)} | " + " | ".join(cells) + " |")
    lines.append("")
(ROOT / "reward_vs_compute.md").write_text("\n".join(lines) + "\n")

fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
colors = {"none": "#c44e52", "tis": "#dd8452", "sc": "#4c72b0"}
styles = {"kpass1": "-", "kpass2": "--", "kpass3": ":", "replay1": "-."}
for ax, baseline in zip(axes, ("group", "batch")):
    for k in keys:
        if not k.endswith(baseline):
            continue
        runs = groups[k]
        lik = k.split("-")[0]
        n = min(len(r["train"]) for r in runs)
        x = [st.mean(r["nominal"][i] for r in runs) for i in range(n)]
        y = [st.mean(st.mean(rr["train/reward"] for rr in r["train"][max(0, i - WINDOW + 1): i + 1]) for r in runs)
             for i in range(n)]
        if lik == "exact":
            ax.plot(x, y, color="black", lw=2, label="exact")
        else:
            corr = k.split("-")[1]
            ax.plot(x, y, color=colors[corr], ls=styles[lik], label=f"{lik} {corr}")
    ax.set_xscale("log"); ax.set_xlabel("trainer seconds (nominal s/step)"); ax.set_title(f"{baseline} baseline")
    ax.grid(alpha=0.3)
axes[0].set_ylabel(f"train reward ({WINDOW}-step mean, 5 seeds)")
axes[1].legend(fontsize=7, ncol=2)
fig.tight_layout(); fig.savefig(ROOT / "reward_vs_compute.png", dpi=150)
