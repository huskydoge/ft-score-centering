"""E1 table: per method and baseline, mean ± std over seeds of the train reward in the first 5 and last
50 steps, the last 50 steps' response length, eval accuracy at the start and end, and the gradient cosine against the exact gradient."""
import json, re, statistics as st, sys
from collections import defaultdict
from pathlib import Path

root = Path(sys.argv[1] if len(sys.argv) > 1 else "outputs/fbt_rl/nanochat/mbz-e1")
cells = defaultdict(lambda: defaultdict(list))
for d in sorted(root.glob("mbz-e1-*")):
    m = re.match(r"mbz-e1-(.+)-(group|batch)-s(\d+)$", d.name)
    rows = [json.loads(l) for l in open(d / "metrics.jsonl")]
    train = {r["step"]: r for r in rows if "train/reward" in r}
    evals = {r["step"]: r for r in rows if "eval/sampled" in r}
    steps = max(train, default=0)
    if not steps:
        continue
    c = cells[(m[1], m[2])]
    c["steps"].append(steps)
    c["start"].append(st.mean(train[s]["train/reward"] for s in range(1, 6) if s in train))
    if steps >= 600:
        c["end"].append(st.mean(train[s]["train/reward"] for s in range(551, 601)))
        c["tokens"].append(st.mean(train[s]["train/response_tokens"] for s in range(551, 601)))
        c["eval_end"].append(evals[600]["eval/sampled"])
    c["eval_start"].append(evals[0]["eval/sampled"])
    cos = [r["bias/cosine"] for r in rows if "bias/cosine" in r]
    if any(v != v for r in rows for v in r.values() if isinstance(v, float)):
        print("NaN in", d.name)
    if cos and steps >= 600:
        c["cosine"].append(st.mean(cos))


def fmt(v, digits=3):
    if not v:
        return "–"
    return f"{st.mean(v):.{digits}f} ± {st.stdev(v):.{digits}f}" if len(v) > 1 else f"{v[0]:.{digits}f}"


order = ["exact"] + [f"kpass{k}-{c}" for k in (1, 2, 3) for c in ("none", "sc", "tis")] + ["replay1-none"]
print("| method | baseline | seeds done | train reward 1–5 ↑ | train reward 551–600 ↑ | eval sampled step 0 ↑ "
      "| eval sampled step 600 ↑ | grad cosine vs exact ↑ | response tokens 551–600 |")
print("|---|---|---|---|---|---|---|---|---|")
for method in order:
    for baseline in ("group", "batch"):
        c = cells.get((method, baseline))
        if c:
            print(f"| {method} | {baseline} | {len(c['end'])}/{len(c['steps'])} | {fmt(c['start'])} | {fmt(c['end'])} "
                  f"| {fmt(c['eval_start'])} | {fmt(c['eval_end'])} | {fmt(c['cosine'], 4)} | {fmt(c['tokens'], 1)} |")
