"""Accumulation check (mbz-b5-acc-*): per-probe vs accumulated cosine and drift, seed means at probe milestones."""
import json, sys, statistics as st
from collections import defaultdict
from pathlib import Path

RUNS = Path(sys.argv[1] if len(sys.argv) > 1 else "outputs") / "fbt_rl/nanochat/mbz-final"
KEYS = ["bias/cosine", "accumulate/cosine_total", "accumulate/cosine_window", "accumulate/drift_norm",
        "accumulate/drift_total_norm", "accumulate/drift_window_norm", "accumulate/drift_coherence",
        "accumulate/drift_total_cosine_exact"]
g = defaultdict(list)
for d in sorted(RUNS.glob("mbz-b5-acc-*")):
    rows = [json.loads(l) for l in open(d / "metrics.jsonl")]
    g[d.name.removeprefix("mbz-b5-acc-").rsplit("-s", 1)[0]].append(rows)
for key in sorted(g):
    print(f"\n### {key} ({len(g[key])} seeds)\n")
    print("| step | " + " | ".join(k.split("/")[1] for k in KEYS) + " | kl (10-step) |")
    print("|---|" + "---|" * (len(KEYS) + 1))
    for step in (46, 96, 146, 196):  # probe logs: step 1, 6, ...; windows of 10 probes end at 46, 96, ...
        cells = []
        for k in KEYS:
            v = [r[k] for rows in g[key] for r in rows if r["step"] == step and k in r]
            cells.append(f"{st.mean(v):.3f}" if v else "–")
        kl = [r["mismatch/kl_sampler_trainer"] for rows in g[key] for r in rows
              if step - 10 < r["step"] <= step and "mismatch/kl_sampler_trainer" in r]
        print(f"| {step} | " + " | ".join(cells) + f" | {st.mean(kl):.4f} |")
    ev = [[r for r in rows if "eval/sampled" in r][-1] for rows in g[key]]
    print(f"\nfinal eval sampled {st.mean(e['eval/sampled'] for e in ev):.3f}, greedy {st.mean(e['eval/greedy'] for e in ev):.3f}")
