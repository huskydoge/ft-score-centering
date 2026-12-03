"""Midway tables for the MBZUAI FBT RL grid: E1 (methods x baselines), E2 (bias decomposition) and
E3 (sampler logit noise), as Markdown. Cells are mean ± std over seeds."""
import json, re, statistics as st, sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(sys.argv[1] if len(sys.argv) > 1 else "outputs") / "fbt_rl/nanochat"  # argument: the outputs directory


def runs(directory, prefix):
    for d in sorted((ROOT / directory).glob(prefix + "*")):
        rows = [json.loads(l) for l in open(d / "metrics.jsonl")]
        yield d.name, [r for r in rows if "train/reward" in r], {r["step"]: r for r in rows if "eval/sampled" in r}


def fmt(v, digits=3):
    v = [x for x in v if x == x]
    if not v:
        return "–"
    return f"{st.mean(v):.{digits}f} ± {st.stdev(v):.{digits}f}" if len(v) > 1 else f"{v[0]:.{digits}f}"


def window(train, key, a, b):
    return st.mean(r[key] for r in train if a <= r["step"] <= b)


def table(header, rows):
    out = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    return out + ["| " + " | ".join(r) + " |" for r in rows]


lines = ["# FBT RL midway results (MBZUAI H200)", ""]

# E1
cells = defaultdict(lambda: defaultdict(list))
for name, train, evals in runs("mbz-e1", "mbz-e1-"):
    m = re.match(r"mbz-e1-(.+)-(group|batch)-s\d+$", name)
    c = cells[(m[1], m[2])]
    c["start"].append(window(train, "train/reward", 1, 5))
    c["end"].append(window(train, "train/reward", 551, 600))
    c["eval"].append(evals[600]["eval/sampled"])
    c["tokens"].append(window(train, "train/response_tokens", 551, 600))
    c["cos"].append(st.mean(r["bias/cosine"] for r in train if "bias/cosine" in r) if "exact" not in m[1] else float("nan"))
    c["step"].append(st.median(r["time/step"] for r in train))
methods = ["exact"] + [f"kpass{k}-{c}" for k in (1, 2, 3) for c in ("none", "sc", "tis")] + ["replay1-none"]
lines += ["## E1: likelihood x correction x baseline (600 steps, 5 seeds)", ""]
lines += table(["method", "baseline", "seeds", "train reward 1–5 ↑", "train reward 551–600 ↑", "eval sampled @600 ↑",
                "grad cosine vs exact ↑", "response tokens 551–600", "H200 s/step (median) ↓"],
               [[m, b, str(len(c["end"])), fmt(c["start"]), fmt(c["end"]), fmt(c["eval"]), fmt(c["cos"]),
                 fmt(c["tokens"], 1), fmt(c["step"], 2)]
                for m in methods for b in ("group", "batch") if (c := cells.get((m, b)))])

# E2 and E3: decomposition columns present in each setting
def decomposition(prefix, pattern, steps):
    cells = defaultdict(lambda: defaultdict(list))
    for name, train, evals in runs("mbz-e2e3", prefix):
        key = re.match(pattern, name).groups()
        c = cells[key]
        measured = [r for r in train if "decompose/drift_share" in r]
        for k in measured[0]:
            if k.startswith(("decompose/", "bias/cosine")) or k == "mismatch/abs_log_ratio":
                c[k].append(st.mean(r[k] for r in measured if k in r))
        c["abs_log_ratio_all"].append(window(train, "mismatch/abs_log_ratio", 1, steps))
        c["start"].append(window(train, "train/reward", 1, 5))
        c["end"].append(window(train, "train/reward", steps - 49, steps))
        c["tokens"].append(window(train, "train/response_tokens", steps - 49, steps))
        if steps in evals:
            c["eval"].append(evals[steps]["eval/sampled"])
    return cells


e2 = decomposition("mbz-e2-", r"mbz-e2-(.+)-(group|batch)-s\d+$", 100)
lines += ["", "## E2: bias decomposition (100 steps, measured every 10, 3 seeds)", "",
          "On policy (sync K-pass): drift = plain − SC, score = SC − exact. Stale sampler (lag): drift = plain − SC, "
          "reweight = SC − (SC + full IS), score = (SC + full IS) − exact with full IS. Norms are relative to the exact "
          "gradient's norm; shares are of the summed squared norms.", ""]
order = ["kpass1-sync-sc", "kpass2-sync-sc", "kpass3-sync-sc", "replay1-lag2-tis", "replay1-lag8-tis"]
rows = []
for s in order:
    for b in ("group", "batch"):
        c = e2[(s, b)]
        g = lambda k: fmt(c.get(f"decompose/{k}", []))
        rows.append([s, b, str(len(c["start"])), fmt(c["abs_log_ratio_all"], 4), fmt(c["bias/cosine"]),
                     g("drift_norm"), g("reweight_norm"), g("score_norm"), g("drift_share"), g("reweight_share"),
                     g("score_share")])
lines += table(["setting (trained with)", "baseline", "seeds", "per-token abs log p/q", "grad cosine vs reference ↑",
                "drift norm", "reweight norm", "score norm", "drift share", "reweight share", "score share"], rows)

e3 = decomposition("mbz-e3-", r"mbz-e3-replay1-noise([\d.]+)-(none|sc|tis)-batch-s\d+$", 600)
lines += ["", "## E3: replay K=1 with sampler logit noise (batch baseline, 600 steps, 5 seeds)", "",
          "Reference gradient: exact likelihood with full importance weights against the noisy sampler.", ""]
rows = []
for sigma in ("0.25", "0.37", "1.9"):
    for corr in ("none", "sc", "tis"):
        c = e3[(sigma, corr)]
        g = lambda k: fmt(c.get(f"decompose/{k}", []))
        rows.append([sigma, corr, str(len(c["start"])), fmt(c["abs_log_ratio_all"], 4), fmt(c["start"]), fmt(c["end"]),
                     fmt(c["eval"]), fmt(c["bias/cosine"]), g("drift_share"), g("reweight_share"), g("score_share"),
                     fmt(c["tokens"], 1)])
lines += table(["sigma", "correction", "seeds", "per-token abs log p/q", "train reward 1–5 ↑", "train reward 551–600 ↑",
                "eval sampled @600 ↑", "grad cosine vs reference ↑", "drift share", "reweight share", "score share",
                "response tokens 551–600"], rows)
print("\n".join(lines))
