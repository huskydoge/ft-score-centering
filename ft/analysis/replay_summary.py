"""When replay still needs score centering: TIS clip sweep at lag 8 / 32 and PPO's second epoch.
Markdown tables, mean ± std over seeds. Gradient measurements use steps >= 40, after lag 32's
sampler has reached its full staleness."""
import json, re, statistics as st, sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(next((a for a in sys.argv[1:] if not a.startswith("--")), "outputs")) / "fbt_rl/nanochat/mbz-sc-replay"
FIRST = 40


def fmt(v, digits=3):
    v = [x for x in v if x == x]
    if not v:
        return "–"
    return f"{st.mean(v):.{digits}f} ± {st.stdev(v):.{digits}f}" if len(v) > 1 else f"{v[0]:.{digits}f}"


def table(header, rows):
    return ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)] + ["| " + " | ".join(r) + " |" for r in rows]


def load(d):
    rows = [json.loads(l) for l in open(d / "metrics.jsonl")]
    return [r for r in rows if "train/reward" in r], {r["step"]: r for r in rows if "eval/sampled" in r}


def mean(rows, key):
    v = [r[key] for r in rows if key in r]
    return st.mean(v) if v else float("nan")


done_only = "--all" not in sys.argv
lines = []
tis = defaultdict(lambda: defaultdict(list))
ppo = defaultdict(lambda: defaultdict(list))
for d in sorted(ROOT.glob("mbz-*")):
    if done_only and not (d / "DONE").exists():
        continue
    train, evals = load(d)
    late = [r for r in train if r["step"] >= FIRST]
    if m := re.match(r"mbz-scr-lag(\d+)-c([\d.]+)-(tis|tissc)-s\d+$", d.name):
        c = tis[(int(m[1]), float(m[2]), m[3])]
        for k in ("mismatch/clipped", "mismatch/abs_log_ratio"):
            c[k].append(mean(late, k))
        for k in ("bias/cosine", "decompose_tis/cosine_tis_exact", "decompose_tis/cosine_tis_centered_exact",
                  "decompose_tis/drift_share", "decompose_tis/clip_share", "decompose_tis/score_share",
                  "decompose_tis/drift_norm", "decompose_tis/clip_norm", "decompose_tis/score_norm"):
            c[k].append(mean(late, k))
        c["gain"].append(mean(late, "decompose_tis/cosine_tis_centered_exact") - mean(late, "decompose_tis/cosine_tis_exact"))
        c["reward"].append(mean([r for r in train if r["step"] > 150], "train/reward"))
        c["eval"].append(evals.get(200, {}).get("eval/sampled", float("nan")))
    elif m := re.match(r"mbz-ppo-replay1-(none|sc)-s\d+$", d.name):
        c = ppo[m[1]]
        for k in ("bias/cosine", "bias_epoch1/cosine", "decompose_epoch1/cosine_plain_exact",
                  "decompose_epoch1/cosine_centered_exact", "decompose_epoch1/drift_share",
                  "decompose_epoch1/drift_norm", "decompose_epoch1/score_norm", "ppo/clipped_epoch1",
                  "critic/explained_variance"):
            c[k].append(mean(late, k))
        c["reward"].append(mean([r for r in train if r["step"] > 150], "train/reward"))
        c["eval"].append(evals.get(200, {}).get("eval/sampled", float("nan")))

lines += ["## E5a: TIS clip sweep against a stale sampler (replay K=1, group baseline, 200 steps, 3 seeds)", "",
          f"Gradient columns average the measurements every 10 steps from step {FIRST}. Reference: exact likelihood with "
          "full IS. Split of the TIS gradient's error: drift = TIS − (TIS + SC), clip = (TIS + SC) − (SC + full IS), "
          "score = (SC + full IS) − exact. Both runs of a pair measure cos(TIS) and cos(TIS + SC) on their own batches; "
          "\"SC gain\" is their difference on the same batches.", ""]
rows = []
for lag in (8, 32):
    for cap in (1.2, 1.5, 2.0, 5.0):
        for tag in ("tis", "tissc"):
            if not (c := tis.get((lag, cap, tag))):
                continue
            rows.append([str(lag), f"{cap:g}", "TIS + SC" if tag == "tissc" else "TIS", str(len(c["reward"])),
                         fmt(c["mismatch/abs_log_ratio"], 4), fmt(c["mismatch/clipped"], 4), fmt(c["bias/cosine"]),
                         fmt(c["decompose_tis/cosine_tis_exact"]), fmt(c["decompose_tis/cosine_tis_centered_exact"]),
                         fmt(c["gain"], 4), fmt(c["decompose_tis/drift_norm"]), fmt(c["decompose_tis/clip_norm"]),
                         fmt(c["decompose_tis/score_norm"]), fmt(c["decompose_tis/drift_share"]),
                         fmt(c["decompose_tis/clip_share"]), fmt(c["decompose_tis/score_share"]), fmt(c["reward"]),
                         fmt(c["eval"])])
lines += table(["lag", "c", "trained with", "seeds", "per-token abs log p/q", "clipped token fraction",
                "own grad cosine ↑", "cos TIS", "cos TIS + SC", "SC gain", "drift norm", "clip norm", "score norm",
                "drift share", "clip share", "score share", "train reward 151–200 ↑", "eval sampled @200 ↑"], rows)

lines += ["", "## E5b: PPO with replay K=1, two epochs, learned critic (200 steps, 3 seeds)", "",
          "Epoch 0 is compared with the plain on-policy exact gradient (PPO's ratio is 1). Epoch 1 is compared with the "
          "exact likelihood under full IS against the sampler; drift = PPO − (PPO + SC), score = (PPO + SC) − exact, "
          "both measured on the same batch in every run.", ""]
rows = []
for tag in ("none", "sc"):
    if not (c := ppo.get(tag)):
        continue
    rows.append(["PPO + SC" if tag == "sc" else "PPO", str(len(c["reward"])), fmt(c["bias/cosine"]),
                 fmt(c["bias_epoch1/cosine"]), fmt(c["decompose_epoch1/cosine_plain_exact"]),
                 fmt(c["decompose_epoch1/cosine_centered_exact"]), fmt(c["decompose_epoch1/drift_norm"]),
                 fmt(c["decompose_epoch1/score_norm"]), fmt(c["decompose_epoch1/drift_share"]),
                 fmt(c["ppo/clipped_epoch1"], 4), fmt(c["critic/explained_variance"]), fmt(c["reward"]), fmt(c["eval"])])
lines += table(["trained with", "seeds", "epoch 0 cos ↑", "epoch 1 own cos ↑", "epoch 1 cos PPO", "epoch 1 cos PPO + SC",
                "drift norm", "score norm", "drift share", "PPO-clipped token fraction", "critic explained var",
                "train reward 151–200 ↑", "eval sampled @200 ↑"], rows)
print("\n".join(lines))
