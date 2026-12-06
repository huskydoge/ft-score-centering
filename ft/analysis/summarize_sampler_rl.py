"""Per-run and per-config summary of the sampler-mismatch RL runs (report, Appendix "Sampler-side mismatch details").

A resumed run logs the steps after its last checkpoint twice; the last occurrence of each step wins.
Held-out accuracy is averaged over the last three evals (steps 250-300) and over all evals (area
under the curve, a learning-speed measure); train reward over the last 50 steps. Runs are named
<setting>-<correction> with corrections none, tis, sc and sctis; a setting's on-policy reference is
the onpolicy run with the same lr tag (e.g. reuse4-lr5e-6 and onpolicy-lr5e-6), looked up in every
root given, so the second batch can use the first batch's reference.

    python -m ft.analysis.summarize_sampler_rl outputs/fbt_rl/nanochat/rl-sampler
    python -m ft.analysis.summarize_sampler_rl outputs/fbt_rl/nanochat/rl-sampler-strong outputs/fbt_rl/nanochat/rl-sampler
"""

import argparse
import json
from pathlib import Path


def load(path: Path) -> tuple[dict, dict]:
    train, evals = {}, {}
    for line in path.read_text().splitlines():
        row = json.loads(line)
        (evals if "eval/sampled" in row else train)[row["step"]] = row
    return train, evals


def mean(values) -> float:
    values = list(values)
    return sum(values) / len(values) if values else float("nan")


def summarize_run(path: Path) -> dict:
    train, evals = load(path)
    late = [evals[s] for s in sorted(evals) if s >= 250]
    curve = [evals[s] for s in sorted(evals) if s > 0]
    return {"steps": max(train), "evals": sorted(evals),
            "sampled": mean(r["eval/sampled"] for r in late), "greedy": mean(r["eval/greedy"] for r in late),
            "sampled_auc": mean(r["eval/sampled"] for r in curve),
            "final_sampled": evals[max(evals)]["eval/sampled"], "final_greedy": evals[max(evals)]["eval/greedy"],
            "reward": mean(train[s]["train/reward"] for s in train if s > 250),
            "kl": mean(r["mismatch/kl_sampler_trainer"] for r in train.values()),
            "clipped": mean(r.get("mismatch/clipped", 0.0) for r in train.values()),
            "cosine": mean(r["bias/cosine"] for r in train.values() if "bias/cosine" in r),
            "relative_error": mean(r["bias/relative_error"] for r in train.values() if "bias/relative_error" in r),
            "zero_signal": mean(train[s]["train/zero_signal_groups"] for s in train if s > 250),
            "tokens": mean(r["train/response_tokens"] for r in train.values())}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("roots", type=Path, nargs="+", help="the first root is summarized; later ones only supply references")
    args = parser.parse_args()
    runs, references = {}, {}
    for index, root in enumerate(args.roots):
        for path in sorted(root.glob("*-s[0-9]/metrics.jsonl")):
            name, seed = path.parent.name.rsplit("-s", 1)
            if index == 0:
                runs.setdefault(name, {})[int(seed)] = summarize_run(path)
            if name.startswith("onpolicy"):
                references.setdefault(name, {}).setdefault(int(seed), summarize_run(path))
    columns = ["sampled", "greedy", "sampled_auc", "reward", "kl", "clipped", "cosine", "zero_signal", "tokens"]
    print(f"{'run':<22} seed " + " ".join(f"{c:>11}" for c in columns))
    for name, seeds in runs.items():
        for seed, row in sorted(seeds.items()):
            flag = "" if row["steps"] == 300 and 300 in row["evals"] else "  INCOMPLETE"
            print(f"{name:<22} {seed:>4} " + " ".join(f"{row[c]:>11.4f}" for c in columns) + flag)
    print("\nPaired contrasts per seed (held-out sampled, last three evals | area under curve | train reward):")
    settings = [n.removesuffix("-none") for n in runs if n.endswith("-none") and not n.startswith("onpolicy")]
    for setting in settings:
        tag = setting[setting.find("-lr"):] if "-lr" in setting else ""
        for treated, base in (("sc", "none"), ("sctis", "tis"), ("tis", "none"), (None, "none")):
            a = runs.get(f"{setting}-{treated}") if treated else references.get(f"onpolicy{tag}-none")
            b = runs.get(f"{setting}-{base}")
            if not a or not b:
                continue
            label = f"{setting}: {treated or 'onpolicy'} - {base}"
            parts = [f"s{s} {a[s]['sampled'] - b[s]['sampled']:+.4f} | {a[s]['sampled_auc'] - b[s]['sampled_auc']:+.4f}"
                     f" | {a[s]['reward'] - b[s]['reward']:+.4f}" for s in sorted(set(a) & set(b))]
            print(f"  {label:<34} " + "    ".join(parts))
    print(json.dumps(runs, indent=1), file=open(args.roots[0] / "summary.json", "w"))


if __name__ == "__main__":
    main()
