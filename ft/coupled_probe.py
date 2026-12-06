"""Do corrections on top of replay fix a bfloat16 sampler's bias? A coupled-sampling test.

Per batch, a float32 and a bfloat16 sampler decode the same prompts with shared Gumbel noise, so
their rollouts agree except where bf16 changes a choice. The reference is replay K=1 on the
float32 rollouts, which has no mismatch (its values equal the sampler's); each method runs replay
K=1 on the bf16 rollouts with or without SC and TIS. Over M batches the mean difference from the
reference is that method's bias from bf16 sampling, reported relative to the mean reference
gradient with its standard error. The objective is the reward, with a constant baseline.

    python -m ft.coupled_probe --checkpoint .../sft-k3-long --terms 4 8 12 --out coupled.json
"""

import argparse
from contextlib import nullcontext
import json
from pathlib import Path

import torch

from . import rg_data
from .common import setup_device
from .losses import Correction
from .nanochat_fbt import left_pad, load, sample
from .rl_nanochat import accumulate, flat_grad

METHODS = {"replay1": Correction(), "replay1/sc": Correction(center=True), "replay1/tis": Correction(tis=2.0),
           "replay1/sc+tis": Correction(tis=2.0, center=True)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--terms", type=int, nargs="+", required=True)
    parser.add_argument("--digits", type=int, default=2)
    parser.add_argument("--prompts", type=int, default=16)
    parser.add_argument("--group", type=int, default=8)
    parser.add_argument("--batches", type=int, default=16)
    parser.add_argument("--baseline", type=float, default=0.5)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    device = setup_device(0)
    torch.backends.cuda.matmul.allow_tf32 = False
    model, tokenizer = load(args.checkpoint, device)
    results = []
    for terms in args.terms:
        data = rg_data.dataset(40_000 + terms, args.prompts * args.batches, (terms, terms), (args.digits, args.digits))
        reference_sum = 0.0
        diff_sum = {name: 0.0 for name in METHODS}
        diff_sq = {name: 0.0 for name in METHODS}
        same_tokens, total_tokens, rewards = 0, 0, {"fp32": [], "bf16": []}
        for b in range(args.batches):
            entries = [data[b * args.prompts + i] for i in range(args.prompts)]
            prompt, prompt_valid = left_pad([tokenizer.prompt(e["question"]) for e in entries for _ in range(args.group)],
                                            tokenizer.bos, device)
            rollouts = {}
            for name, precision in (("fp32", nullcontext()), ("bf16", torch.autocast("cuda", torch.bfloat16))):
                generator = torch.Generator(device=device).manual_seed(1000 * terms + b)
                model.eval()
                with precision:
                    out = sample(model, prompt, prompt_valid, 256, tokenizer.assistant_end, generator, topk=64, gumbel=True)
                out = {k: v.float() if v.is_floating_point() else v for k, v in out.items()}
                out |= {"prompt": prompt, "prompt_valid": prompt_valid}
                reward = torch.tensor([rg_data.reward(tokenizer.decode(r[m]), entries[i // args.group], data)
                                       for i, (r, m) in enumerate(zip(out["response"], out["mask"]))], device=device)
                rewards[name].append(reward.mean().item())
                out["advantages"] = reward - args.baseline
                rollouts[name] = out
            a, c = rollouts["fp32"], rollouts["bf16"]
            width = min(a["response"].shape[1], c["response"].shape[1])
            both = a["mask"][:, :width] & c["mask"][:, :width]
            same_tokens += ((a["response"][:, :width] == c["response"][:, :width]) & both).sum().item()
            total_tokens += a["mask"].sum().item()
            model.train()
            model.zero_grad(set_to_none=True)
            accumulate(model, a, a["advantages"], "replay", 1, Correction(), 16, nullcontext)
            reference = flat_grad(model)
            reference_sum = reference_sum + reference
            for name, correction in METHODS.items():
                model.zero_grad(set_to_none=True)
                accumulate(model, c, c["advantages"], "replay", 1, correction, 16, nullcontext)
                d = flat_grad(model) - reference
                diff_sum[name] = diff_sum[name] + d
                diff_sq[name] += d.square().sum().item()
                del d
            del reference
            model.zero_grad(set_to_none=True)
        m = args.batches
        reference_norm = (reference_sum / m).norm().item()
        row = {"terms": terms, "reward_fp32": sum(rewards["fp32"]) / m, "reward_bf16": sum(rewards["bf16"]) / m,
               "token_agreement": same_tokens / total_tokens, "methods": {}}
        for name in METHODS:
            mean = diff_sum[name] / m
            # Standard error of the mean difference's norm, from the per-batch spread.
            variance = max(diff_sq[name] / m - mean.square().sum().item(), 0.0) / (m - 1)
            row["methods"][name] = {"relative_bias": mean.norm().item() / reference_norm,
                                    "standard_error": variance ** 0.5 / reference_norm}
        results.append(row)
        print(json.dumps(row), flush=True)
        Path(args.out).write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
