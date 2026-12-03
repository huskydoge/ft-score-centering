"""How a lower-precision sampler's mismatch with the fp32 trainer grows along the response.

The sampler is a copy of the model with fake-quantized Linear weights (`quantize`), so on an FBT
its own hidden states, which are fed back and which replay stores, carry the quantization error.
Per sampler precision and prompt set, over sampled responses: accuracy, per-token |log p - log q|
binned by response position and the sequence-level log-ratio, for the fp32 exact likelihood and
for replay K=1 on the sampler's states. On one batch it also splits the GRPO gradient's error
into drift, reweighting and score error against the exact gradient with full importance weights.

    python -m ft.sampler_probe --checkpoint DIR --out FILE.jsonl
"""

import argparse
from contextlib import nullcontext
import copy
import json

import torch
from torch import nn

from . import rg_data
from .common import setup_device
from .losses import Correction, group_advantages
from .nanochat_fbt import left_pad, load, sample
from .rl_nanochat import accumulate, decompose, flat_grad, trainer_logp
from .sft_nanochat import sequence_layout

PRECISIONS = ["fp32", "bf16", "bf16-compute", "fp8", "int8", "int4"]


def quantize(model: nn.Module, precision: str) -> nn.Module:
    """A copy whose Linear weights are rounded to `precision` and kept in fp32: bf16 by casting, fp8
    e4m3 and int8/int4 with symmetric per-output-channel scales. bf16-compute keeps fp32 weights
    and is sampled under bf16 autocast instead."""
    sampler = copy.deepcopy(model).eval()
    for module in sampler.modules():
        if not isinstance(module, nn.Linear) or precision in ("fp32", "bf16-compute"):
            continue
        w = module.weight.data
        amax = w.abs().amax(1, keepdim=True).clamp_min(1e-12)
        if precision == "bf16":
            w.copy_(w.to(torch.bfloat16).float())
        elif precision == "fp8":
            scale = amax / torch.finfo(torch.float8_e4m3fn).max
            w.copy_((w / scale).to(torch.float8_e4m3fn).float() * scale)
        else:
            levels = 2 ** ({"int8": 8, "int4": 4}[precision] - 1) - 1
            scale = amax / levels
            w.copy_((w / scale).round().clamp(-levels, levels) * scale)
    return sampler


@torch.no_grad()
def rollouts(sampler, tokenizer, entries, group, precision, generator, max_new_tokens=256):
    rows = [tokenizer.prompt(e["question"]) for e in entries for _ in range(group)]
    prompt, valid = left_pad(rows, tokenizer.bos, generator.device)
    autocast = torch.autocast("cuda", torch.bfloat16, enabled=precision == "bf16-compute")
    with autocast:
        out = sample(sampler, prompt, valid, max_new_tokens, tokenizer.assistant_end, generator, topk=64)
    return out | {"prompt": prompt, "prompt_valid": valid}


@torch.no_grad()
def log_ratios(model, rollout, likelihood, micro=16):
    """Trainer minus sampler log-probability of each sampled token, (batch, response)."""
    parts = []
    for start in range(0, rollout["response"].shape[0], micro):
        part = slice(start, start + micro)
        b = sequence_layout(rollout["prompt"][part], rollout["prompt_valid"][part], rollout["response"][part],
                            rollout["mask"][part])
        logp = trainer_logp(model, b, rollout["states"][part], likelihood, 1)
        parts.append(logp.gather(-1, b["response"][..., None])[..., 0] - rollout["logprobs"][part])
    return torch.cat(parts)


def by_position(gap, mask, bins):
    out = {}
    for low, high in zip(bins, bins[1:]):
        m = mask[:, low:high]
        if m.any():
            out[f"{low}-{high - 1}"] = (gap[:, low:high].abs() * m).sum().item() / m.sum().item()
    return out


def gradient_split(model, rollout, rewards, group, baseline, likelihood):
    advantages = group_advantages(rewards, group, baseline)
    grads = {}
    for name, correction, trainer in [("plain", Correction(), likelihood), ("centered", Correction(center=True), likelihood),
                                      ("reweighted", Correction(tis=float("inf"), center=True), likelihood),
                                      ("exact", Correction(tis=float("inf")), "exact")]:
        model.zero_grad(set_to_none=True)
        accumulate(model, rollout, advantages, trainer, 1, correction, 8, nullcontext)
        grads[name] = flat_grad(model)
    model.zero_grad(set_to_none=True)
    return decompose(grads, ("drift", "reweight", "score"))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--precisions", nargs="+", default=PRECISIONS)
    parser.add_argument("--count", type=int, default=512)
    args = parser.parse_args()
    device = setup_device(0)
    model, tokenizer = load(args.checkpoint, device)
    model.eval()
    sets = {"t3-4d2": ((3, 4), (2, 2)), "t6-8d2": ((6, 8), (2, 2))}
    bins = [0, 10, 20, 30, 45, 60, 90, 130, 257]
    with open(args.out, "a") as f:
        for precision in args.precisions:
            sampler = quantize(model, precision)
            for name, (terms, digits) in sets.items():
                data = rg_data.dataset(4242, args.count // 8, terms, digits)
                generator = torch.Generator(device=device).manual_seed(0)
                row = {"checkpoint": args.checkpoint, "precision": precision, "set": name}
                gaps, rewards = {k: [] for k in ("exact", "replay")}, []
                masks = []
                for start in range(0, len(data), 16):  # 16 prompts x 8 samples per batch
                    entries = [data[i] for i in range(start, min(start + 16, len(data)))]
                    rollout = rollouts(sampler, tokenizer, entries, 8, precision, generator)
                    r = torch.tensor([rg_data.reward(tokenizer.decode(t[m]), entries[i // 8], data)
                                      for i, (t, m) in enumerate(zip(rollout["response"], rollout["mask"]))],
                                     device=device)
                    rewards.append(r)
                    masks.append(rollout["mask"])
                    for k in gaps:
                        gaps[k].append(log_ratios(model, rollout, k))
                    if start == 0 and name == "t3-4d2":
                        for baseline in ("group", "batch"):
                            for k in gaps:
                                split = gradient_split(model, rollout, r, 8, baseline, k)
                                row |= {f"split/{k}/{baseline}/{s}": v for s, v in split.items()}
                width = max(m.shape[1] for m in masks)
                pad = lambda x: torch.nn.functional.pad(x, (0, width - x.shape[1]))
                mask = torch.cat([pad(m) for m in masks])
                row |= {"accuracy": torch.cat(rewards).mean().item(), "tokens": mask.sum(1).float().mean().item()}
                for k, parts in gaps.items():
                    gap = torch.cat([pad(g) for g in parts])
                    row[f"{k}/abs_log_ratio"] = (gap.abs() * mask).sum().item() / mask.sum().item()
                    row[f"{k}/sequence_abs_log_ratio"] = (gap * mask).sum(1).abs().mean().item()
                    row[f"{k}/by_position"] = by_position(gap, mask, bins)
                f.write(json.dumps(row) + "\n")
                f.flush()
                print(json.dumps({k: v for k, v in row.items() if "/" not in k or k.endswith("abs_log_ratio")}),
                      flush=True)


if __name__ == "__main__":
    main()
