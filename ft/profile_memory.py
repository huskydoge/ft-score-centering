"""Peak GPU memory and time per trainer likelihood, with the E1 K-sweep run settings.

Mirrors one step of rl_nanochat.main (GRPO, group baseline, no bias probe) and reports, per mode,
the sampling peak, the trainer peak (accumulate + clip + AdamW step), the stored states' size and
timings. Run from a mbz/final checkout root: python profile_memory.py
"""

from contextlib import nullcontext
import json
import statistics
import sys
import time

import torch

from ft import rg_data
from ft.common import setup_device
from ft.losses import Correction, group_advantages
from ft.nanochat_fbt import left_pad, load, sample
from ft.rl_nanochat import accumulate

CKPT = "outputs/fbt_rl/nanochat/sft-k3-cont"
PROMPTS, GROUP, MAX_NEW, TOPK, MICRO, LR, STEPS = 32, 8, 128, 64, 16, 2e-6, int(sys.argv[1]) if len(sys.argv) > 1 else 3
MODES = [("kpass", 1), ("kpass", 2), ("kpass", 3), ("replay", 1), ("exact", 1)]
GB = 1024 ** 3


def main():
    device = setup_device(0)
    base, tokenizer = load(CKPT, "cpu")
    initial = {k: v.clone() for k, v in base.state_dict().items()}
    data = rg_data.dataset(0, STEPS * PROMPTS, (3, 4), (2, 2))
    results = []
    for likelihood, passes in MODES:
        torch.cuda.empty_cache()
        base.load_state_dict(initial)
        model = base.to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=LR, betas=(0.9, 0.95), weight_decay=0.0)
        generator = torch.Generator(device=device).manual_seed(1)
        steps = []
        for step in range(STEPS):
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            started = time.time()
            entries = [data[step * PROMPTS + i] for i in range(PROMPTS)]
            rows = [tokenizer.prompt(e["question"]) for e in entries for _ in range(GROUP)]
            prompt, prompt_valid = left_pad(rows, tokenizer.bos, device)
            model.eval()
            rollout = sample(model, prompt, prompt_valid, MAX_NEW, tokenizer.assistant_end, generator, topk=TOPK)
            rollout |= {"prompt": prompt, "prompt_valid": prompt_valid}
            rewards = torch.tensor([rg_data.reward(tokenizer.decode(r[m]), entries[i // GROUP], data)
                                    for i, (r, m) in enumerate(zip(rollout["response"], rollout["mask"]))], device=device)
            advantages = group_advantages(rewards, GROUP, "group")
            torch.cuda.synchronize()
            sampled = time.time()
            sample_alloc, sample_reserved = torch.cuda.max_memory_allocated(), torch.cuda.max_memory_reserved()
            resident = torch.cuda.memory_allocated()
            torch.cuda.reset_peak_memory_stats()
            model.train()
            optimizer.zero_grad(set_to_none=True)
            accumulate(model, rollout, advantages, likelihood, passes, Correction(), MICRO, nullcontext)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            torch.cuda.synchronize()
            done = time.time()
            row = {"step": step, "sample_s": sampled - started, "trainer_s": done - sampled, "step_s": done - started,
                   "sample_peak_alloc": sample_alloc / GB, "sample_peak_reserved": sample_reserved / GB,
                   "resident_before_trainer": resident / GB,
                   "trainer_peak_alloc": torch.cuda.max_memory_allocated() / GB,
                   "trainer_peak_reserved": torch.cuda.max_memory_reserved() / GB,
                   "states_gb": rollout["states"].numel() * rollout["states"].element_size() / GB,
                   "states_shape": list(rollout["states"].shape), "states_dtype": str(rollout["states"].dtype),
                   "prompt_mean": prompt_valid.sum(1).float().mean().item(),
                   "prompt_max": prompt_valid.sum(1).max().item(), "prompt_width": prompt.shape[1],
                   "response_mean": rollout["mask"].sum(1).float().mean().item(),
                   "response_width": rollout["response"].shape[1], "reward": rewards.mean().item()}
            if likelihood != "replay" and step == STEPS - 1:
                # The runs keep the sampler's states for every mode; only replay needs them.
                del rollout["states"]
                optimizer.zero_grad(set_to_none=True)
                torch.cuda.synchronize()
                torch.cuda.empty_cache()
                row["resident_no_states"] = torch.cuda.memory_allocated() / GB
                torch.cuda.reset_peak_memory_stats()
                accumulate(model, rollout | {"states": [None] * PROMPTS * GROUP}, advantages, likelihood, passes,
                           Correction(), MICRO, nullcontext)
                torch.cuda.synchronize()
                row["trainer_peak_alloc_no_states"] = torch.cuda.max_memory_allocated() / GB
                optimizer.zero_grad(set_to_none=True)
            del rollout
            print(json.dumps({"mode": f"{likelihood}{passes}", **row}), flush=True)
            steps.append(row)
        results.append({"mode": f"{likelihood}{passes}", "steps": steps})
        model.to("cpu")
        del optimizer
    params = sum(p.numel() for p in base.parameters())
    print(json.dumps({"params": params, "results": results}), flush=True)


if __name__ == "__main__":
    main()
