"""Gradient probes of training-inference mismatch for the nanochat FBT (report, Appendix "Sampler-side mismatch details").

Each cell is one setting at one difficulty. Per batch, the rollouts of the mismatched sampler and
of an on-policy sampler share their Gumbel noise. Every method's gradient is stored as a count
sketch per batch, so bias, drift, variance and their standard errors are computed afterwards
without keeping 0.5B-dimensional vectors (summarize_probes.py). A finished cell is skipped on rerun.

    python -m ft.mismatch_probe --config ft/configs/probes.yaml --stage natural
"""

import argparse
import copy
import json
from pathlib import Path
import time

import torch

from . import rg_data
from .common import atomic_save, load_config, setup_device
from .losses import Correction, group_advantages, topk_policy_loss
from .nanochat_fbt import left_pad, load
from .rl_nanochat import accumulate, trainer_logp
from .sampler import Perturbation, SamplerSpec, sample_with
from .sft_nanochat import sequence_layout

CORRECTIONS = {"none": Correction(), "tis": Correction(tis=2.0), "sc": Correction(center=True),
               "sc+tis": Correction(tis=2.0, center=True)}


class CountSketch:
    """A fixed linear map to `dim` dimensions that preserves inner products in expectation."""

    def __init__(self, params, dim: int, seed: int, device) -> None:
        self.dim, self.buckets, self.signs = dim, [], []
        generator = torch.Generator(device=device).manual_seed(seed)
        for p in params:
            self.buckets.append(torch.randint(0, dim, (p.numel(),), generator=generator, device=device, dtype=torch.int32))
            self.signs.append(torch.randint(0, 2, (p.numel(),), generator=generator, device=device, dtype=torch.int8) * 2 - 1)

    def add(self, target, grads) -> None:
        for g, bucket, sign in zip(grads, self.buckets, self.signs):
            if g is not None:
                target.index_add_(0, bucket, g.reshape(-1).float() * sign)


def advantages_of(kind: str, rewards, group: int):
    if kind == "constant":
        return torch.ones_like(rewards)
    if kind == "group":
        return group_advantages(rewards, group, "group")
    if kind == "batch":
        return group_advantages(rewards, group, "batch")
    if kind == "raw":
        return rewards
    if kind == "paper":  # +1/-1 rewards, group-centered, not rescaled (Marek et al., Eq. 13)
        signed = (2 * rewards - 1).view(-1, group)
        return (signed - signed.mean(1, keepdim=True)).view(-1)
    raise ValueError(kind)


def trainer_sketches(model, rollout, likelihood, passes, specs, micro, sketch, device) -> dict:
    """specs: [(key, advantages, correction)]. Shares one forward pass per microbatch. Halves the
    microbatch and restarts on running out of memory."""
    params = list(model.parameters())
    total = rollout["mask"].sum().clamp_min(1).item()
    while True:
        out = {key: torch.zeros(sketch.dim, device=device) for key, *_ in specs}
        kl, tokens = 0.0, 0
        try:
            for start in range(0, rollout["response"].shape[0], micro):
                part = slice(start, start + micro)
                b = sequence_layout(rollout["prompt"][part], rollout["prompt_valid"][part], rollout["response"][part],
                                    rollout["mask"][part])
                logp = trainer_logp(model, b, rollout["states"][part], likelihood, passes)
                with torch.no_grad():
                    head = logp.gather(-1, rollout["topk_ids"][part])
                    q = rollout["topk_logprobs"][part]
                    finite = q.exp() * (q - head).nan_to_num(0.0, 0.0, 0.0)
                    kl += (finite.sum(-1) * b["mask"]).sum().item()
                    tokens += b["mask"].sum().item()
                for index, (key, advantages, correction) in enumerate(specs):
                    loss, _ = topk_policy_loss(logp, rollout["topk_ids"][part], rollout["topk_logprobs"][part],
                                               rollout["logprobs"][part], b["response"], advantages[part], b["mask"],
                                               correction)
                    grads = torch.autograd.grad(loss / total, params, retain_graph=index + 1 < len(specs), allow_unused=True)
                    sketch.add(out[key], grads)
                    del grads, loss
                del logp
            return {"sketches": out, "kl": kl / max(tokens, 1)}
        except torch.OutOfMemoryError:
            del out
            torch.cuda.empty_cache()
            if micro == 1:
                raise
            micro //= 2
            print(f"out of memory: {likelihood}{passes} microbatch -> {micro}", flush=True)


def stale_trajectory(model, tokenizer, config, lr, device) -> Path:
    """Real GRPO updates (K = 2, no correction) whose snapshots give a stale sampler and its trainer."""
    settings = config["stale"]
    directory = Path(config["output_dir"]) / f"trajectory-lr{lr:g}"
    directory.mkdir(parents=True, exist_ok=True)
    steps = settings["steps"]
    if (directory / f"step-{steps}.pt").exists():
        return directory
    start_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    keep = {steps - s for s in settings["lags"]} | {steps}
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=0.0)
    terms, digits = rg_data.parse_difficulty(settings["difficulty"])
    data = rg_data.dataset(60_000, steps * config["prompts"], terms, digits)
    generator = torch.Generator(device=device).manual_seed(61_000)
    for step in range(steps + 1):
        if step in keep:
            atomic_save({k: v.cpu() for k, v in model.state_dict().items()}, directory / f"step-{step}.pt")
        if step == steps:
            break
        entries = [data[step * config["prompts"] + i] for i in range(config["prompts"])]
        prompt, valid = left_pad([tokenizer.prompt(e["question"]) for e in entries for _ in range(config["group"])],
                                 tokenizer.bos, device)
        rollout = sample_with(SamplerSpec(), model, prompt, valid, config["max_new_tokens"], tokenizer.assistant_end,
                              generator, config["topk"])
        rewards = reward_tensor(rollout, entries, data, tokenizer, config["group"], device)
        optimizer.zero_grad(set_to_none=True)
        accumulate(model, rollout, group_advantages(rewards, config["group"]), "kpass", 2, Correction(), config["micro"],
                   torch.autograd.grad_mode.enable_grad)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
    model.load_state_dict(start_state)
    return directory


def reward_tensor(rollout, entries, data, tokenizer, group, device):
    return torch.tensor([rg_data.reward(tokenizer.decode(r[m]), entries[i // group], data)
                         for i, (r, m) in enumerate(zip(rollout["response"], rollout["mask"]))], device=device)


def run_cell(name, setting, difficulty, stage, config, model, sampler_model, tokenizer, sketch, base_state, device) -> dict:
    prompts, group = config["prompts"], config["group"]
    batches = stage["batches"]
    spec = SamplerSpec(**setting.get("sampler", {}))
    perturb = Perturbation(spec)
    model.load_state_dict(base_state)
    separate = spec.perturbs_weights or "stale" in setting
    if "stale" in setting:
        lag, lr = setting["stale"]["lag"], float(setting["stale"]["lr"])
        directory = stale_trajectory(model, tokenizer, config, lr, device)
        steps = config["stale"]["steps"]
        sampler_model.load_state_dict(perturb(torch.load(directory / f"step-{steps - lag}.pt", map_location=device)))
        model.load_state_dict(torch.load(directory / f"step-{steps}.pt", map_location=device))
    elif separate:
        sampler_model.load_state_dict(perturb(model.state_dict()))
    trainer_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    inner = setting.get("inner_updates", 0)
    on_policy_sampler = spec.is_on_policy and "stale" not in setting and not inner
    terms, digits = rg_data.parse_difficulty(difficulty)
    data = rg_data.dataset(70_000, prompts * batches, terms, digits)
    reference_likelihood, reference_passes = setting["reference"]
    names, stacks, rewards_on, rewards_off, agreement, lengths, kls, seconds = None, [], [], [], [], [], {}, []
    for b in range(batches):
        started = time.time()
        entries = [data[b * prompts + i] for i in range(prompts)]
        prompt, valid = left_pad([tokenizer.prompt(e["question"]) for e in entries for _ in range(group)],
                                 tokenizer.bos, device)
        seed = 80_000 + b

        def rollout_from(source, sampler_spec):
            generator = torch.Generator(device=device).manual_seed(seed)
            return sample_with(sampler_spec, source, prompt, valid, config["max_new_tokens"], tokenizer.assistant_end,
                               generator, config["topk"], gumbel=True)

        off = rollout_from(sampler_model if separate else model, spec)
        reward_off = reward_tensor(off, entries, data, tokenizer, group, device)
        if inner:
            optimizer = torch.optim.AdamW(model.parameters(), lr=float(setting["inner_lr"]), betas=(0.9, 0.95), weight_decay=0.0)
            for _ in range(inner):
                optimizer.zero_grad(set_to_none=True)
                accumulate(model, off, group_advantages(reward_off, group), "kpass", 2, Correction(), config["micro"],
                           torch.autograd.grad_mode.enable_grad)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
            model.zero_grad(set_to_none=True)
            del optimizer
        on = off if on_policy_sampler else rollout_from(model, SamplerSpec())
        reward_on = reward_off if on_policy_sampler else reward_tensor(on, entries, data, tokenizer, group, device)
        width = min(on["response"].shape[1], off["response"].shape[1])
        both = on["mask"][:, :width] & off["mask"][:, :width]
        agreement.append(((on["response"][:, :width] == off["response"][:, :width]) & both).sum().item()
                         / max(on["mask"].sum().item(), 1))
        rewards_on.append(reward_on.mean().item())
        rewards_off.append(reward_off.mean().item())
        lengths.append(off["mask"].sum(1).float().mean().item())

        batch_sketches = {}
        reference_key = f"reference/{reference_likelihood}{reference_passes}/group/none"
        reference_micro = config["exact_micro"] if reference_likelihood == "exact" else config["micro"]
        batch_sketches |= trainer_sketches(model, on, reference_likelihood, reference_passes,
                                           [(reference_key, advantages_of("group", reward_on, group), Correction())],
                                           reference_micro, sketch, device)["sketches"]
        for likelihood, passes in setting["trainers"]:
            specs = []
            no_value_mismatch = likelihood == "replay" and on_policy_sampler
            for kind, corrections in stage["advantages"].items():
                advantages = advantages_of(kind, reward_off, group)
                for correction in (["none"] if no_value_mismatch else corrections):
                    specs.append((f"{likelihood}{passes}/{kind}/{correction}", advantages, CORRECTIONS[correction]))
            result = trainer_sketches(model, off, likelihood, passes, specs, config["micro"], sketch, device)
            batch_sketches |= result["sketches"]
            kls.setdefault(f"{likelihood}{passes}", []).append(result["kl"])
        if inner:
            model.load_state_dict(trainer_state)
        names = names or sorted(batch_sketches)
        stacks.append(torch.stack([batch_sketches[n].cpu() for n in names]))
        seconds.append(time.time() - started)
        print(f"{name} {difficulty} batch {b + 1}/{batches}: {seconds[-1]:.1f}s reward on {rewards_on[-1]:.3f} "
              f"off {rewards_off[-1]:.3f} tokens {lengths[-1]:.1f}", flush=True)
    return {"setting": name, "difficulty": difficulty, "names": names, "sketches": torch.stack(stacks),
            "reference": reference_key, "reward_on": rewards_on, "reward_off": rewards_off, "agreement": agreement,
            "tokens": lengths, "kl": kls, "seconds": seconds}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--stage", required=True)
    parser.add_argument("overrides", nargs="*")
    args = parser.parse_args()
    config = load_config(args.config, args.overrides)
    device = setup_device(config["seed"])
    stage = config["stages"][args.stage]
    out = Path(config["output_dir"]) / args.stage
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(config, indent=1))
    model, tokenizer = load(config["checkpoint"], device)
    model.eval()
    sampler_model = copy.deepcopy(model).eval()
    for p in sampler_model.parameters():
        p.requires_grad_(False)
    base_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    sketch = CountSketch(list(model.parameters()), config["sketch_dim"], config["seed"], device)
    for name in stage["settings"]:
        setting = config["settings"][name]
        for difficulty in stage.get("difficulties_by_setting", {}).get(name, stage["difficulties"]):
            path = out / f"{name}--{difficulty}.pt"
            if path.exists():
                continue
            result = run_cell(name, setting, difficulty, stage, config, model, sampler_model, tokenizer, sketch,
                              base_state, device)
            atomic_save(result, path)
            print(f"done {path.name}: {sum(result['seconds']):.0f}s", flush=True)


if __name__ == "__main__":
    main()
