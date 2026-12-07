"""GRPO for the nanochat d20 FBT on Reasoning Gym chain_sum, with the exact decoder as sampler.

The trainer likelihood and corrections are those of rl.py: `exact`, `kpass` or `replay` with
`passes`, truncated IS (`tis`) and score centering (`center`, here with the sampler's top-k
head). One optimizer step per rollout batch; every `bias.every` steps the run also measures its
gradient against the exact one on the same rollouts (excluded from step timings).
`bias.decompose` also splits the uncorrected gradient's error (`decompose`). On policy the sampler is
the exact policy, so the parts are the drift (plain - centered) and the centered score's error
(centered - exact). Against a stale or noisy sampler, full importance weights are a correction too:
drift, reweighting (centered - centered with full weights) and the score error that remains.

`rl.logit_noise` sigma > 0 adds sigma * N(0, 1) noise, independent per position and vocabulary
entry, to the sampler's logits: a controlled sampler/trainer mismatch that leaves the decoder's
states, and so replay, untouched.

`rl.weight_noise` eps > 0 samples from the trainer's current weights plus a fixed Gaussian offset,
drawn once per run with std eps times each parameter tensor's RMS: a persistent sampler/trainer
mismatch, as from a quantized or differently built inference engine, whose error the sampler's own
states (and so replay) carry.

`log_rollouts: {every, count}` appends the first `count` responses of every `every`-th step to
rollouts.jsonl: text, token ids, length, reward and whether the response ended with the stop token.

`rl.staleness` s > 0 makes training asynchronous: rollouts at step t come from the parameters of
step t - s (a sampler copy loaded from kept snapshots), so replayed states are stale and the
sampler's distribution lags the trainer's. The bias reference is then the exact likelihood with
full per-token importance weights, which is unbiased for the current parameters.

`rl.sync_every` N instead refreshes the sampler only every N steps, as an inference engine updated
periodically. `sampler` (sampler.SamplerSpec) perturbs what the rollouts come from: precision,
quantized weights, KV cache or fed-back state, temperature, truncation or weight noise. The bias
reference is then the same importance-weighted exact likelihood.

`rl.advantage: critic` replaces GRPO's group baseline with PPO's: a learned value head
(critic.py) gives GAE token advantages, and `rl.epochs` > 1 reuses each rollout batch for
further clipped (`rl.clip`) updates. The bias measurement uses the first epoch, where PPO's
ratio is 1, so its gradient is comparable with GRPO's, and again the second epoch (`bias_epoch1`,
`decompose_epoch1`), where the clip and the trainer's move off the sampler leave a drift.

With a finite `method.tis`, `bias.decompose` also splits the run's own truncated correction
(`decompose_tis`): drift (TIS - centered TIS), clip (centered TIS - centered full weights), score.

`bias.accumulate` n > 0 (with `bias.decompose`) sums the run's gradient, the exact one and the drift
(the run's own TIS minus centered TIS, else plain minus centered) over probes (`accumulate`): a drift
along a fixed direction grows linearly in the sum while noise grows as its square root, so a small
per-probe cosine loss can still move the run far. Sums restart on resume.

    python -m ft.rl_nanochat --config ft/configs/rl-nanochat.yaml method.likelihood=kpass ...
"""

import argparse
import json
from collections import deque
from contextlib import nullcontext
import copy
from pathlib import Path
import time

import torch

from . import rg_data
from .common import Metrics, Stop, atomic_save, load_config, setup_device
from .critic import ValueHead, gae, response_states, whiten
from .losses import Correction, group_advantages, topk_policy_loss
from .nanochat_fbt import exact_logits, left_pad, load
from .sampler import Perturbation, SamplerSpec, sample_with
from .sft_nanochat import evaluate, sequence_layout


# `method.state_quant` fake-quantizes the sampler's states as a narrow replay channel would carry them, after
# sampling (the sampler itself ran in full precision): bf16 casts; fp8 (e4m3) and int8/int4 scale each token's
# state by its absmax (one fp32 scale per token).
STATE_BYTES = {"bf16": 2, "fp8": 1, "int8": 1, "int4": 0.5}


def quantize_states(x, mode):
    if mode == "bf16":
        return x.to(torch.bfloat16).to(x.dtype)
    scale = x.abs().amax(-1, keepdim=True).clamp_min(1e-12)
    if mode == "fp8":
        top = torch.finfo(torch.float8_e4m3fn).max
        return (x / scale * top).to(torch.float8_e4m3fn).to(x.dtype) * scale / top
    levels = {"int8": 127, "int4": 7}[mode]
    return torch.round(x / scale * levels).clamp(-levels, levels) * scale / levels


def trainer_logp(model, b, states, likelihood, passes):
    if likelihood == "exact":
        logits = exact_logits(model, b["prompt"], b["prompt_valid"], b["response"])[0]
    else:
        logits = model.parallel_logits(b["ids"], b["valid"], b["region"], passes,
                                       states if likelihood == "replay" else None, start=b["width"] - 1)[:, :-1]
    return logits.float().log_softmax(-1)


def accumulate(model, rollout, advantages, likelihood, passes, correction, micro, autocast, old=None, clip=0.2):
    """Backpropagates the batch's token-mean loss in microbatches; returns mean diagnostics.

    With `old` (old_logprobs), the trainer's log-probabilities before this batch's first update,
    the loss is PPO's clipped surrogate."""
    total = rollout["mask"].sum().clamp_min(1).item()
    sums = {}
    for start in range(0, rollout["response"].shape[0], micro):
        part = slice(start, start + micro)
        b = sequence_layout(rollout["prompt"][part], rollout["prompt_valid"][part], rollout["response"][part],
                            rollout["mask"][part])
        with autocast():
            logp = trainer_logp(model, b, rollout["states"][part], likelihood, passes)
            loss, diagnostics = topk_policy_loss(logp, rollout["topk_ids"][part], rollout["topk_logprobs"][part],
                                                 rollout["logprobs"][part], b["response"], advantages[part], b["mask"],
                                                 correction, None if old is None else tuple(o[part] for o in old), clip)
        (loss / total).backward()
        for key, value in diagnostics.items():
            sums[key] = sums.get(key, 0.0) + value.item()
    return {key: value / total for key, value in sums.items()}


@torch.no_grad()
def old_logprobs(model, rollout, likelihood, passes, micro, autocast):
    """The trainer's log-probabilities of each sampled response token, of the sampler's top-k head
    and of the remaining tail mass: (batch, response), (batch, response, k), (batch, response)."""
    parts = []
    for start in range(0, rollout["response"].shape[0], micro):
        part = slice(start, start + micro)
        b = sequence_layout(rollout["prompt"][part], rollout["prompt_valid"][part], rollout["response"][part],
                            rollout["mask"][part])
        with autocast():
            logp = trainer_logp(model, b, rollout["states"][part], likelihood, passes)
        head = logp.gather(-1, rollout["topk_ids"][part])
        parts.append((logp.gather(-1, b["response"][..., None])[..., 0], head,
                      (1 - head.exp().sum(-1)).clamp_min(1e-6).log()))
    return tuple(torch.cat(p) for p in zip(*parts))


def decompose(gradients: dict[str, torch.Tensor], parts: tuple[str, ...]) -> dict:
    """Splits the uncorrected gradient's error along a chain of gradients from `plain` to `exact`:
    part i is gradient i minus gradient i + 1, named by `parts`. Shares are of the summed squared
    norms, since the parts need not be orthogonal; norms are relative to the exact gradient. Also
    the cosine between every pair of raw gradients."""
    names = list(gradients)
    squares = {part: (gradients[a] - gradients[b]).square().sum() for part, a, b in zip(parts, names, names[1:])}
    total = sum(squares.values()).clamp_min(1e-30)
    reference = gradients[names[-1]].norm()
    out = {f"{k}_share": (sq / total).item() for k, sq in squares.items()}
    out |= {f"{k}_norm": (sq.sqrt() / reference).item() for k, sq in squares.items()}
    cos = torch.nn.functional.cosine_similarity
    return out | {f"cosine_{a}_{b}": cos(gradients[a], gradients[b], 0).item()
                  for i, a in enumerate(names) for b in names[i + 1:]}


def weight_offset(model, scale: float, seed: int) -> dict[str, torch.Tensor]:
    generator = torch.Generator().manual_seed(seed)
    return {n: (scale * p.detach().float().square().mean().sqrt().item()
                * torch.randn(p.shape, generator=generator)).to(p)
            for n, p in model.named_parameters()}


@torch.no_grad()
def shift_weights(sampler, source, offset: dict[str, torch.Tensor]) -> None:
    """Sets the sampler's parameters to the source's plus the offset; the source may be the sampler."""
    for (name, p), q in zip(sampler.named_parameters(), source.parameters()):
        p.copy_(q + offset[name])


class Accumulator:
    """Sums of the run's, the exact and the drift gradients over probes, from the start and over
    consecutive windows of `window` probes. Norms are relative to the matching exact sum."""

    def __init__(self, window: int):
        self.window, self.count, self.drift_norms = window, 0, 0.0
        self.total: dict[str, torch.Tensor] = {}
        self.part: dict[str, torch.Tensor] = {}

    def add(self, run: torch.Tensor, exact: torch.Tensor, drift: torch.Tensor) -> dict:
        for sums in (self.total, self.part):
            for k, v in (("run", run), ("exact", exact), ("drift", drift)):
                sums[k] = sums[k].add_(v) if k in sums else v.clone()
        self.count += 1
        self.drift_norms += drift.norm().item()
        cos = torch.nn.functional.cosine_similarity
        t = self.total
        out = {"cosine_total": cos(t["run"], t["exact"], 0).item(),
               "drift_norm": (drift.norm() / exact.norm()).item(),
               "drift_total_norm": (t["drift"].norm() / t["exact"].norm()).item(),
               "drift_total_cosine_exact": cos(t["drift"], t["exact"], 0).item(),
               # 1 when every probe's drift points the same way, about 1/sqrt(probes) for random directions.
               "drift_coherence": t["drift"].norm().item() / max(self.drift_norms, 1e-30)}
        if self.count % self.window == 0:
            p = self.part
            out |= {"cosine_window": cos(p["run"], p["exact"], 0).item(),
                    "drift_window_norm": (p["drift"].norm() / p["exact"].norm()).item()}
            self.part = {}
        return out


def flat_grad(model) -> torch.Tensor:
    return torch.cat([(p.grad if p.grad is not None else torch.zeros_like(p)).reshape(-1) for p in model.parameters()])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("overrides", nargs="*")
    args = parser.parse_args()
    config = load_config(args.config, args.overrides)
    device = setup_device(config["seed"])
    torch.backends.cuda.matmul.allow_tf32 = config.get("tf32", True)
    out = Path(config["output_dir"])
    out.mkdir(parents=True, exist_ok=True)
    model, tokenizer = load(config["checkpoint"], device, config.get("weights"))
    bf16 = config.get("precision", "bf16") == "bf16"
    autocast = (lambda: torch.autocast("cuda", torch.bfloat16)) if bf16 else nullcontext
    rl, method = config["rl"], config["method"]
    likelihood, passes = method["likelihood"], method.get("passes", 1)
    state_quant = method.get("state_quant")
    if state_quant:
        width = model.lm_head.in_features
        (out / "state_quant.json").write_text(json.dumps(
            {"state_quant": state_quant, "bytes_per_token": width * STATE_BYTES[state_quant] + (state_quant != "bf16") * 4}))
    correction = Correction(tis=method.get("tis"), center=method.get("center", False),
                            center_gate=method.get("center_gate", "entry"))
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(rl["lr"]), betas=(0.9, 0.95), weight_decay=0.0)
    use_critic = rl.get("advantage", "grpo") == "critic"
    ppo = rl.get("ppo", {})
    epochs = rl.get("epochs", 1)
    critic = ValueHead(model.lm_head.in_features).to(device)
    critic_optimizer = torch.optim.AdamW(critic.parameters(), lr=float(ppo.get("critic_lr", 0.001)), weight_decay=0.0)
    terms, digits = tuple(config["terms"]), tuple(config["digits"])
    data = rg_data.dataset(config["seed"], rl["steps"] * rl["prompts"], terms, digits)
    held_out = rg_data.dataset(10_000, config["eval"]["count"], terms, digits)
    sample_generator = torch.Generator(device=device).manual_seed(config["seed"] + 1)
    step, checkpoint = 0, out / "last.pt"
    if checkpoint.exists():
        state = torch.load(checkpoint, map_location=device, weights_only=False)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        if use_critic:
            critic.load_state_dict(state["critic"])
            critic_optimizer.load_state_dict(state["critic_optimizer"])
        sample_generator.set_state(state["sample_generator"].to("cpu"))
        step = state["step"]
    metrics = Metrics(out, config, config.get("name", out.name))
    stop = Stop()
    group = rl["group"]

    def sync():  # step timings need finished GPU work
        if device.type == "cuda":
            torch.cuda.synchronize()

    def run_eval():
        model.eval()
        with autocast():
            values = evaluate(model, tokenizer, held_out, config["eval"]["count"], device)
        metrics.log(step, {f"eval/{k}": v for k, v in values.items()})
        print(step, values, flush=True)

    staleness, sync_every = rl.get("staleness", 0), rl.get("sync_every", 0)
    assert not (staleness and sync_every), "rl.staleness and rl.sync_every are alternatives"
    spec = SamplerSpec(**config.get("sampler", {}))
    perturb = Perturbation(spec)
    weight_noise = float(rl.get("weight_noise", 0.0))
    assert not (weight_noise and (sync_every or spec.perturbs_weights)), \
        "rl.weight_noise re-offsets the sampler every step; use it with a synchronous or stale sampler only"
    sampler_model, snapshots = model, deque()
    if staleness or sync_every or spec.perturbs_weights or weight_noise:
        sampler_model = copy.deepcopy(model).eval()
        for p in sampler_model.parameters():
            p.requires_grad_(False)
    offset = weight_offset(model, weight_noise, config["seed"] + 2) if weight_noise else None
    logit_noise = float(rl.get("logit_noise", 0.0))
    mismatched = bool(staleness or sync_every or logit_noise or weight_noise or not spec.is_on_policy)
    # Full importance weights (no cap) against a stale, noisy or perturbed sampler; plain on-policy otherwise.
    reference = Correction(tis=float("inf")) if mismatched else Correction()

    window = config["bias"].get("accumulate", 0)
    accumulator = Accumulator(window) if window and config["bias"].get("decompose") else None

    if step == 0:
        run_eval()
    while step < rl["steps"] and not stop.requested:
        sync()
        started = time.time()
        entries = [data[step * rl["prompts"] + i] for i in range(rl["prompts"])]
        rows = [tokenizer.prompt(e["question"]) for e in entries for _ in range(group)]
        prompt, prompt_valid = left_pad(rows, tokenizer.bos, device)
        model.eval()
        if staleness:
            # Snapshots of the parameters before each of the last s updates; the oldest is step t - s.
            snapshots.append({k: v.detach().to("cpu", copy=True) for k, v in model.state_dict().items()})
            while len(snapshots) > staleness + 1:
                snapshots.popleft()
            sampler_model.load_state_dict(perturb(snapshots[0]))
        elif sync_every:
            if step % sync_every == 0:
                sampler_model.load_state_dict(perturb(model.state_dict()))
        elif spec.perturbs_weights:
            sampler_model.load_state_dict(perturb(model.state_dict()))
        if weight_noise:
            shift_weights(sampler_model, sampler_model if staleness else model, offset)
        with autocast():
            # `rl.ignore_stop` samples all max_new_tokens past the stop token (no masking, so the sampler's and
            # trainer's distributions still agree): sampling, scoring and transfer then scale with a fixed T.
            # `rl.sample_chunk` n samples n rows at a time (equal lengths, so with ignore_stop only) to bound the
            # KV cache at long T; the rollout is the same batch, concatenated.
            chunk = rl.get("sample_chunk") or prompt.shape[0]
            assert chunk == prompt.shape[0] or rl.get("ignore_stop"), "sample_chunk needs rl.ignore_stop"
            parts = [sample_with(spec, sampler_model, prompt[i:i + chunk], prompt_valid[i:i + chunk],
                                 rl["max_new_tokens"], -1 if rl.get("ignore_stop") else tokenizer.assistant_end,
                                 sample_generator, rl["topk"], logit_noise=logit_noise)
                     for i in range(0, prompt.shape[0], chunk)]
            rollout = parts[0] if len(parts) == 1 else {k: torch.cat([p[k] for p in parts]) for k in parts[0]}
        if state_quant:
            rollout["states"] = quantize_states(rollout["states"], state_quant)
        rewards = torch.tensor([rg_data.reward(tokenizer.decode(r[m]), entries[i // group], data)
                                for i, (r, m) in enumerate(zip(rollout["response"], rollout["mask"]))], device=device)
        logging = config.get("log_rollouts")
        if logging and step % logging["every"] == 0:
            with open(out / "rollouts.jsonl", "a") as f:
                for i in range(logging["count"]):
                    ids = rollout["response"][i][rollout["mask"][i]].tolist()
                    f.write(json.dumps({"step": step, "index": i, "reward": rewards[i].item(), "length": len(ids),
                                        "stopped": ids[-1] == tokenizer.assistant_end, "ids": ids,
                                        "text": tokenizer.decode(ids)}) + "\n")
        critic_values = {}
        if use_critic:
            features = response_states(rollout["states"], prompt.shape[1], rollout["response"].shape[1])
            with torch.no_grad():
                predicted = critic(features)
            token_advantages, returns = gae(predicted, rewards, rollout["mask"], ppo.get("gamma", 1.0),
                                            ppo.get("lam", 1.0))
            advantages = whiten(token_advantages, rollout["mask"])
            m = rollout["mask"]
            for _ in range(ppo.get("critic_steps", 1)):
                critic_optimizer.zero_grad(set_to_none=True)
                critic_loss = ((critic(features) - returns)[m] ** 2).mean()
                critic_loss.backward()
                critic_optimizer.step()
            residual = (returns - predicted)[m]
            critic_values = {"critic/loss": critic_loss.item(), "critic/value": predicted[m].mean().item(),
                             "critic/explained_variance": (1 - residual.var() / returns[m].var().clamp_min(1e-8)).item(),
                             "critic/start_value": predicted[:, 0].mean().item()}
        else:
            advantages = group_advantages(rewards, group, rl.get("baseline", "group"))
        sync()
        sampled = time.time()
        old = None
        if epochs > 1:
            model.eval()
            old = old_logprobs(model, rollout, likelihood, passes, rl["micro_batch"], autocast)
        clip = ppo.get("clip", 0.2)

        def gradient_of(c, old=None, exact=False):
            optimizer.zero_grad(set_to_none=True)
            accumulate(model, rollout, advantages, "exact" if exact else likelihood, 1 if exact else passes, c,
                       config["bias"]["micro_batch"] if exact else rl["micro_batch"], autocast, old, clip)
            return flat_grad(model)

        def restore(gradient):
            offset = 0
            for p in model.parameters():
                p.grad = gradient[offset:offset + p.numel()].view_as(p).clone()
                offset += p.numel()

        def compare(gradient, exact, prefix):
            return {f"{prefix}/cosine": torch.nn.functional.cosine_similarity(gradient, exact, 0).item(),
                    f"{prefix}/relative_error": ((gradient - exact).norm() / exact.norm()).item(),
                    f"{prefix}/norm_ratio": (gradient.norm() / exact.norm()).item()}

        model.train()
        optimizer.zero_grad(set_to_none=True)
        values = accumulate(model, rollout, advantages, likelihood, passes, correction, rl["micro_batch"], autocast,
                            old, clip)
        sync()
        scored = time.time()
        values = {f"mismatch/{k}": v for k, v in values.items()} | critic_values
        bias_time = 0.0
        measure = (config["bias"]["every"] and step % config["bias"]["every"] == 0 and advantages.any()
                   and (likelihood != "exact" or mismatched or epochs > 1))
        if measure:
            bias_started = time.time()
            gradient = flat_grad(model)
            exact = gradient_of(reference, exact=True)
            values |= compare(gradient, exact, "bias")
            if config["bias"].get("decompose"):
                gradients = {"plain": gradient_of(Correction()), "centered": gradient_of(Correction(center=True))}
                parts = ("drift", "score")
                if mismatched:
                    gradients["reweighted"] = gradient_of(Correction(tis=float("inf"), center=True))
                    parts = ("drift", "reweight", "score")
                gradients["exact"] = exact
                values |= {f"decompose/{k}": v for k, v in decompose(gradients, parts).items()}
                if correction.tis not in (None, float("inf")):
                    # The run's own truncation: its drift, what the cap removes from full weights, the score error.
                    tis = {"tis": gradient_of(Correction(tis=correction.tis)),
                           "tis_centered": gradient_of(Correction(tis=correction.tis, center=True)),
                           "reweighted": gradients.get("reweighted")
                           if "reweighted" in gradients else gradient_of(Correction(tis=float("inf"), center=True)),
                           "exact": exact}
                    values |= {f"decompose_tis/{k}": v for k, v in decompose(tis, ("drift", "clip", "score")).items()}
                    drift = tis["tis"] - tis["tis_centered"]
                    del tis
                else:
                    drift = gradients["plain"] - gradients["centered"]
                if accumulator:
                    values |= {f"accumulate/{k}": v for k, v in accumulator.add(gradient, exact, drift).items()}
                del gradients, drift
            restore(gradient)
            del gradient, exact
            sync()
            bias_time = time.time() - bias_started
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), rl["grad_clip"])
        optimizer.step()
        for epoch in range(1, epochs):
            optimizer.zero_grad(set_to_none=True)
            later = accumulate(model, rollout, advantages, likelihood, passes, correction, rl["micro_batch"], autocast,
                               old, clip)
            if measure and epoch == 1:
                # From the second epoch the trainer has moved off the sampler: full importance weights
                # against it give the reference, and PPO's clip leaves a drift that centering can remove.
                bias_started = time.time()
                gradient = flat_grad(model)
                exact = gradient_of(Correction(tis=float("inf")), exact=True)
                values |= compare(gradient, exact, "bias_epoch1")
                plain = Correction(tis=correction.tis)
                gradients = {"plain": gradient_of(plain, old),
                             "centered": gradient_of(Correction(tis=correction.tis, center=True,
                                                               center_gate=correction.center_gate), old),
                             "exact": exact}
                values |= {f"decompose_epoch1/{k}": v for k, v in decompose(gradients, ("drift", "score")).items()}
                restore(gradient)
                del gradient, exact, gradients
                sync()
                bias_time += time.time() - bias_started
            torch.nn.utils.clip_grad_norm_(model.parameters(), rl["grad_clip"])
            optimizer.step()
            values[f"ppo/clipped_epoch{epoch}"] = later["ppo_clipped"]
            # KL(sampler || trainer after `epoch` updates) on the sampled tokens, the probes' KL for epochs-(epoch+1).
            values[f"ppo/kl_epoch{epoch}"] = later["kl_sampler_trainer"]
        sync()
        step += 1
        values |= {"train/reward": rewards.mean().item(), "train/grad_norm": norm.item(),
                   "train/zero_signal_groups": (rewards.view(-1, group).std(1) == 0).float().mean().item(),
                   "train/response_tokens": rollout["mask"].sum(1).float().mean().item(),
                   "time/rollout": sampled - started, "time/score_backward": scored - sampled,
                   "time/step": time.time() - started - bias_time,
                   # What a sampler would ship to the trainer this step: fp32 states (replay) and top-k head ids
                   # plus log-probs and the sampled token's log-prob (every method).
                   "bytes/states": rollout["mask"].sum().item() * model.lm_head.in_features * 4,
                   "bytes/topk": rollout["mask"].sum().item() * (rl["topk"] * 8 + 4)}
        metrics.log(step, values)
        if step % config["eval"]["every"] == 0 or step == rl["steps"]:
            run_eval()
        if step % rl["checkpoint_every"] == 0:
            atomic_save({"model": model.state_dict(), "optimizer": optimizer.state_dict(), "step": step,
                         "sample_generator": sample_generator.get_state()}
                        | ({"critic": critic.state_dict(), "critic_optimizer": critic_optimizer.state_dict()}
                           if use_critic else {}), checkpoint)
    metrics.close()


if __name__ == "__main__":
    main()
