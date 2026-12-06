"""Convert nanochat mid-d20 into an FBT by SFT on Reasoning Gym chain_sum with K passes.

Every batch runs `passes` parallel passes with feedback on the response positions and trains on
the response tokens with the FBT paper's Eq. 12 (pass 1's loss plus the mean of the later
passes'), state jitter as in the paper. The fusion starts as the identity on the embedding, so
step 0 is the pretrained model. Evaluation decodes exactly.

    python -m ft.sft_nanochat --config ft/configs/sft-nanochat.yaml
"""

import argparse
import json
import math
from pathlib import Path
import time

import torch

from . import rg_data
from .common import Metrics, Stop, atomic_save, load_config, setup_device
from .nanochat_fbt import exact_logits, left_pad, load, sample


def chat_batch(tokenizer, entries, device):
    """Prompts left-padded and responses right-padded (with the stop token), so every response
    starts at the same column, as rollouts do. Returns ids, validity, the response region (the
    positions that take feedback), the response mask and the prompt width."""
    prompt, prompt_valid = left_pad([tokenizer.prompt(e["question"]) for e in entries], tokenizer.bos, device)
    responses = [tokenizer.encode(rg_data.solution(e)) + [tokenizer.assistant_end] for e in entries]
    width = max(map(len, responses))
    response = torch.full((len(entries), width), tokenizer.assistant_end, dtype=torch.long)
    mask = torch.zeros(len(entries), width, dtype=torch.bool)
    for i, r in enumerate(responses):
        response[i, :len(r)] = torch.tensor(r)
        mask[i, :len(r)] = True
    return sequence_layout(prompt, prompt_valid, response.to(device), mask.to(device))


def sequence_layout(prompt, prompt_valid, response, mask):
    ids = torch.cat([prompt, response], 1)
    valid = torch.cat([prompt_valid, torch.ones_like(mask)], 1)
    region = torch.cat([torch.zeros_like(prompt_valid), torch.ones_like(mask)], 1)
    return {"ids": ids, "valid": valid, "region": region, "prompt": prompt, "prompt_valid": prompt_valid,
            "response": response, "mask": mask, "width": prompt.shape[1]}


def response_logp(logits, width):
    """Logits from position width - 1 on (parallel_logits(..., start=width - 1)) -> log-probabilities
    predicting each response token."""
    return logits[:, :-1].float().log_softmax(-1)


def response_loss(logits, batch):
    logp = response_logp(logits, batch["width"])
    nll = -logp.gather(-1, batch["response"][..., None])[..., 0]
    return nll[batch["mask"]].mean()


@torch.no_grad()
def evaluate(model, tokenizer, data, count, device, batch=64, generator=None) -> dict:
    """Sampled and greedy exact-decoder accuracy, and the share of 8-sample groups with mixed rewards."""
    entries = [data[i] for i in range(count)]
    result = {}
    for mode, greedy in (("sampled", False), ("greedy", True)):
        rewards = []
        for start in range(0, count, batch):
            part = entries[start:start + batch]
            prompt, valid = left_pad([tokenizer.prompt(e["question"]) for e in part], tokenizer.bos, device)
            with torch.autocast("cuda", torch.bfloat16):
                out = sample(model, prompt, valid, 256, tokenizer.assistant_end, generator, greedy)
            for e, tokens, mask in zip(part, out["response"], out["mask"]):
                rewards.append(rg_data.reward(tokenizer.decode(tokens[mask]), e, data))
        result[mode] = sum(rewards) / len(rewards)
    return result


@torch.no_grad()
def mismatch(model, tokenizer, data, count, device, passes=(1, 2, 3, 4), batch=32, bf16=True) -> dict:
    """KL(exact || K-pass) and |log p| error per response token on correct solutions, and the
    replay control (exact values, so its error is numerical)."""
    sums, tokens = {}, 0
    for start in range(0, count, batch):
        b = chat_batch(tokenizer, [data[i] for i in range(start, min(count, start + batch))], device)
        with torch.autocast("cuda", torch.bfloat16, enabled=bf16):
            exact, states = exact_logits(model, b["prompt"], b["prompt_valid"], b["response"])
            exact_logp = exact.float().log_softmax(-1)
            target = b["response"][..., None]
            tokens += b["mask"].sum().item()
            for k in passes:
                for name, st in (("kpass", None), ("replay", states)):
                    logp = response_logp(model.parallel_logits(b["ids"], b["valid"], b["region"], k, st,
                                                               start=b["width"] - 1), b["width"])
                    kl = (exact_logp.exp() * (exact_logp - logp)).sum(-1)
                    err = (logp.gather(-1, target) - exact_logp.gather(-1, target))[..., 0].abs()
                    for key, value in ((f"{name}{k}/kl", kl), (f"{name}{k}/abs_logp", err)):
                        sums[key] = sums.get(key, 0.0) + value[b["mask"]].sum().item()
    return {k: v / tokens for k, v in sums.items()}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("overrides", nargs="*")
    args = parser.parse_args()
    config = load_config(args.config, args.overrides)
    device = setup_device(config["seed"])
    torch.backends.cuda.matmul.allow_tf32 = True  # bf16 autocast dominates; TF32 only touches fp32 leftovers
    out = Path(config["output_dir"])
    out.mkdir(parents=True, exist_ok=True)
    model, tokenizer = load(config["base_model"], device)
    train = config["train"]
    fusion = list(model.fusion.parameters())
    rest = [p for n, p in model.named_parameters() if not n.startswith("fusion.")]
    optimizer = torch.optim.AdamW([{"params": rest, "lr": train["lr"]}, {"params": fusion, "lr": train["fusion_lr"]}],
                                  betas=(0.9, 0.95), weight_decay=0.0)
    for group in optimizer.param_groups:
        group["base_lr"] = group["lr"]
    data = rg_data.dataset(config["seed"], train["steps"] * train["batch"], tuple(config["terms"]), tuple(config["digits"]))
    evals = {name: rg_data.dataset(10_000 + i, spec["count"], tuple(spec["terms"]), tuple(spec["digits"]))
             for i, (name, spec) in enumerate(config["eval"]["sets"].items())}
    step, checkpoint = 0, out / "last.pt"
    if checkpoint.exists():
        state = torch.load(checkpoint, map_location=device, weights_only=False)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        step = state["step"]
    metrics = Metrics(out, config, config.get("name", out.name))
    stop = Stop()
    (out / "source.json").write_text(json.dumps({"base": config["base_model"]}))

    def save_snapshot(name):
        atomic_save({"model": {k: v.to(torch.bfloat16) for k, v in model.state_dict().items()}, "step": step}, out / name)

    def run_eval():
        model.eval()
        values = {"fusion/state_norm": model.fusion.state.weight.norm().item()}
        for name, data_set in evals.items():
            for key, value in evaluate(model, tokenizer, data_set, config["eval"]["sets"][name]["count"], device).items():
                values[f"eval/{name}/{key}"] = value
        first = next(iter(evals.values()))
        for key, value in mismatch(model, tokenizer, first, config["eval"]["mismatch_count"], device).items():
            values[f"mismatch/{key}"] = value
        metrics.log(step, values)
        print(step, {k: round(v, 4) for k, v in values.items()}, flush=True)

    if step == 0:
        run_eval()
    started = time.time()
    while step < train["steps"] and not stop.requested:
        entries = [data[(step * train["batch"] + i) % len(data)] for i in range(train["batch"])]
        warm = min(1.0, (step + 1) / train["warmup"])
        decay = 0.5 * (1 + math.cos(math.pi * step / train["steps"]))
        for group in optimizer.param_groups:
            group["lr"] = group["base_lr"] * warm * decay
        model.train()
        optimizer.zero_grad(set_to_none=True)
        micro = train["micro_batch"]
        for offset in range(0, len(entries), micro):
            b = chat_batch(tokenizer, entries[offset:offset + micro], device)
            with torch.autocast("cuda", torch.bfloat16):
                logits = model.parallel_logits(b["ids"], b["valid"], b["region"], train["passes"], every_pass=True,
                                               jitter=train["jitter"], start=b["width"] - 1)
                losses = [response_loss(x, b) for x in logits]
                loss = losses[0] + (sum(losses[1:]) / (len(losses) - 1) if len(losses) > 1 else 0)
            # Microbatches weigh equally; their token counts differ little at one difficulty range.
            (loss * len(b["response"]) / len(entries)).backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), train["grad_clip"])
        optimizer.step()
        step += 1
        if step % train["log_every"] == 0:
            metrics.log(step, {"train/loss": loss.item(), **{f"train/loss_pass{i + 1}": l.item() for i, l in enumerate(losses)},
                               "train/grad_norm": norm.item(), "time/elapsed": time.time() - started})
        if step % config["eval"]["every"] == 0 or step == train["steps"]:
            run_eval()
            save_snapshot(f"model-{step}.pt")
            atomic_save({"model": model.state_dict(), "optimizer": optimizer.state_dict(), "step": step}, checkpoint)
    atomic_save({"model": model.state_dict()}, out / "fbt.pt")
    metrics.close()


if __name__ == "__main__":
    main()
