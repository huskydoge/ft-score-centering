"""CPU toy of PPO's clip meeting score centering (topk_policy_loss), several epochs on one batch.

A linear softmax policy over a small vocabulary, one token per response, group-normalized rewards
for hitting a prompt's answer set, and a sampler q close to the old policy. After each epoch:
the fraction of sampled tokens and of the policy's probability mass whose ratio p / p_old is past the
clip (tokens: in their advantage's direction; mass: either way), and KL(p_old || p).
Compares PPO, PPO + SC with entry gating and with token gating, for a full-vocabulary head and a
top-k head with a tail.

    python -m ft.analysis.ppo_center_toy
"""

import torch

from ft.critic import ppo_scale
from ft.losses import Correction, topk_policy_loss

V, D, PROMPTS, GROUP, CLIP, EPOCHS = 64, 16, 64, 8, 0.2, 4


def run(correction, k, lr, seed=0, sampler_noise=0.1):
    g = torch.Generator().manual_seed(seed)
    w0 = torch.randn(V, D, generator=g, dtype=torch.float64)
    x = torch.randn(PROMPTS, D, generator=g, dtype=torch.float64).repeat_interleave(GROUP, 0)
    answers = torch.rand(PROMPTS, V, generator=g).argsort(-1)[:, :6].repeat_interleave(GROUP, 0)
    old_logp = (x @ w0.T).log_softmax(-1)
    q_logp = (x @ w0.T + sampler_noise * torch.randn(x.shape[0], V, generator=g, dtype=torch.float64)).log_softmax(-1)
    tokens = torch.multinomial(q_logp.exp(), 1, generator=g)
    rewards = (answers == tokens).any(-1).double()
    r = rewards.view(PROMPTS, GROUP)
    adv = ((r - r.mean(1, keepdim=True)) / r.std(1, keepdim=True).clamp_min(1e-6)).view(-1)
    head_logq, ids = q_logp.topk(k, -1)
    old_head = old_logp.gather(-1, ids)
    old = (old_logp.gather(-1, tokens)[:, 0][:, None], old_head[:, None],
           (1 - old_head.exp().sum(-1)).clamp_min(1e-6).log()[:, None])
    w = w0.clone().requires_grad_(True)
    mask = torch.ones(x.shape[0], 1, dtype=torch.bool)
    rows = []
    for epoch in range(EPOCHS):
        logp = (x @ w.T).log_softmax(-1)
        loss, _ = topk_policy_loss(logp[:, None], ids[:, None], head_logq[:, None], q_logp.gather(-1, tokens),
                                   tokens, adv, mask, correction, old, CLIP)
        w.grad = None
        (loss / x.shape[0]).backward()
        with torch.no_grad():
            w -= lr * w.grad
            new = (x @ w.T).log_softmax(-1)
            ratio_token = (new.gather(-1, tokens)[:, 0] - old[0][:, 0]).exp()
            past = (((adv > 0) & (ratio_token > 1 + CLIP)) | ((adv < 0) & (ratio_token < 1 - CLIP)))
            outside = ((new - old_logp).abs() > torch.log(torch.tensor(1 + CLIP))).double()
            rows.append({"tokens_past": past[adv != 0].double().mean().item(),
                         "mass_outside": (new.exp() * outside).sum(-1).mean().item(),
                         "kl": (old_logp.exp() * (old_logp - new)).sum(-1).mean().item()})
    return rows


def main():
    variants = {"PPO": Correction(), "PPO+SC entry": Correction(center=True),
                "PPO+SC token": Correction(center=True, center_gate="token"),
                "PPO+TIS2": Correction(tis=2.0), "PPO+SC+TIS2 entry": Correction(tis=2.0, center=True),
                "PPO+SC+TIS2 token": Correction(tis=2.0, center=True, center_gate="token")}
    for lr in (2.0, 5.0, 10.0):
        for k in (V, 8):
            print(f"\n### lr {lr}, head k = {k}{' (full vocabulary, no tail)' if k == V else ' (tail)'}\n")
            print("| variant | sampled tokens past clip, epochs 1-4 | mass with ratio outside 1 ± clip | KL(p_old‖p) |")
            print("|---|---|---|---|")
            for name, c in variants.items():
                seeds = [run(c, k, lr, seed) for seed in range(5)]
                cell = lambda key: " / ".join(f"{sum(s[e][key] for s in seeds) / len(seeds):.3f}" for e in range(EPOCHS))
                print(f"| {name} | {cell('tokens_past')} | {cell('mass_outside')} | {cell('kl')} |")


if __name__ == "__main__":
    main()
