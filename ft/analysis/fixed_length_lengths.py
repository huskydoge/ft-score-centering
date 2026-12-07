"""Feasibility check for group 3: natural response length, stop rate and sampled reward of the SFT model on
longer chain sums (terms up to 130), with a 1600-token budget.

    python -m ft.analysis.fixed_length_lengths outputs/fbt_rl/nanochat/sft-k3-cont
"""

import sys
import time

import torch

from ft import rg_data
from ft.nanochat_fbt import left_pad, load, sample

dev = torch.device("cuda")
model, tok = load(sys.argv[1], dev, None)
model.eval()
for terms in [(3, 4), (8, 10), (16, 20), (30, 36), (60, 70), (120, 130)]:
    data = rg_data.dataset(1, 128, terms, (2, 2))
    entries = [data[i] for i in range(128)]
    prompt, valid = left_pad([tok.prompt(e["question"]) for e in entries], tok.bos, dev)
    t = time.time()
    with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
        out = sample(model, prompt, valid, 1600, tok.assistant_end)
    lens = out["mask"].sum(1).float()
    stopped = [bool((r[m] == tok.assistant_end).any()) for r, m in zip(out["response"], out["mask"])]
    rew = [rg_data.reward(tok.decode(r[m]), e, data) for e, r, m in zip(entries, out["response"], out["mask"])]
    print(f"terms={terms} prompt_len={prompt.shape[1]} mean_len={lens.mean():.0f} p90={lens.quantile(0.9):.0f} "
          f"stopped={sum(stopped)/128:.2f} reward={sum(rew)/128:.3f} sample_s={time.time()-t:.1f}", flush=True)
