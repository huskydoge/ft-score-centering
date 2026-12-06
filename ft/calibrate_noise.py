"""Per-token |log p/q| at sampled tokens: bf16 vs fp32 sampler, and the noisy sampler vs the clean policy per sigma."""
import json, sys
import torch
from ft import rg_data
from ft.nanochat_fbt import exact_logits, left_pad, load, sample

torch.backends.cuda.matmul.allow_tf32 = False
model, tok = load(sys.argv[1], "cuda"); model.eval()
data = rg_data.dataset(123, 64, (3, 4), (2, 2))
prompt, valid = left_pad([tok.prompt(e["question"]) for e in data for _ in range(4)], tok.bos, "cuda")

def gap(rollout, logq_token, autocast=False):
    with torch.no_grad(), torch.autocast("cuda", torch.bfloat16, enabled=autocast):
        logits = exact_logits(model, prompt, valid, rollout["response"])[0]
    logp = logits.float().log_softmax(-1).gather(-1, rollout["response"][..., None])[..., 0]
    m = rollout["mask"]
    return ((logp - logq_token).abs() * m).sum().item() / m.sum().item()

g = torch.Generator(device="cuda").manual_seed(0)
clean = sample(model, prompt, valid, 128, tok.assistant_end, g, topk=64)
print(json.dumps({"bf16_vs_fp32": gap(clean, clean["logprobs"], autocast=True)}), flush=True)
for sigma in [float(s) for s in sys.argv[2:]]:
    g = torch.Generator(device="cuda").manual_seed(0)
    noisy = sample(model, prompt, valid, 128, tok.assistant_end, g, topk=64, logit_noise=sigma)
    print(json.dumps({"sigma": sigma, "abs_log_ratio": gap(noisy, noisy["logprobs"])}), flush=True)
