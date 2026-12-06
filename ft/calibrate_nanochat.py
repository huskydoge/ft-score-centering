"""Exact-decoder accuracy of an FBT nanochat checkpoint per chain_sum difficulty, and the K-pass
mismatch in bfloat16 and float32 (whose replay rows give each precision's numerical floor).

    python -m ft.calibrate_nanochat --checkpoint .../sft-k3 --difficulty 3x1 4x2 2-3x1-2
"""

import argparse
import json

import torch

from . import rg_data
from .common import setup_device
from .nanochat_fbt import load
from .sft_nanochat import evaluate, mismatch


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--weights")
    parser.add_argument("--difficulty", nargs="+", required=True, help="TERMSxDIGITS, each a value or a LOW-HIGH range")
    parser.add_argument("--count", type=int, default=256)
    args = parser.parse_args()
    device = setup_device(0)
    torch.backends.cuda.matmul.allow_tf32 = False
    model, tokenizer = load(args.checkpoint, device, args.weights)
    model.eval()
    for item in args.difficulty:
        data = rg_data.dataset(20_000, args.count, *rg_data.parse_difficulty(item))
        with torch.autocast("cuda", torch.bfloat16):
            row = {"difficulty": item, **evaluate(model, tokenizer, data, args.count, device)}
        print(json.dumps(row), flush=True)
    data = rg_data.dataset(20_000, 64, (4, 4), (2, 2))
    for bf16 in (True, False):
        values = mismatch(model, tokenizer, data, 64, device, bf16=bf16)
        print(json.dumps({"bf16": bf16, **{k: round(v, 5) for k, v in values.items() if k.endswith("kl")}}), flush=True)


if __name__ == "__main__":
    main()
