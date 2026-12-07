"""End-to-end CPU smoke runs of ft.rl_nanochat on a tiny random nanochat FT: two RL steps per setting,
covering the trainer likelihoods, the corrections, the sampler mismatches and PPO with a critic."""

import json
import pickle
import sys
from pathlib import Path

import pytest
import tiktoken
import torch

from ft import nanochat_fbt as nc
from ft import rl_nanochat

CONFIG = Path(__file__).resolve().parents[1] / "ft/configs/rl-nanochat.yaml"
SPECIAL = ["<|bos|>", "<|user_start|>", "<|user_end|>", "<|assistant_start|>", "<|assistant_end|>"]


@pytest.fixture(scope="module")
def checkpoint(tmp_path_factory):
    """A pretrained-nanochat-style directory: meta_*.json, model_*.pt and a byte-level tokenizer.pkl."""
    path = tmp_path_factory.mktemp("tiny-nanochat")
    enc = tiktoken.Encoding("bytes", pat_str=r"\S+|\s+", mergeable_ranks={bytes([i]): i for i in range(256)},
                            special_tokens={name: 256 + i for i, name in enumerate(SPECIAL)})
    (path / "tokenizer.pkl").write_bytes(pickle.dumps(enc))
    config = {"vocab_size": 256 + len(SPECIAL), "n_layer": 2, "n_head": 2, "n_kv_head": 2, "n_embd": 32, "sequence_len": 512}
    (path / "meta_000000.json").write_text(json.dumps({"model_config": config}))
    torch.manual_seed(0)
    model = nc.NanoChatFBT(nc.Config(**config))
    torch.save({k: v for k, v in model.state_dict().items() if not k.startswith("fusion.")}, path / "model_000000.pt")
    return path


SETTINGS = {
    "exact": [],
    "kpass-sc-decompose": ["method.likelihood=kpass", "method.passes=1", "method.center=true", "bias.decompose=true"],
    "replay-tis-sc-batch": ["method.likelihood=replay", "method.tis=2.0", "method.center=true", "rl.baseline=batch",
                            "bias.decompose=true"],
    "lag-accumulate": ["method.likelihood=replay", "method.tis=2.0", "method.center=true", "rl.staleness=1",
                       "bias.decompose=true", "bias.accumulate=2"],
    "logit-noise": ["method.likelihood=replay", "method.center=true", "rl.logit_noise=0.5", "bias.decompose=true"],
    "weight-offset": ["method.likelihood=replay", "method.tis=2.0", "rl.weight_noise=0.01", "bias.decompose=true"],
    "int8-sampler": ["method.likelihood=kpass", "method.passes=2", "method.center=true", "sampler.weights=int8"],
    "reuse-ppo-token": ["method.likelihood=kpass", "method.passes=2", "method.center=true", "method.center_gate=token",
                        "rl.epochs=2"],
    "ppo-critic": ["method.likelihood=replay", "method.center=true", "rl.advantage=critic", "rl.epochs=2"],
    "fixed-length-chunked": ["method.likelihood=replay", "method.tis=2.0", "method.center=true", "rl.staleness=1",
                             "rl.ignore_stop=true", "rl.sample_chunk=2", "bias.decompose=true"],
    "state-quant-fp8": ["method.likelihood=replay", "method.tis=2.0", "method.state_quant=fp8", "bias.decompose=true"],
    "state-quant-int4": ["method.likelihood=replay", "method.tis=2.0", "method.state_quant=int4", "rl.staleness=1"],
}


@pytest.mark.parametrize("name", SETTINGS)
def test_two_rl_steps(checkpoint, tmp_path, monkeypatch, name):
    out = tmp_path / name
    args = [f"checkpoint={checkpoint}", f"output_dir={out}", "terms=[2,2]", "digits=[1,1]", "rl.steps=2",
            "rl.prompts=2", "rl.group=2", "rl.max_new_tokens=6", "rl.topk=8", "rl.micro_batch=4",
            "eval.count=2", "eval.every=100", "bias.every=1", "bias.micro_batch=4", *SETTINGS[name]]
    monkeypatch.setattr(sys, "argv", ["rl_nanochat", "--config", str(CONFIG), *args])
    rl_nanochat.main()
    rows = [json.loads(line) for line in (out / "metrics.jsonl").read_text().splitlines()]
    steps = [r for r in rows if "train/reward" in r]
    assert len(steps) == 2 and all(torch.isfinite(torch.tensor(list(r.values()))).all() for r in rows)


def test_two_sft_steps_then_rl_from_the_ft(checkpoint, tmp_path, monkeypatch):
    from ft import sft_nanochat
    sft = tmp_path / "sft"
    args = [f"base_model={checkpoint}", f"output_dir={sft}", "terms=[2,2]", "digits=[1,1]", "train.steps=2",
            "train.batch=2", "train.micro_batch=2", "train.warmup=1", "train.log_every=1", "eval.every=2",
            "eval.mismatch_count=2", "eval.sets={t2: {terms: [2, 2], digits: [1, 1], count: 2}}"]
    monkeypatch.setattr(sys, "argv", ["sft_nanochat", "--config", str(CONFIG.with_name("sft-nanochat.yaml")), *args])
    sft_nanochat.main()
    assert (sft / "fbt.pt").exists()
    out = tmp_path / "rl"
    monkeypatch.setattr(sys, "argv", ["rl_nanochat", "--config", str(CONFIG), f"checkpoint={sft}", f"output_dir={out}",
                                      "terms=[2,2]", "digits=[1,1]", "rl.steps=1", "rl.prompts=2", "rl.group=2",
                                      "rl.max_new_tokens=6", "rl.topk=8", "eval.count=2", "bias.every=0"])
    rl_nanochat.main()
    assert (out / "metrics.jsonl").exists()


def test_a_downloaded_ft_falls_back_to_the_nanochat_base_for_config_and_tokenizer(checkpoint, tmp_path, monkeypatch):
    model = nc.load(str(checkpoint))[0]
    ft = tmp_path / "sft-k3-cont"
    ft.mkdir()
    torch.save({"model": model.state_dict()}, ft / "fbt.pt")
    (ft / "source.json").write_text(json.dumps({"base": "/no/such/machine/sft-k3"}))
    monkeypatch.setenv("FT_NANOCHAT_BASE", str(checkpoint))
    loaded, tokenizer = nc.load(str(ft))
    assert tokenizer.assistant_end == 260
    for a, b in zip(loaded.parameters(), model.parameters()):
        torch.testing.assert_close(a, b)
