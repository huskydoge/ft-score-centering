"""A public nanochat d20 (nanochat-students/mid-d20, Oct 2025 architecture) turned into an FBT.

The architecture matches that checkpoint: RMSNorm without gains, rotary on split halves before a
q/k RMSNorm, ReLU^2 MLP, untied head and a logit softcap of 15. Latent feedback uses the
reference repository's linear_addition fusion, norm(W_s norm(h_{t-1}) + W_t e_t), initialized
with W_s = 0 and W_t = I so that the converted model starts as exactly the pretrained one; SFT
then learns the feedback. Only response positions take feedback, so prompts prefill in one plain
pass and exact decoding is token by token over the response alone. Sequences are left-padded:
padding is masked out of attention and rotary positions start at each sequence's first token.
"""

from dataclasses import dataclass
import json
import os
from pathlib import Path
import pickle

import torch
from torch import Tensor, nn
from torch.nn import functional as F


def norm(x: Tensor) -> Tensor:
    return F.rms_norm(x, (x.size(-1),))


@dataclass(frozen=True)
class Config:
    vocab_size: int = 65536
    n_layer: int = 20
    n_head: int = 10
    n_kv_head: int = 10
    n_embd: int = 1280
    sequence_len: int = 2048


def rope(x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
    """x (batch, length, heads, head_dim); cos and sin (batch, length, 1, head_dim / 2)."""
    d = x.shape[-1] // 2
    x1, x2 = x[..., :d], x[..., d:]
    return torch.cat([x1 * cos + x2 * sin, x1 * (-sin) + x2 * cos], -1).to(x.dtype)


class Attention(nn.Module):
    def __init__(self, c: Config) -> None:
        super().__init__()
        self.n_head, self.n_kv_head, self.head_dim = c.n_head, c.n_kv_head, c.n_embd // c.n_head
        self.c_q = nn.Linear(c.n_embd, c.n_embd, bias=False)
        self.c_k = nn.Linear(c.n_embd, self.n_kv_head * self.head_dim, bias=False)
        self.c_v = nn.Linear(c.n_embd, self.n_kv_head * self.head_dim, bias=False)
        self.c_proj = nn.Linear(c.n_embd, c.n_embd, bias=False)

    def qkv(self, x: Tensor, cos: Tensor, sin: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        b, t, _ = x.shape
        q = self.c_q(x).view(b, t, self.n_head, self.head_dim)
        k = self.c_k(x).view(b, t, self.n_kv_head, self.head_dim)
        v = self.c_v(x).view(b, t, self.n_kv_head, self.head_dim)
        q, k = norm(rope(q, cos, sin)), norm(rope(k, cos, sin))
        return q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)

    def attend(self, q: Tensor, k: Tensor, v: Tensor, mask: Tensor) -> Tensor:
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, enable_gqa=self.n_head != self.n_kv_head)
        b, _, t, _ = q.shape
        return self.c_proj(y.transpose(1, 2).reshape(b, t, -1))


class MLP(nn.Module):
    def __init__(self, c: Config) -> None:
        super().__init__()
        self.c_fc = nn.Linear(c.n_embd, 4 * c.n_embd, bias=False)
        self.c_proj = nn.Linear(4 * c.n_embd, c.n_embd, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        return self.c_proj(F.relu(self.c_fc(x)).square())


class Block(nn.Module):
    def __init__(self, c: Config) -> None:
        super().__init__()
        self.attn, self.mlp = Attention(c), MLP(c)


class Fusion(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.state = nn.Linear(dim, dim, bias=False)
        self.token = nn.Linear(dim, dim, bias=False)
        nn.init.zeros_(self.state.weight)
        nn.init.eye_(self.token.weight)

    def forward(self, previous: Tensor, embedding: Tensor) -> Tensor:
        return norm(self.state(norm(previous)) + self.token(embedding))


class NanoChatFBT(nn.Module):
    def __init__(self, c: Config) -> None:
        super().__init__()
        self.config = c
        self.transformer = nn.ModuleDict({"wte": nn.Embedding(c.vocab_size, c.n_embd),
                                          "h": nn.ModuleList(Block(c) for _ in range(c.n_layer))})
        self.lm_head = nn.Linear(c.n_embd, c.vocab_size, bias=False)
        self.fusion = Fusion(c.n_embd)
        head_dim = c.n_embd // c.n_head
        inverse = 1.0 / (10000 ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
        angles = torch.outer(torch.arange(c.sequence_len, dtype=torch.float32), inverse)
        # The checkpoint was trained with bfloat16 rotary tables.
        self.register_buffer("cos", angles.cos().bfloat16(), persistent=False)
        self.register_buffer("sin", angles.sin().bfloat16(), persistent=False)

    # Pieces shared by the parallel and the token-by-token paths.
    def embed(self, idx: Tensor) -> Tensor:
        return norm(self.transformer.wte(idx).to(self.lm_head.weight.dtype))

    def rotary(self, positions: Tensor) -> tuple[Tensor, Tensor]:
        positions = positions.clamp_min(0)
        return self.cos[positions].unsqueeze(2), self.sin[positions].unsqueeze(2)

    def readout(self, h: Tensor) -> Tensor:
        logits = self.lm_head(norm(h)).float()
        return 15 * torch.tanh(logits / 15)

    def backbone(self, x: Tensor, positions: Tensor, valid: Tensor) -> Tensor:
        """Parallel causal pass; valid (batch, length) marks non-padding tokens."""
        length = x.shape[1]
        causal = torch.ones(length, length, dtype=torch.bool, device=x.device).tril()
        eye = torch.eye(length, dtype=torch.bool, device=x.device)
        mask = (causal & valid[:, None, :]) | eye  # padding queries attend to themselves only
        mask = mask[:, None]
        cos, sin = self.rotary(positions)
        for block in self.transformer.h:
            q, k, v = block.attn.qkv(norm(x), cos, sin)
            x = x + block.attn.attend(q, k, v, mask)
            x = x + block.mlp(norm(x))
        return x

    def parallel_logits(self, idx: Tensor, valid: Tensor, feedback: Tensor, passes: int,
                        states: Tensor | None = None, every_pass: bool = False, jitter: float = 0.0,
                        start: int = 0):
        """Logits after `passes` parallel passes. `feedback` (batch, length) marks the positions that
        fuse the previous position's state; without `states` pass 1 is plain, with them every pass
        fuses and the first reads the given states, detached (hidden-state replay). Logits cover
        positions from `start` on, since the full-vocabulary readout dominates memory."""
        positions = valid.long().cumsum(1) - 1
        e = self.embed(idx)
        outputs = []
        if states is None:
            h = self.backbone(e, positions, valid)
            outputs.append(h)
            passes -= 1
        else:
            h = states.detach()
        for _ in range(passes):
            state = h[:, :idx.shape[1] - 1]
            if jitter:
                state = norm(state) + torch.empty_like(state).uniform_(-jitter, jitter)
            fused = self.fusion(F.pad(state, (0, 0, 1, 0)), e)
            h = self.backbone(torch.where(feedback[..., None], fused, e), positions, valid)
            outputs.append(h)
        return [self.readout(h[:, start:]) for h in outputs] if every_pass else self.readout(h[:, start:])


class Decoder:
    """Exact decoding over the response: the prompt prefills in one plain pass, then each new
    token fuses the previous position's finished state. Keeps the KV cache as lists when
    gradients are enabled, so the same code scores fixed sequences exactly with autograd."""

    def __init__(self, model: NanoChatFBT, prompt: Tensor, valid: Tensor, state_transform=None, kv_transform=None) -> None:
        self.model = model
        self.positions = valid.long().cumsum(1) - 1
        self.valid = valid
        self.state_transform = state_transform or (lambda x: x)
        self.kv_transform = kv_transform or (lambda x: x)
        e = model.embed(prompt)
        cos, sin = model.rotary(self.positions)
        length = prompt.shape[1]
        causal = torch.ones(length, length, dtype=torch.bool, device=prompt.device).tril()
        mask = ((causal & valid[:, None, :]) | torch.eye(length, dtype=torch.bool, device=prompt.device))[:, None]
        self.keys, self.values = [], []
        x = e
        for block in model.transformer.h:
            q, k, v = block.attn.qkv(norm(x), cos, sin)
            k, v = self.kv_transform(k), self.kv_transform(v)
            self.keys.append([k])
            self.values.append([v])
            x = x + block.attn.attend(q, k, v, mask)
            x = x + block.mlp(norm(x))
        self.states = [x[:, i] for i in range(length)]
        self.next_position = self.positions[:, -1] + 1
        self.generated = 0

    def step(self, token: Tensor) -> Tensor:
        """token (batch,) -> its top-layer state (batch, dim), fusing the last state."""
        model = self.model
        e = model.embed(token[:, None])
        x = model.fusion(self.state_transform(self.states[-1])[:, None], e)
        cos, sin = model.rotary(self.next_position[:, None])
        self.generated += 1
        key_valid = torch.cat([self.valid, torch.ones(token.shape[0], self.generated, dtype=torch.bool,
                                                      device=token.device)], 1)
        mask = key_valid[:, None, None, :]
        for index, block in enumerate(model.transformer.h):
            q, k, v = block.attn.qkv(norm(x), cos, sin)
            self.keys[index].append(self.kv_transform(k))
            self.values[index].append(self.kv_transform(v))
            keys, values = torch.cat(self.keys[index], 2), torch.cat(self.values[index], 2)
            if not torch.is_grad_enabled():  # keep one tensor per layer instead of a growing list
                self.keys[index], self.values[index] = [keys], [values]
            x = x + block.attn.attend(q, keys, values, mask)
            x = x + block.mlp(norm(x))
        self.next_position = self.next_position + 1
        self.states.append(x[:, 0])
        return x[:, 0]


def exact_logits(model: NanoChatFBT, prompt: Tensor, valid: Tensor, response: Tensor) -> tuple[Tensor, Tensor]:
    """Exact logits predicting each response token (batch, response, vocab), and the states of
    every position but the last."""
    decoder = Decoder(model, prompt, valid)
    logits = [model.readout(decoder.states[-1])]
    for i in range(response.shape[1] - 1):
        logits.append(model.readout(decoder.step(response[:, i])))
    return torch.stack(logits, 1), torch.stack(decoder.states, 1)


@torch.no_grad()
def sample(model: NanoChatFBT, prompt: Tensor, valid: Tensor, new_tokens: int, stop: int,
           generator: torch.Generator | None = None, greedy: bool = False, topk: int | None = None,
           gumbel: bool = False, temperature: float = 1.0, sample_topk: int | None = None,
           state_transform=None, kv_transform=None, logit_noise: float = 0.0) -> dict[str, Tensor]:
    """Exact rollouts until `stop` (kept) or `new_tokens`. Returns the response, its mask (tokens
    up to and including stop), the sampler's log-probabilities (over the vocabulary, or with
    `topk` its top-k head plus each sampled token's), and the states of every consumed position.
    With `gumbel`, tokens are argmax(log p + Gumbel noise) drawn from `generator`: two samplers
    given equally seeded generators then share their noise, so their rollouts differ only where
    their distributions do. `temperature`, `logit_noise` sigma (adds sigma * N(0, 1) to every
    logit) and `sample_topk` change the sampling distribution, and the returned log-probabilities
    are of that distribution. `state_transform` applies to the state fed back and `kv_transform`
    to the cached keys and values."""
    decoder = Decoder(model, prompt, valid, state_transform, kv_transform)
    tokens, logprobs, head_ids, head_logprobs = [], [], [], []
    alive = torch.ones(prompt.shape[0], dtype=torch.bool, device=prompt.device)
    masks = []
    for i in range(new_tokens):
        logits = model.readout(decoder.states[-1]).float() / temperature
        if logit_noise:
            logits = logits + logit_noise * torch.randn(logits.shape, generator=generator, device=logits.device)
        if sample_topk is not None:
            kept = logits.topk(sample_topk, -1).indices
            logits = torch.full_like(logits, -torch.inf).scatter(-1, kept, logits.gather(-1, kept))
        logp = logits.log_softmax(-1)
        if greedy:
            token = logp.argmax(-1)
        elif gumbel:
            u = torch.rand(logp.shape, generator=generator, device=logp.device).clamp_min(1e-20)
            token = (logp - torch.log(-torch.log(u))).argmax(-1)
        else:
            token = torch.multinomial(logp.exp(), 1, generator=generator)[:, 0]
        token = torch.where(alive, token, stop)
        tokens.append(token)
        if topk is None:
            logprobs.append(logp)
        else:
            values, ids = logp.topk(topk, -1)
            head_ids.append(ids)
            head_logprobs.append(values)
            logprobs.append(logp.gather(-1, token[:, None])[:, 0])
        masks.append(alive.clone())
        alive = alive & (token != stop)
        if i + 1 < new_tokens and alive.any():
            decoder.step(token)
        elif i + 1 < new_tokens:
            break
    out = {"response": torch.stack(tokens, 1), "mask": torch.stack(masks, 1), "logprobs": torch.stack(logprobs, 1),
           "states": torch.stack(decoder.states, 1)}
    if topk is not None:
        out |= {"topk_ids": torch.stack(head_ids, 1), "topk_logprobs": torch.stack(head_logprobs, 1)}
    return out


def load(directory: str, device="cpu", weights: str | None = None) -> tuple[NanoChatFBT, "Tokenizer"]:
    """A pretrained nanochat checkpoint directory (model_*.pt, meta_*.json, tokenizer.pkl), or an
    FBT run directory saved by sft_nanochat.py (fbt.pt, or the snapshot named by `weights`)."""
    path = Path(directory)
    base = path
    while not list(base.glob("meta_*.json")):  # an FBT run records the directory it started from
        recorded = Path(json.loads((base / "source.json").read_text())["base"])
        # A downloaded checkpoint records a path on our machines; all FTs here share the nanochat d20's
        # config and tokenizer, so fall back to that checkpoint.
        base = recorded if recorded.exists() else Path(os.environ.get("FT_NANOCHAT_BASE", "outputs/fbt_rl/hf/mid-d20"))
    meta = json.loads(next(base.glob("meta_*.json")).read_text())
    config = Config(**meta["model_config"])
    model = NanoChatFBT(config)
    if weights is not None or (path / "fbt.pt").exists():
        state = torch.load(path / (weights or "fbt.pt"), map_location="cpu", weights_only=False)["model"]
        model.load_state_dict({k: v.float() for k, v in state.items()})
    else:
        state = torch.load(next(path.glob("model_*.pt")), map_location="cpu", weights_only=True)
        state = {k.removeprefix("_orig_mod."): v.float() for k, v in state.items()}
        missing, unexpected = model.load_state_dict(state, strict=False)
        assert not unexpected and all(k.startswith("fusion.") for k in missing), (missing, unexpected)
    return model.to(device), Tokenizer(base / "tokenizer.pkl")


class Tokenizer:
    def __init__(self, file: Path) -> None:
        with open(file, "rb") as source:
            self.enc = pickle.load(source)
        special = {name: self.enc.encode_single_token(name) for name in self.enc.special_tokens_set}
        self.bos, self.user_start, self.user_end = special["<|bos|>"], special["<|user_start|>"], special["<|user_end|>"]
        self.assistant_start, self.assistant_end = special["<|assistant_start|>"], special["<|assistant_end|>"]

    def prompt(self, question: str) -> list[int]:
        return ([self.bos, self.user_start] + self.enc.encode_ordinary(question)
                + [self.user_end, self.assistant_start])

    def encode(self, text: str) -> list[int]:
        return self.enc.encode_ordinary(text)

    def decode(self, ids) -> str:
        return self.enc.decode([int(i) for i in ids])


def left_pad(rows: list[list[int]], pad: int, device) -> tuple[Tensor, Tensor]:
    width = max(map(len, rows))
    ids = torch.full((len(rows), width), pad, dtype=torch.long)
    valid = torch.zeros(len(rows), width, dtype=torch.bool)
    for i, row in enumerate(rows):
        ids[i, width - len(row):] = torch.tensor(row)
        valid[i, width - len(row):] = True
    return ids.to(device), valid.to(device)
