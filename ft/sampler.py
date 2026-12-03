"""Sampler-side mismatch for the nanochat FBT: what makes rollouts differ from the trainer's model.

Weight perturbations build the state a separate sampler copy loads. Quantization emulates the
format's rounding in float32. Weights use one absmax scale per tensor or per output channel, and
activations one per token (dynamic W8A8). Deployed checkpoints usually keep the embedding and the
output head in high precision, which `quantized="blocks"` reproduces.
"""

from contextlib import nullcontext
from dataclasses import dataclass

import torch
from torch import Tensor

from .nanochat_fbt import sample


@dataclass(frozen=True)
class SamplerSpec:
    precision: str = "fp32"  # fp32 | bf16
    weight_noise: float = 0.0  # std of a fixed isotropic Gaussian offset on the weights
    weights: str | None = None  # None | fp8 | int8
    weight_scale: str = "tensor"  # tensor | channel
    quantized: str = "all"  # all | blocks | blocks+fusion: the tensors `weights` applies to
    act_bits: int | None = None  # inputs of the blocks' linear layers
    kv_bits: int | None = None
    state_bits: int | None = None
    temperature: float = 1.0
    sample_topk: int | None = None

    @property
    def perturbs_weights(self) -> bool:
        return bool(self.weight_noise) or self.weights is not None

    @property
    def is_on_policy(self) -> bool:
        return self == SamplerSpec()


def uniform_quantize(x: Tensor, bits: int) -> Tensor:
    """Linear quantization over each row's range in the last dimension."""
    low, high = x.amin(-1, keepdim=True), x.amax(-1, keepdim=True)
    step = (high - low).clamp_min(1e-12) / (2 ** bits - 1)
    return ((x - low) / step).round() * step + low


QUANTIZED = {"all": ("",), "blocks": ("transformer.h.",), "blocks+fusion": ("transformer.h.", "fusion.")}


def absmax(x: Tensor, per_channel: bool) -> Tensor:
    """Per output channel is per row of an (out, in) weight matrix."""
    return (x.abs().amax(-1, keepdim=True) if per_channel and x.dim() > 1 else x.abs().max()).clamp_min(1e-12)


def int8_weights(x: Tensor, per_channel: bool = False) -> Tensor:
    step = absmax(x, per_channel) / 127
    return (x / step).round() * step


def fp8_weights(x: Tensor, per_channel: bool = False) -> Tensor:
    """FP8 E4M3 rounding after scaling the largest value to the format's maximum, 448."""
    scale = 448 / absmax(x, per_channel)
    y = x * scale
    mantissa, exponent = torch.frexp(y)
    rounded = torch.ldexp((mantissa * 16).round() / 16, exponent)
    subnormal = (y * 2 ** 9).round() / 2 ** 9
    return torch.where(y.abs() < 2 ** -6, subnormal, rounded).clamp(-448, 448) / scale


class Perturbation:
    """Maps the trainer's state to the sampler's. The noise is drawn once and stays fixed, so the
    sampler is a constant offset from whatever weights it copies."""

    def __init__(self, spec: SamplerSpec, seed: int = 12345) -> None:
        self.spec, self.seed = spec, seed
        self.noise: dict[str, Tensor] = {}

    def __call__(self, state: dict[str, Tensor]) -> dict[str, Tensor]:
        spec, result = self.spec, {}
        for index, (name, value) in enumerate(state.items()):
            value = value.detach().float()
            if spec.weight_noise:
                if name not in self.noise:
                    generator = torch.Generator(device=value.device).manual_seed(self.seed + index)
                    self.noise[name] = torch.randn(value.shape, generator=generator, device=value.device, dtype=value.dtype)
                value = value + spec.weight_noise * self.noise[name]
            per_channel = {"tensor": False, "channel": True}[spec.weight_scale]
            if spec.weights is None or not name.startswith(QUANTIZED[spec.quantized]):
                pass
            elif spec.weights == "int8":
                value = int8_weights(value, per_channel)
            elif spec.weights == "fp8":
                value = fp8_weights(value, per_channel)
            else:
                raise ValueError(f"unknown weight format {spec.weights}")
            result[name] = value
        return result


def sample_with(spec: SamplerSpec, model, prompt: Tensor, valid: Tensor, new_tokens: int, stop: int, generator,
                topk: int, gumbel: bool = False, logit_noise: float = 0.0) -> dict[str, Tensor]:
    """Rollouts from `model` (already holding any perturbed weights) under the rest of `spec`, in float32."""
    precision = torch.autocast("cuda", torch.bfloat16) if spec.precision == "bf16" else nullcontext()
    state_transform = (lambda x: uniform_quantize(x, spec.state_bits)) if spec.state_bits else None
    kv_transform = (lambda x: uniform_quantize(x, spec.kv_bits)) if spec.kv_bits else None
    hooks = []
    if spec.act_bits:
        limit = 2 ** (spec.act_bits - 1) - 1

        def quantize_input(module, args):
            step = absmax(args[0], True) / limit
            return ((args[0] / step).round() * step,)

        hooks = [m.register_forward_pre_hook(quantize_input) for n, m in model.named_modules()
                 if n.startswith("transformer.h.") and isinstance(m, torch.nn.Linear)]
    try:
        with precision:
            out = sample(model, prompt, valid, new_tokens, stop, generator, topk=topk, gumbel=gumbel,
                         temperature=spec.temperature, sample_topk=spec.sample_topk,
                         state_transform=state_transform, kv_transform=kv_transform, logit_noise=logit_noise)
    finally:
        for hook in hooks:
            hook.remove()
    return {k: v.float() if v.is_floating_point() else v for k, v in out.items()} | {"prompt": prompt, "prompt_valid": valid}
