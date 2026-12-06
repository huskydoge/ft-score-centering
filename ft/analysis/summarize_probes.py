"""Bias, drift and variance per method from mismatch_probe.py's sketched gradients.

The norm of a mean of noisy vectors overestimates the norm of their expectation, so squared norms
use the unbiased estimator (|sum x|^2 - sum |x|^2) / (M (M - 1)), with delete-one jackknife standard
errors. Values below the noise floor are reported as 0.

    python -m ft.analysis.summarize_probes outputs/fbt_rl/nanochat/mismatch/natural
"""

import argparse
import json
from pathlib import Path

import torch


def squared_mean_norm(x: torch.Tensor) -> torch.Tensor:
    """x (..., batches, dim). Unbiased |E x|^2; with the Gram matrix, delete-one values are cheap."""
    m = x.shape[-2]
    return (x.sum(-2).square().sum(-1) - x.square().sum((-2, -1))) / (m * (m - 1))


def root(value: torch.Tensor) -> torch.Tensor:
    return value.clamp_min(0).sqrt()


def jackknife(statistic, x: torch.Tensor) -> tuple[float, float]:
    """statistic maps (batches, ...) to a scalar; returns its value and standard error."""
    m = x.shape[0]
    values = torch.stack([statistic(torch.cat([x[:i], x[i + 1:]])) for i in range(m)])
    return statistic(x).item(), (((values - values.mean()).square().sum() * (m - 1) / m).sqrt()).item()


def signal_resolved(row: dict) -> bool:
    return row["signal_norm"] > 0


def summarize_cell(cell: dict) -> dict:
    names, x = cell["names"], cell["sketches"].double()  # (batches, methods, dim)
    index = {n: i for i, n in enumerate(names)}
    reference = x[:, index[cell["reference"]]]
    # Each batch's sketches: (batches, stacked, dim) keep the pairing under the jackknife.
    signal = root(squared_mean_norm(reference)).item()
    # An unresolved signal (estimate at or below zero) leaves relative values undefined.
    scale = signal if signal > 0 else float("nan")
    row ={"setting": cell["setting"], "difficulty": cell["difficulty"], "batches": x.shape[0],
           "reward_on": sum(cell["reward_on"]) / len(cell["reward_on"]),
           "reward_off": sum(cell["reward_off"]) / len(cell["reward_off"]),
           "agreement": sum(cell["agreement"]) / len(cell["agreement"]),
           "tokens": sum(cell["tokens"]) / len(cell["tokens"]),
           "seconds_per_batch": sum(cell["seconds"]) / len(cell["seconds"]),
           "kl": {k: sum(v) / len(v) for k, v in cell["kl"].items()}, "signal_norm": signal, "methods": {}}
    reference_variance = (reference - reference.mean(0)).square().sum(-1).mean().item()
    for name in names:
        if name == cell["reference"]:
            continue
        g = x[:, index[name]]
        trainer, kind, correction = name.split("/")
        method = {"variance_ratio": (g - g.mean(0)).square().sum(-1).mean().item() / max(reference_variance, 1e-30)}
        if kind == "constant":
            # The constant-advantage expectation is pure drift: the true gradient is zero.
            value, error = jackknife(lambda v: root(squared_mean_norm(v)) / scale, g)
            method |= {"drift": value, "drift_se": error}
        else:
            d = g - reference
            value, error = jackknife(lambda v: root(squared_mean_norm(v)) / scale, d)
            cosine = torch.nn.functional.cosine_similarity(g, reference, -1)
            method |= {"bias": value, "bias_se": error, "cosine": cosine.mean().item(),
                       "cosine_se": (cosine.std() / cosine.numel() ** 0.5).item()}
            baseline = f"{trainer}/{kind}/none"
            if correction != "none" and baseline in index:
                paired = torch.stack([x[:, index[baseline]] - reference, d], 1)
                gain, gain_error = jackknife(
                    lambda v: (root(squared_mean_norm(v[:, 0])) - root(squared_mean_norm(v[:, 1]))) / scale, paired)
                method |= {"gain_vs_none": gain, "gain_se": gain_error}
        row["methods"][name] = method
    return row


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("directory")
    args = parser.parse_args()
    directory = Path(args.directory)
    rows = []
    for path in sorted(directory.glob("*--*.pt")):
        rows.append(summarize_cell(torch.load(path, map_location="cpu", weights_only=False)))
        row = rows[-1]
        print(f"\n{row['setting']} {row['difficulty']}: tokens {row['tokens']:.0f} reward on {row['reward_on']:.3f} "
              f"off {row['reward_off']:.3f} agreement {row['agreement']:.3f} "
              f"{row['seconds_per_batch']:.0f}s/batch KL {({k: round(v, 5) for k, v in row['kl'].items()})}"
              + ("" if signal_resolved(row) else "  SIGNAL UNRESOLVED: relative values undefined"))
        for name, m in row["methods"].items():
            parts = [f"{key} {m[key]:.3f}" + (f"±{m[key + '_se']:.3f}" if key + "_se" in m else "")
                     for key in ("drift", "bias", "cosine", "gain_vs_none") if key in m]
            if "gain_vs_none" in m:
                parts[-1] = f"gain {m['gain_vs_none']:+.3f}±{m['gain_se']:.3f}"
            print(f"  {name:28s} {'  '.join(parts)}  var {m['variance_ratio']:.2f}")
    (directory / "summary.json").write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
