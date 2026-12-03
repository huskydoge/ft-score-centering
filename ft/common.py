"""Run plumbing shared by pretraining and RL: configs, atomic checkpoints, metrics and SIGTERM."""

import json
import os
from pathlib import Path
import signal
import time

import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]


def merge(base: dict, update: dict) -> dict:
    merged = dict(base)
    for key, value in update.items():
        merged[key] = merge(merged[key], value) if isinstance(value, dict) and isinstance(merged.get(key), dict) else value
    return merged


def load_yaml(path: Path) -> dict:
    """A YAML config; `base` names a config, relative to this one, that it updates."""
    config = yaml.safe_load(path.read_text())
    if "base" in config:
        config = merge(load_yaml(path.parent / config.pop("base")), config)
    return config


def load_config(path: str, overrides: list[str]) -> dict:
    """A YAML config with dotted `key=value` overrides (values parsed as YAML)."""
    config = load_yaml(Path(path))
    for item in overrides:
        key, value = item.split("=", 1)
        node = config
        *parents, leaf = key.split(".")
        for name in parents:
            node = node.setdefault(name, {})
        node[leaf] = yaml.safe_load(value)
    return config


def setup_device(seed: int) -> torch.device:
    # Exact and parallel likelihoods are compared at the 1e-6 level, which TF32 would blur.
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.manual_seed(seed)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def atomic_save(state: dict, path: Path) -> None:
    temporary = path.with_suffix(".tmp")
    torch.save(state, temporary)
    os.replace(temporary, path)


class Metrics:
    """JSON lines in the run directory, mirrored to W&B when enabled."""

    def __init__(self, directory: Path, config: dict, name: str) -> None:
        self.file = (directory / "metrics.jsonl").open("a")
        self.run = None
        settings = config.get("wandb", {})
        if settings.get("mode", "disabled") != "disabled":
            import wandb
            self.run = wandb.init(project=settings.get("project", "drl703-fbt-rl"), name=name,
                                  group=settings.get("group"), mode=settings["mode"], config=config,
                                  dir=str(directory), id=settings.get("id") or name, resume="allow")

    def log(self, step: int, values: dict) -> None:
        values = {k: float(v) for k, v in values.items()}
        self.file.write(json.dumps({"step": step, "time": time.time(), **values}) + "\n")
        self.file.flush()
        if self.run is not None:
            self.run.log(values, step=step)

    def close(self) -> None:
        self.file.close()
        if self.run is not None:
            self.run.finish()


class Stop:
    """Set on SIGTERM (Slurm preemption), checked at step boundaries."""

    def __init__(self) -> None:
        self.requested = False
        signal.signal(signal.SIGTERM, self._handle)
        signal.signal(signal.SIGUSR1, self._handle)

    def _handle(self, *args) -> None:
        self.requested = True
