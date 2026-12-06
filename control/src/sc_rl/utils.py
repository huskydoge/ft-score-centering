"""Small shared utilities: RNG streams, hashing, atomic files, JSONL."""

from __future__ import annotations

import hashlib
import json
import math
import os
import platform
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Iterable

import numpy as np

# Independent RNG streams; each gets its own SeedSequence child so that changing
# the consumption of one stream (e.g. aux K) never shifts another (e.g. rollouts).
STREAMS = ("init", "env", "rollout", "aux", "eval", "eval_action", "critic", "distortion")


def make_streams(seed: int) -> dict[str, np.random.Generator]:
    ss = np.random.SeedSequence([int(seed), 0x5C0DE])
    children = ss.spawn(len(STREAMS))
    return {name: np.random.Generator(np.random.PCG64(c)) for name, c in zip(STREAMS, children)}


def rng_state(streams: dict[str, np.random.Generator]) -> dict[str, Any]:
    return {k: g.bit_generator.state for k, g in streams.items()}


def set_rng_state(streams: dict[str, np.random.Generator], state: dict[str, Any]) -> None:
    for k, s in state.items():
        streams[k].bit_generator.state = s


def torch_seed_from(gen: np.random.Generator) -> int:
    return int(gen.integers(0, 2**62))


def canonical_json(obj: Any) -> str:
    return json.dumps(_jsonable(obj), sort_keys=True, separators=(",", ":"))


def sha256_obj(obj: Any) -> str:
    return hashlib.sha256(canonical_json(obj).encode()).hexdigest()


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _jsonable(x: Any) -> Any:
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating, float)):
        v = float(x)
        if math.isnan(v):
            return "nan"
        if math.isinf(v):
            return "inf" if v > 0 else "-inf"
        return v
    if isinstance(x, np.ndarray):
        return _jsonable(x.tolist())
    if isinstance(x, Path):
        return str(x)
    return x


def to_jsonable(x: Any) -> Any:
    return _jsonable(x)


def atomic_write_text(path: str | Path, text: str) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.")
    with os.fdopen(fd, "w") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def write_json(path: str | Path, obj: Any) -> None:
    atomic_write_text(path, json.dumps(_jsonable(obj), indent=2, sort_keys=True) + "\n")


def read_json(path: str | Path) -> Any:
    return json.loads(Path(path).read_text())


class JsonlWriter:
    """Append-only JSONL with explicit flush; truncate_to() supports resume."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._f = open(self.path, "a")

    def write(self, rec: dict) -> None:
        self._f.write(json.dumps(_jsonable(rec)) + "\n")
        self._f.flush()

    def close(self) -> None:
        self._f.close()

    @staticmethod
    def truncate_where(path: str | Path, keep) -> int:
        """Rewrite file keeping only records with keep(rec) True. Returns kept count."""
        path = Path(path)
        if not path.exists():
            return 0
        recs = [r for r in read_jsonl(path) if keep(r)]
        atomic_write_text(path, "".join(json.dumps(r) + "\n" for r in recs))
        return len(recs)


def read_jsonl(path: str | Path) -> list[dict]:
    out = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    out.append(json.loads(line))
                except json.JSONDecodeError:
                    break  # partially written last line after a crash
    return out


def version_info() -> dict[str, str]:
    import torch
    import gymnasium

    info = {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "numpy": np.__version__,
        "gymnasium": gymnasium.__version__,
        "platform": platform.platform(),
    }
    try:
        import mujoco

        info["mujoco"] = mujoco.__version__
    except Exception:  # pragma: no cover
        pass
    try:
        from importlib.metadata import version

        info["gymnasium_robotics"] = version("gymnasium-robotics")
    except Exception:  # pragma: no cover
        pass
    info["code_hash"] = training_code_hash()
    try:
        root = Path(__file__).resolve().parents[2]
        info["git_commit"] = subprocess.run(
            ["git", "-C", str(root), "rev-parse", "HEAD"], capture_output=True, text=True, timeout=5
        ).stdout.strip()
        dirty = subprocess.run(
            ["git", "-C", str(root), "status", "--porcelain", "--", "src", "scripts"],
            capture_output=True, text=True, timeout=5,
        ).stdout.strip()
        info["git_dirty"] = str(bool(dirty))
    except Exception:  # pragma: no cover
        info["git_commit"] = "unknown"
    return info


TRAINING_CODE = ("estimators.py", "policies.py", "rollouts.py", "harness.py", "train_mc.py", "train_ppo.py",
                 "train_vtrace.py", "utils.py", "config.py", "diagnostics.py", "runner.py", "envs/__init__.py",
                 "envs/queue_switch.py", "envs/gym_batch.py", "envs/minigrid_symbolic.py")


def training_code_hash() -> str:
    """sha256 over the modules that determine a training run's behaviour (not analysis/report code)."""
    pkg = Path(__file__).resolve().parent
    h = hashlib.sha256()
    for rel in TRAINING_CODE:
        f = pkg / rel
        h.update(rel.encode())
        h.update(f.read_bytes() if f.exists() else b"<missing>")
    return h.hexdigest()[:16]


def discount_sum(gamma: float, horizon: int) -> float:
    """Z_H = sum_{t<H} gamma^t."""
    if gamma == 1.0:
        return float(horizon)
    return (1.0 - gamma**horizon) / (1.0 - gamma)


def rounds_for_budget(nominal_steps: int, episodes_per_batch: int, horizon: int) -> int:
    """Complete batches that fit in the nominal step budget (floor)."""
    return nominal_steps // (episodes_per_batch * horizon)


def chunked(seq: Iterable, n: int):
    buf = []
    for x in seq:
        buf.append(x)
        if len(buf) == n:
            yield buf
            buf = []
    if buf:
        yield buf
