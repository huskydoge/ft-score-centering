"""Follow-up experiment matrix: loading, pilot resolutions, per-run config resolution, code hash."""

from __future__ import annotations

import copy
import hashlib
from dataclasses import asdict, dataclass, field
from pathlib import Path

import yaml

from ..utils import read_json

ROOT = Path(__file__).resolve().parents[3]
MATRIX = ROOT / "configs" / "followup" / "experiment_matrix.yaml"
CONFIGS = ROOT / "configs" / "followup"
RESULTS = ROOT / "results" / "followup"
PILOT_RESOLVED = "pilot-resolved"
TASK_INDEX = {"lunar": 0, "hopper": 1, "swimmer": 2, "frozenlake": 3, "fetch": 4}
TUNING_PHASES = ("pilot_profile", "pilot_lr", "pilot_stress", "fresh_gate", "fl_gate", "smoke", "test")


@dataclass
class FURunSpec:
    run_id: str
    phase: str
    block: str
    task: str
    method: str
    seed: int
    lag: int = 0
    nominal_steps: int | None = None
    overrides: dict = field(default_factory=dict)
    device: str = "cpu"

    def to_dict(self) -> dict:
        return asdict(self)


def make_run_id(block: str, task: str, method: str, seed: int, lag: int, tag: str = "") -> str:
    parts = ["fu", block, task, method, f"L{lag}"] + ([tag] if tag else []) + [f"s{seed}"]
    return ".".join(parts)


def load_matrix(path: str | Path = MATRIX) -> dict:
    m = yaml.safe_load(Path(path).read_text())
    if m.get("schema_version") != 1:
        raise ValueError("unsupported follow-up matrix schema")
    for k in ("budget", "resources", "seeds", "defaults", "tasks", "methods", "frozenlake", "pilot", "analysis"):
        if k not in m:
            raise ValueError(f"matrix missing {k!r}")
    if set(m["seeds"]["pilot"]) & set(m["seeds"]["main10"]):
        raise ValueError("pilot seeds overlap confirmatory seeds")
    return m


def load_resolutions(configs_dir: str | Path = CONFIGS) -> dict:
    p = Path(configs_dir) / "pilot_resolutions.json"
    return read_json(p) if p.exists() else {}


def algo_of(matrix: dict, method: str) -> str:
    return matrix["methods"][method]["algo"]


def resolve_config(matrix: dict, spec: FURunSpec, resolutions: dict | None = None) -> dict:
    """defaults + task + method (+ per-task PPO block) + pilot resolutions + run overrides."""
    resolutions = resolutions or {}
    task = copy.deepcopy(matrix["tasks"][spec.task])
    meth = copy.deepcopy(matrix["methods"][spec.method])
    cfg = copy.deepcopy(matrix["defaults"])
    cfg.pop("actor_lr_candidates", None)
    cfg.update({k: v for k, v in task.items() if k not in ("eval", "fresh_gate")})
    algo = meth["algo"]
    ppo_block = meth.pop(spec.task, None) if algo == "ppo" else None
    for t in ("lunar", "hopper", "swimmer", "fetch"):
        meth.pop(t, None)
    cfg.update(meth)
    if ppo_block:
        cfg.update(ppo_block)
    lr = resolutions.get("actor_lr", {}).get(spec.task, {}).get(algo)
    if lr is not None and algo != "ppo":
        cfg["actor_lr"] = float(lr)
    if "aux_k" in resolutions:
        cfg["aux_k"] = int(resolutions["aux_k"])
    cfg.update(spec.overrides)
    if algo != "ppo" and cfg.get("actor_lr") == PILOT_RESOLVED:
        raise ValueError(f"{spec.run_id}: actor_lr for {spec.task}/{algo} is not resolved (run the lr pilot)")
    nominal = int(spec.nominal_steps or task["nominal_steps"])
    tuning = spec.phase in TUNING_PHASES or spec.block in TUNING_PHASES
    base = int(matrix["seeds"]["eval_env_seed_base"]) + 1_000_000 * TASK_INDEX[spec.task] \
        + (int(matrix["seeds"]["tuning_eval_offset"]) if tuning else 0)
    ev = spec.overrides.get("eval", task["eval"])
    cfg.update({"task": spec.task, "method": spec.method, "algo": algo, "seed": spec.seed, "lag": spec.lag,
                "nominal_steps": nominal, "eval": ev, "tuning_eval_seeds": tuning,
                "eval_env_seeds": [base + i for i in range(int(ev["episodes"]))],
                "final_eval_env_seeds": [base + 10_000 + i for i in range(int(ev["final_episodes"]))],
                "det_eval_env_seeds": [base + 10_000 + i for i in range(int(ev["det_final_episodes"]))],
                "env_slots": int(matrix["resources"]["env_slots"]),
                "eval_slots": int(matrix["resources"]["eval_slots"])})
    if algo == "ppo" and spec.lag != 0:
        raise ValueError("PPO reference is fresh only")
    return cfg


def max_batch_transitions(cfg: dict) -> int:
    """Worst case of the collector: target - 1 steps, then every slot may start a full episode."""
    return int(cfg["batch_target_transitions"]) - 1 + int(cfg["env_slots"]) * int(cfg["horizon"])


FOLLOWUP_CODE = ("followup/core.py", "followup/trainer.py", "followup/config.py", "followup/fl_trainer.py",
                 "followup/frozenlake.py", "estimators.py", "policies.py", "train_vtrace.py", "train_ppo.py",
                 "rollouts.py", "utils.py", "oracles_mdp.py", "harness.py", "diagnostics.py", "followup/fetch_env.py")


def followup_code_hash() -> str:
    pkg = Path(__file__).resolve().parents[1]
    h = hashlib.sha256()
    for rel in FOLLOWUP_CODE:
        f = pkg / rel
        h.update(rel.encode())
        h.update(f.read_bytes() if f.exists() else b"<missing>")
    return h.hexdigest()[:16]
