"""experiment_plan.yaml loading, schema validation and pilot resolutions."""

from __future__ import annotations

import copy
import math
from pathlib import Path

import yaml

from .utils import read_json, sha256_obj

TRAINERS = {"mc", "ppo", "vtrace"}
WEIGHTS = {"none", "tis", "is"}
PILOT_RESOLVED = "pilot-resolved"
REQUIRED_TOP = ("schema_version", "budget", "resources", "seeds", "defaults", "tasks", "lags", "methods", "pilot",
                "analysis", "phases")
REQUIRED_TASK = ("env_id", "action", "horizon", "gamma", "episodes_per_batch", "nominal_steps", "hidden", "eval")


class ConfigError(ValueError):
    pass


def load_plan(path: str | Path) -> dict:
    plan = yaml.safe_load(Path(path).read_text())
    validate_plan(plan)
    return plan


def validate_plan(plan: dict) -> None:
    for k in REQUIRED_TOP:
        if k not in plan:
            raise ConfigError(f"missing top-level key {k!r}")
    if plan["schema_version"] != 1:
        raise ConfigError("unsupported schema_version")
    for name, t in plan["tasks"].items():
        for k in REQUIRED_TASK:
            if k not in t:
                raise ConfigError(f"task {name}: missing {k!r}")
        if t["action"] not in ("discrete", "continuous"):
            raise ConfigError(f"task {name}: action must be discrete|continuous")
        if not 0 < float(t["gamma"]) <= 1:
            raise ConfigError(f"task {name}: gamma out of range")
    for name, m in plan["methods"].items():
        if m.get("trainer") not in TRAINERS:
            raise ConfigError(f"method {name}: unknown trainer {m.get('trainer')!r}")
        if m["trainer"] == "mc" and m.get("weight") not in WEIGHTS:
            raise ConfigError(f"method {name}: weight must be one of {sorted(WEIGHTS)}")
    seeds = plan["seeds"]
    for pname, phase in plan["phases"].items():
        for blk in phase["blocks"]:
            for t in blk["tasks"]:
                if t not in plan["tasks"]:
                    raise ConfigError(f"{pname}.{blk['name']}: unknown task {t}")
            for m in blk["methods"]:
                if m not in plan["methods"]:
                    raise ConfigError(f"{pname}.{blk['name']}: unknown method {m}")
            if blk["seeds"] not in seeds:
                raise ConfigError(f"{pname}.{blk['name']}: unknown seed set {blk['seeds']}")
            for lag in _as_list(blk["lag"]):
                if not (isinstance(lag, int) or lag in plan["lags"]):
                    raise ConfigError(f"{pname}.{blk['name']}: unknown lag {lag}")
    if set(seeds["pilot"]) & set(seeds["confirm10"]):
        raise ConfigError("pilot seeds overlap confirmatory seeds")


def _as_list(x):
    return list(x) if isinstance(x, (list, tuple)) else [x]


def resolutions_path(configs_dir: str | Path) -> Path:
    return Path(configs_dir) / "pilot_resolutions.json"


def transfer_resolutions_path(configs_dir: str | Path) -> Path:
    return Path(configs_dir) / "pilot_resolutions_transfer.json"


def apply_resolutions(plan: dict, resolutions: dict | None) -> dict:
    """Replace pilot-resolved placeholders. Per-task high lag lives in resolutions['high_lag'][task]."""
    p = copy.deepcopy(plan)
    if resolutions:
        if "learner_device" in resolutions:
            p["resources"]["learner_device"] = resolutions["learner_device"]
        if "high_lag" in resolutions:
            cur = p["lags"]["high"] if isinstance(p["lags"]["high"], dict) else {}
            p["lags"]["high"] = {**cur, **resolutions["high_lag"]}
        if "transfer_task" in resolutions:  # 6x6 or the pre-declared 5x5 fallback
            for blk in p["phases"]["transfer"]["blocks"]:
                blk["tasks"] = [resolutions["transfer_task"]]
        for k, v in resolutions.get("defaults", {}).items():
            p["defaults"][k] = v
        for task, ov in resolutions.get("task_overrides", {}).items():
            p["tasks"][task].setdefault("overrides", {}).update(ov)
    return p


def lag_value(plan: dict, lag, task: str) -> int:
    """Resolve a block lag label (int | 'medium' | 'high') for a task."""
    if isinstance(lag, int):
        return lag
    v = plan["lags"][lag]
    if isinstance(v, dict):
        v = v[task]
    if v == PILOT_RESOLVED or v is None:
        raise ConfigError(f"lag {lag!r} for {task} is not resolved yet (run scripts/pilot.py)")
    return int(v)


def unresolved(plan: dict) -> list[str]:
    out = []
    if plan["resources"]["learner_device"] == PILOT_RESOLVED:
        out.append("resources.learner_device")
    if plan["lags"]["high"] == PILOT_RESOLVED:
        out.append("lags.high")
    return out


def plan_hash(plan: dict) -> str:
    return sha256_obj(plan)


def load_resolved(config_path: str | Path, configs_dir: str | Path = "configs",
                  include_transfer: bool = False) -> tuple[dict, dict, dict | None]:
    """Core resolutions always; the transfer addendum only when asked, so the core plan hash never changes."""
    raw = load_plan(config_path)
    rp = resolutions_path(configs_dir)
    res = read_json(rp) if rp.exists() else None
    plan = apply_resolutions(raw, res)
    tp = transfer_resolutions_path(configs_dir)
    if include_transfer and tp.exists():
        plan = apply_resolutions(plan, read_json(tp))
    return raw, plan, res


def inf_float(x) -> float:
    if isinstance(x, str) and x.lower() in (".inf", "inf"):
        return math.inf
    return float(x)
