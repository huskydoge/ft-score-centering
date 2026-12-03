"""Shared run harness: run spec, evaluation schedule, checkpoint/resume, resources.

Every trainer (matched MC actors, PPO, V-trace) uses this loop so that
evaluation, budgeting, failure states and resume semantics are identical.
"""

from __future__ import annotations

import math
import os
import time
import traceback
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import torch

from .envs import make_batch_env
from .policies import CategoricalActor, Critic, TanhGaussianActor, n_params
from .rollouts import BehaviorPolicy, Snapshot, evaluate
from .utils import (JsonlWriter, make_streams, read_json, rng_state, set_rng_state, sha256_obj,
                    to_jsonable, version_info, write_json)

TRAIN_SEED_MAX = 800_000_000  # training episode seeds are drawn below the gate/eval seed bases
TASK_INDEX = {"queue_switch": 0, "reacher": 1, "minigrid_doorkey": 2, "pendulum": 3, "minigrid_doorkey_5x5": 4}

TERMINAL_STATES = ("complete", "numerical_failure", "error", "budget_censored")
# Phases whose evaluation seeds must stay disjoint from the confirmatory evaluation seeds (PROPOSAL 10.2:
# evaluation seeds are independent and never used for tuning or gating).
TUNING_PHASES = ("pilot", "pilot_transfer", "dev", "smoke")
TUNING_EVAL_OFFSET = 500_000


@dataclass
class RunSpec:
    run_id: str
    phase: str
    block: str
    task: str
    method: str
    seed: int
    lag: int = 0
    distortion_kl: float | None = None
    overrides: dict = field(default_factory=dict)
    nominal_steps: int | None = None   # override task nominal budget (pilot short runs)
    device: str = "cpu"

    def to_dict(self) -> dict:
        return asdict(self)


def make_run_id(phase: str, block: str, task: str, method: str, seed: int, lag: int,
                distortion_kl: float | None = None, tag: str = "") -> str:
    parts = [phase, block, task, method, f"L{lag}"]
    if distortion_kl is not None:
        parts.append(f"D{distortion_kl:g}")
    if tag:
        parts.append(tag)
    parts.append(f"s{seed}")
    return ".".join(parts)


def resolve_run_config(plan: dict, spec: RunSpec) -> dict:
    """Flatten plan defaults + task + method + overrides into the config a run uses."""
    task = dict(plan["tasks"][spec.task])
    method = dict(plan["methods"][spec.method])
    cfg = dict(plan["defaults"])
    if method["trainer"] == "ppo":
        method = {"trainer": "ppo", "native": True, **method.get(spec.task, {})}
    cfg.update(task.get("overrides", {}))  # pilot-resolved task-level settings (e.g. actor_lr)
    cfg.update({k: v for k, v in method.items()})
    cfg.update(spec.overrides)
    nominal = spec.nominal_steps or task["nominal_steps"]
    off = TUNING_EVAL_OFFSET if spec.phase in TUNING_PHASES else 0
    # fixed-horizon tasks: floor(nominal / batch); variable-length tasks stop when a max-cost batch no longer fits
    rounds = (nominal // (task["episodes_per_batch"] * task["horizon"]) if not task.get("variable_length")
              else 10**9)
    cfg.update({
        "task": spec.task, "task_cfg": task, "method": spec.method, "seed": spec.seed, "lag": spec.lag,
        "distortion_kl": spec.distortion_kl, "nominal_steps": nominal, "rounds": rounds,
        "batch_transitions_max": task["episodes_per_batch"] * task["horizon"],
        "auc_endpoint": auc_endpoint(task, nominal),
        "eval_env_seeds": eval_seeds(plan, spec.task, task["eval"]["episodes"], offset=off),
        "final_eval_env_seeds": eval_seeds(plan, spec.task, task["eval"]["final_episodes"], offset=off + 10_000),
    })
    return cfg


def auc_endpoint(task: dict, nominal: int) -> int:
    """Common AUC endpoint every complete run reaches: rounds*B*H for fixed horizons; for variable-length
    tasks the stopping rule (start a batch only if its maximum cost fits) guarantees nominal - B*H."""
    batch = int(task["episodes_per_batch"]) * int(task["horizon"])
    if task.get("variable_length"):
        return int(nominal) - batch
    return (int(nominal) // batch) * batch


def eval_seeds(plan: dict, task: str, n: int, offset: int) -> list[int]:
    base = int(plan["seeds"]["eval_env_seed_base"]) + 1_000_000 * TASK_INDEX[task] + offset
    return [base + i for i in range(n)]


def build_actor(task: dict, env, init_seed: int):
    torch.manual_seed(init_seed)
    if env.action_kind == "discrete":
        return CategoricalActor(env.obs_dim, env.n_actions, list(task["hidden"]))
    return TanhGaussianActor(env.obs_dim, env.act_dim, list(task["hidden"]), task.get("log_std_init", -0.5),
                             tuple(task.get("log_std_range", (-5.0, 2.0))), env.action_low, env.action_high)


def build_critic(task: dict, env, init_seed: int):
    torch.manual_seed(init_seed)
    return Critic(env.obs_dim, list(task["hidden"]))


class Resources:
    """Per-session consumption, persisted every update so crashed work still counts."""

    def __init__(self, run_dir: Path, device: str):
        self.dir = run_dir / "resources"
        self.dir.mkdir(parents=True, exist_ok=True)
        self.session = uuid.uuid4().hex[:12]
        self.device = device
        self.t0 = time.time()
        self.c0 = time.process_time()
        self.train_transitions = 0
        self.eval_transitions = 0
        self.diag_seconds = 0.0
        self.eval_seconds = 0.0
        v = version_info()
        self.code_hash, self.git_commit = v.get("code_hash"), v.get("git_commit")

    def gpu_reserved_seconds(self) -> float:
        return (time.time() - self.t0) if self.device.startswith("cuda") else 0.0

    def peak_vram(self) -> int:
        if self.device.startswith("cuda") and torch.cuda.is_available():
            return int(torch.cuda.max_memory_reserved())
        return 0

    def snapshot(self) -> dict:
        return {"session": self.session, "device": self.device, "start_unix": self.t0,
                "wall_seconds": time.time() - self.t0, "cpu_seconds": time.process_time() - self.c0,
                "gpu_reserved_seconds": self.gpu_reserved_seconds(), "peak_vram_bytes": self.peak_vram(),
                "train_transitions": self.train_transitions, "eval_transitions": self.eval_transitions,
                "eval_seconds": self.eval_seconds, "diag_seconds": self.diag_seconds,
                "host": os.uname().nodename, "pid": os.getpid(), "code_hash": self.code_hash,
                "git_commit": self.git_commit}

    def flush(self) -> None:
        write_json(self.dir / f"session_{self.session}.json", self.snapshot())


def run_resource_totals(run_dir: Path) -> dict:
    tot = {"wall_seconds": 0.0, "cpu_seconds": 0.0, "gpu_reserved_seconds": 0.0, "train_transitions": 0,
           "eval_transitions": 0, "eval_seconds": 0.0, "diag_seconds": 0.0, "peak_vram_bytes": 0, "sessions": 0}
    d = Path(run_dir) / "resources"
    if not d.exists():
        return tot
    for f in sorted(d.glob("session_*.json")):
        s = read_json(f)
        for k in ("wall_seconds", "cpu_seconds", "gpu_reserved_seconds", "train_transitions", "eval_transitions",
                  "eval_seconds", "diag_seconds"):
            tot[k] += s.get(k, 0)
        tot["peak_vram_bytes"] = max(tot["peak_vram_bytes"], s.get("peak_vram_bytes", 0))
        tot["sessions"] += 1
    return tot


class BaseTrainer:
    """Subclasses implement setup_algo(), train_round(), algo_state()/load_algo_state()."""

    trainer_name = "base"

    def __init__(self, spec: RunSpec, plan: dict, results_dir: str | Path, extra_manifest: dict | None = None):
        self.spec = spec
        self.plan = plan
        self.cfg = resolve_run_config(plan, spec)
        self.task = self.cfg["task_cfg"]
        self.gamma = float(self.task["gamma"])
        self.H = int(self.task["horizon"])
        self.B = int(self.task["episodes_per_batch"])
        self.device = torch.device(spec.device)
        self.run_dir = Path(results_dir) / "runs" / spec.run_id
        self.run_dir.mkdir(parents=True, exist_ok=True)
        (self.run_dir / "checkpoints").mkdir(exist_ok=True)
        self.extra_manifest = extra_manifest or {}
        self.res = Resources(self.run_dir, str(self.device))  # wall time counts env/model construction too
        torch.set_num_threads(int(plan["resources"].get("omp_num_threads", 1)))

        self.streams = make_streams(spec.seed)
        init_seed = int(self.streams["init"].integers(0, 2**62))
        critic_seed = int(self.streams["init"].integers(0, 2**62))
        self.env = make_batch_env(self.task, self.B)
        self.eval_env = make_batch_env(self.task, int(self.task["eval"]["episodes"]))
        self.actor = build_actor(self.task, self.env, init_seed).to(self.device)
        self.critic = build_critic(self.task, self.env, critic_seed).to(self.device)
        self.round = 0
        self.env_steps = 0
        self.eval_steps = 0
        self.episodes = 0
        self.next_eval_idx = 1
        self.evals_done = 0
        self.middle_saved = False
        self.setup_algo()

    # -- to be implemented ---------------------------------------------------
    def setup_algo(self) -> None:
        raise NotImplementedError

    def train_round(self) -> dict:
        raise NotImplementedError

    def algo_state(self) -> dict:
        return {}

    def load_algo_state(self, d: dict) -> None:
        pass

    def sampler_for_eval(self) -> BehaviorPolicy | None:
        """Behavior policy that would generate the next batch (None if identical to learner)."""
        return None

    # -- helpers -------------------------------------------------------------
    def next_episode_seeds(self, n: int) -> tuple[list[int], list[int]]:
        seeds = self.streams["env"].integers(0, TRAIN_SEED_MAX, size=n).tolist()
        ids = list(range(self.episodes, self.episodes + n))
        self.episodes += n
        return seeds, ids

    def learner_behavior(self) -> BehaviorPolicy:
        state = {k: v.detach().cpu().clone() for k, v in self.actor.state_dict().items()}
        return BehaviorPolicy(self.actor, Snapshot(self.round, state, "learner"))

    def manifest(self) -> dict:
        actor_p, critic_p = n_params(self.actor), n_params(self.critic)
        m = {"run": self.spec.to_dict(), "trainer": self.trainer_name, "config": self.cfg,
             "config_hash": sha256_obj(self.cfg), "actor_params": actor_p, "critic_params": critic_p,
             "obs_dim": self.env.obs_dim, "preprocess_version": self.env.preprocess_version,
             "versions": version_info(), "rng_streams": "numpy SeedSequence([seed, 0x5C0DE]).spawn(8)"}
        m.update(self.extra_manifest)
        return m

    # -- evaluation ----------------------------------------------------------
    def eval_thresholds(self) -> int:
        return int(self.task["eval"]["interval_steps"])

    def do_eval(self, tag: str, writer: JsonlWriter, final: bool = False) -> None:
        t0 = time.time()
        seeds = self.cfg["final_eval_env_seeds"] if final else self.cfg["eval_env_seeds"]
        rng = self.streams["eval_action"]
        rec = {"run_id": self.spec.run_id, "tag": tag, "learner_round": self.round, "env_steps": self.env_steps}
        res = evaluate(self.eval_env, self.learner_behavior(), seeds, rng, self.gamma)
        rec["learner"] = res
        n_tr = res["transitions"]
        samp = self.sampler_for_eval()
        if samp is not None and not final:
            rs = evaluate(self.eval_env, samp, seeds, rng, self.gamma)
            rec["sampler"] = rs
            rec["sampler_version"] = samp.version
            n_tr += rs["transitions"]
        self.eval_steps += n_tr
        self.res.eval_transitions += n_tr
        self.res.eval_seconds += time.time() - t0
        rec["eval_steps"] = self.eval_steps
        writer.write(rec)

    # -- checkpointing -------------------------------------------------------
    def checkpoint(self, name: str) -> None:
        state = {"round": self.round, "env_steps": self.env_steps, "eval_steps": self.eval_steps,
                 "episodes": self.episodes, "next_eval_idx": self.next_eval_idx, "evals_done": self.evals_done,
                 "middle_saved": self.middle_saved,
                 "actor": self.actor.state_dict(), "critic": self.critic.state_dict(),
                 "rng": rng_state(self.streams), "torch_rng": torch.get_rng_state(),
                 "algo": self.algo_state(), "manifest_hash": sha256_obj(self.manifest_core()),
                 "versions": version_info()}
        path = self.run_dir / "checkpoints" / f"{name}.pt"
        tmp = path.with_suffix(".pt.tmp")
        torch.save(state, tmp)
        os.replace(tmp, path)

    def manifest_core(self) -> dict:
        return {"run": self.spec.to_dict(), "config_hash": sha256_obj(self.cfg)}

    def try_resume(self) -> bool:
        path = self.run_dir / "checkpoints" / "latest.pt"
        if not path.exists():
            return False
        state = torch.load(path, map_location=self.device, weights_only=False)
        if state["manifest_hash"] != sha256_obj(self.manifest_core()):
            raise RuntimeError(f"{self.spec.run_id}: checkpoint config differs from current config; refusing resume")
        old_code = state.get("versions", {}).get("code_hash")
        if old_code != self.res.code_hash:
            raise RuntimeError(f"{self.spec.run_id}: training code changed since the checkpoint ({old_code} -> "
                               f"{self.res.code_hash}); a run must not mix code versions -- archive and restart it")
        self.round, self.env_steps, self.eval_steps = state["round"], state["env_steps"], state["eval_steps"]
        self.episodes, self.next_eval_idx = state["episodes"], state["next_eval_idx"]
        self.evals_done = state["evals_done"]
        self.middle_saved = state["middle_saved"]
        self.actor.load_state_dict(state["actor"])
        self.critic.load_state_dict(state["critic"])
        set_rng_state(self.streams, state["rng"])
        torch.set_rng_state(state["torch_rng"])
        self.load_algo_state(state["algo"])
        return True

    def set_status(self, state: str, **kw) -> None:
        write_json(self.run_dir / "status.json", {"state": state, "round": self.round, "env_steps": self.env_steps,
                                                   "eval_steps": self.eval_steps, "updated_unix": time.time(), **kw})

    # -- main loop -----------------------------------------------------------
    def run(self, stop_after_rounds: int | None = None) -> str:
        """Train to the nominal budget. stop_after_rounds simulates interruption (tests)."""
        status_path = self.run_dir / "status.json"
        if status_path.exists() and read_json(status_path)["state"] in TERMINAL_STATES:
            return read_json(status_path)["state"]
        try:
            resumed = self.try_resume()
        except Exception as e:  # noqa: BLE001 - refusing to resume is an explicit, recorded error
            self.set_status("error", message=repr(e), traceback=traceback.format_exc())
            raise
        rounds_total = int(self.cfg["rounds"])
        metrics_path = self.run_dir / "metrics.jsonl"
        eval_path = self.run_dir / "eval.jsonl"
        if resumed:
            JsonlWriter.truncate_where(metrics_path, lambda r: r["learner_round"] < self.round)
            JsonlWriter.truncate_where(eval_path, lambda r: r["env_steps"] <= self.env_steps
                                       and r["tag"] in ("step0", "interval"))
        else:
            for p in (metrics_path, eval_path):
                if p.exists():
                    p.unlink()
            write_json(self.run_dir / "manifest.json", self.manifest())
        mw, ew = JsonlWriter(metrics_path), JsonlWriter(eval_path)
        self.set_status("running", resumed=resumed, session=self.res.session)
        try:
            if not resumed:
                self.do_eval("step0", ew)
                self.evals_done = 1
                self.checkpoint("initial")
                self.checkpoint("latest")
            ckpt_every = int(self.cfg.get("checkpoint_every_rounds", 25))
            done_this_session = 0
            while self.round < rounds_total and self.can_run_another_batch():
                t_round = time.time()
                m = self.train_round()
                self.round += 1
                m.update({"run_id": self.spec.run_id, "config_hash": sha256_obj(self.cfg), "seed": self.spec.seed,
                          "learner_round": self.round - 1, "env_steps": self.env_steps,
                          "eval_steps": self.eval_steps, "requested_lag": self.spec.lag,
                          "round_seconds": time.time() - t_round,
                          "wall_seconds": self.res.snapshot()["wall_seconds"],
                          "gpu_reserved_seconds": self.res.gpu_reserved_seconds(),
                          "peak_vram_bytes": self.res.peak_vram()})
                mw.write(m)
                check_finite(self.actor, self.critic)
                thr = self.eval_thresholds()
                last = not (self.round < rounds_total and self.can_run_another_batch())
                if self.env_steps >= self.next_eval_idx * thr and not last:
                    self.do_eval("interval", ew)
                    self.evals_done += 1
                    while self.env_steps >= self.next_eval_idx * thr:
                        self.next_eval_idx += 1
                if not self.middle_saved and self.env_steps >= int(self.cfg["nominal_steps"]) // 2:
                    self.checkpoint("middle")
                    self.middle_saved = True
                if self.round % ckpt_every == 0:
                    self.checkpoint("latest")
                self.res.flush()
                done_this_session += 1
                if stop_after_rounds is not None and done_this_session >= stop_after_rounds and self.round < rounds_total:
                    self.checkpoint("latest")
                    self.res.flush()
                    self.set_status("interrupted")
                    return "interrupted"
            self.do_eval("final_batch", ew)
            self.do_eval("final_precision", ew, final=True)
            self.checkpoint("final")
            self.res.flush()
            self.set_status("complete")
            return "complete"
        except FloatingPointError as e:
            self.res.flush()
            self.set_status("numerical_failure", message=str(e))
            return "numerical_failure"
        except Exception as e:  # noqa: BLE001
            self.res.flush()
            self.set_status("error", message=repr(e), traceback=traceback.format_exc())
            raise
        finally:
            mw.close()
            ew.close()

    def can_run_another_batch(self) -> bool:
        """Only start a batch whose maximum cost fits the nominal budget."""
        return self.env_steps + int(self.cfg["batch_transitions_max"]) <= int(self.cfg["nominal_steps"])


def check_finite(*modules) -> None:
    for mod in modules:
        for name, p in mod.named_parameters():
            if not bool(torch.isfinite(p).all()):
                raise FloatingPointError(f"non-finite parameter {name}")


def optimizer_to(opt: torch.optim.Optimizer, device) -> None:
    for st in opt.state.values():
        for k, v in st.items():
            if torch.is_tensor(v):
                st[k] = v.to(device)


__all__ = ["RunSpec", "BaseTrainer", "make_run_id", "resolve_run_config", "run_resource_totals", "to_jsonable"]
