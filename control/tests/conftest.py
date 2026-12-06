"""Shared fixtures for the scientific acceptance tests (CPU only; tiny smoke runs under tmp_path)."""

from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]

# Wall-clock / device fields that legitimately differ between otherwise identical runs.
TIMING_KEYS = frozenset({"round_seconds", "wall_seconds", "collect_seconds", "actor_seconds", "critic_seconds",
                         "aux_draw_seconds", "gpu_reserved_seconds", "peak_vram_bytes", "correction_grad_seconds"})


@pytest.fixture(scope="session")
def base_plan() -> dict:
    from sc_rl.config import load_plan

    plan = load_plan(ROOT / "experiment_plan.yaml")
    plan["resources"]["learner_device"] = "cpu"
    return plan


@pytest.fixture
def plan(base_plan) -> dict:
    """Mutable per-test copy; evaluation shrunk so smoke runs stay cheap (schedule semantics unchanged)."""
    p = copy.deepcopy(base_plan)
    for t in p["tasks"].values():
        t["eval"] = {"interval_steps": 10**9, "episodes": 2, "final_episodes": 2}
    return p


@pytest.fixture
def make_trainer():
    """Factory: MCTrainer with a nominal budget of exactly `rounds` complete batches."""
    from sc_rl.harness import RunSpec
    from sc_rl.train_mc import MCTrainer

    def _make(plan, results_dir, task, method, seed=0, lag=0, rounds=1, overrides=None, distortion_kl=None,
              run_id=None):
        t = plan["tasks"][task]
        nominal = rounds * int(t["episodes_per_batch"]) * int(t["horizon"])
        rid = run_id or f"test.{task}.{method}.L{lag}.s{seed}"
        spec = RunSpec(rid, "test", "unit", task, method, seed, lag=lag, distortion_kl=distortion_kl,
                       overrides=dict(overrides or {}), nominal_steps=nominal, device="cpu")
        return MCTrainer(spec, plan, results_dir)

    return _make


def start_manual(trainer) -> None:
    """Prepare a trainer for direct train_round() calls (what BaseTrainer.run does before its loop)."""
    from sc_rl.harness import Resources

    trainer.res = Resources(trainer.run_dir, "cpu")


def manual_round(trainer) -> dict:
    m = trainer.train_round()
    trainer.round += 1
    return m


def flat_params(module: torch.nn.Module) -> torch.Tensor:
    return torch.cat([p.detach().flatten() for p in module.parameters()]).clone()


class StepRecorder:
    """Wraps an optimizer's step() to record the (clipped) gradients actually applied."""

    def __init__(self, trainer):
        self.grads: list[torch.Tensor] = []
        self._params = list(trainer.actor.parameters())
        self._orig = trainer.actor_opt.step
        trainer.actor_opt.step = self

    def __call__(self, *a, **k):
        self.grads.append(torch.cat([p.grad.detach().flatten() for p in self._params]).clone())
        return self._orig(*a, **k)


@pytest.fixture
def record_batches(monkeypatch):
    """Records every Batch returned by collect_episodes inside the MC trainer."""
    from sc_rl import train_mc

    batches = []
    orig = train_mc.collect_episodes

    def wrapper(*a, **k):
        b = orig(*a, **k)
        batches.append(b)
        return b

    monkeypatch.setattr(train_mc, "collect_episodes", wrapper)
    return batches


class EarlyStopEnv:
    """Tiny deterministic discrete env with per-episode early termination (seed -> termination step).

    Episode with seed s terminates (absorbing) after `s % horizon + 1` steps if s is odd, else runs to the
    horizon.  Records every action it actually applies, so tests can check padding produces no actions.
    """

    action_kind = "discrete"
    preprocess_version = "early_stop_v0"

    def __init__(self, n: int, horizon: int, n_actions: int = 3, obs_dim: int = 4):
        self.n, self.horizon, self.n_actions, self.obs_dim = n, horizon, n_actions, obs_dim
        self.raw_obs_dim = 2
        self.active = np.ones(n, dtype=bool)
        self.t = 0
        self.applied: list[list[int]] = [[] for _ in range(n)]

    def term_step(self, seed: int) -> int | None:
        return (seed % self.horizon) + 1 if seed % 2 else None

    def _obs(self):
        o = np.zeros((self.n, self.obs_dim), dtype=np.float32)
        o[:, 0] = self.seeds % 7
        o[:, 1] = self.t
        o[:, -1] = (self.horizon - self.t) / self.horizon
        return o

    def raw_obs(self):
        return np.stack([self.seeds.astype(float), np.full(self.n, float(self.t))], 1)

    def reset(self, seeds):
        self.seeds = np.asarray(seeds, dtype=np.int64)
        self.t = 0
        self.active[:] = True
        self.applied = [[] for _ in range(self.n)]
        return self._obs()

    def step(self, actions):
        reward = np.zeros(self.n)
        term = np.zeros(self.n, dtype=bool)
        trunc = np.zeros(self.n, dtype=bool)
        for i in range(self.n):
            if not self.active[i]:
                continue
            self.applied[i].append(int(actions[i]))
            reward[i] = 1.0 + 0.1 * int(actions[i])
            k = self.term_step(int(self.seeds[i]))
            term[i] = k is not None and self.t + 1 == k
        self.t += 1
        if self.t >= self.horizon:
            trunc[self.active & ~term] = True
        self.active &= ~(term | trunc)
        return self._obs(), reward, term, trunc, {}
