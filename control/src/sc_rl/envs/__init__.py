"""Environment factory. Every batch env exposes reset(seeds) / step(actions),
obs() (processed, includes time-to-go), raw_obs(), horizon, active."""

from __future__ import annotations


def make_batch_env(task: dict, n: int):
    env_id = task["env_id"]
    if env_id == "QueueSwitch-v0":
        from .queue_switch import QueueSwitchSpec, QueueSwitchVec

        spec = QueueSwitchSpec(horizon=task["horizon"], **task.get("env_kwargs", {}))
        return QueueSwitchVec(n, spec)
    if env_id.startswith("MiniGrid-"):
        from .minigrid_symbolic import MiniGridBatchEnv

        return MiniGridBatchEnv(env_id, n, task["horizon"])
    from .gym_batch import GymBatchEnv

    return GymBatchEnv(env_id, n, task["horizon"])
