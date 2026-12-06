"""FetchReach-v4 adapter for the follow-up trainers (supplementary task, added 2026-11-02).

* Observation: the goal-conditioned Dict (achieved_goal 3, desired_goal 3, observation 10) is flattened by
  gymnasium's FlattenObservation (sorted keys) into a 16-dim Box; the trainers append time-to-go as for every task.
* Reward, dynamics and horizon are native: sparse -1 / 0 per step (never only at the end), no termination on
  reaching the goal, H = 50.  info["is_success"] passes through and is reported as the success rate.
* Compatibility shim: with mujoco 3.16, gymnasium-robotics 1.4.2's joint helpers assert
  `model.jnt_type[j] in (mjJNT_HINGE, mjJNT_SLIDE)`, which is False for the numpy integer MuJoCo now returns even
  though `==` holds.  The four helpers are re-bound with the same code, comparing as ints; nothing else changes.

Use env_id "sc_rl.followup.fetch_env:FetchReachFlat-v4" (gymnasium imports this module, which registers the id).
"""

from __future__ import annotations

import gymnasium as gym
import mujoco
import numpy as np

_HINGE_SLIDE = (int(mujoco.mjtJoint.mjJNT_HINGE), int(mujoco.mjtJoint.mjJNT_SLIDE))


def _joint(model, name: str, adr) -> tuple[int, int]:
    joint_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
    assert joint_id != -1, f"Joint with name '{name}' is not part of the model!"
    return int(model.jnt_type[joint_id]), int(adr[joint_id])


def _ndim(joint_type: int, free: int, ball: int) -> int:
    if joint_type == int(mujoco.mjtJoint.mjJNT_FREE):
        return free
    if joint_type == int(mujoco.mjtJoint.mjJNT_BALL):
        return ball
    assert joint_type in _HINGE_SLIDE
    return 1


def set_joint_qpos(model, data, name, value):
    joint_type, addr = _joint(model, name, model.jnt_qposadr)
    ndim = _ndim(joint_type, 7, 4)
    value = np.array(value)
    if ndim > 1:
        assert value.shape == (ndim,), f"Value has incorrect shape {name}: {value}"
    data.qpos[addr:addr + ndim] = value


def set_joint_qvel(model, data, name, value):
    joint_type, addr = _joint(model, name, model.jnt_dofadr)
    ndim = _ndim(joint_type, 6, 3)
    value = np.array(value)
    if ndim > 1:
        assert value.shape == (ndim,), f"Value has incorrect shape {name}: {value}"
    data.qvel[addr:addr + ndim] = value


def get_joint_qpos(model, data, name):
    joint_type, addr = _joint(model, name, model.jnt_qposadr)
    return data.qpos[addr:addr + _ndim(joint_type, 7, 4)].copy()


def get_joint_qvel(model, data, name):
    joint_type, addr = _joint(model, name, model.jnt_dofadr)
    return data.qvel[addr:addr + _ndim(joint_type, 6, 4)].copy()   # upstream returns 4 for a ball joint; kept


UPSTREAM = "1.4.2"          # the shim reproduces this version's helpers; any other version must be re-checked


def _patch() -> None:
    import gymnasium_robotics
    from gymnasium_robotics.utils import mujoco_utils

    assert gymnasium_robotics.__version__ == UPSTREAM, f"fetch_env shim written for gymnasium-robotics {UPSTREAM}"
    for f in (set_joint_qpos, set_joint_qvel, get_joint_qpos, get_joint_qvel):
        setattr(mujoco_utils, f.__name__, f)


def make_flat(**kwargs) -> gym.Env:
    """FetchReach-v4's own class and kwargs (reward_type="sparse") without its inner TimeLimit: the only time limit is
    the one gym.make puts around this env, so H comes from the caller (SlotEnvs passes the task horizon)."""
    _patch()
    from gymnasium_robotics.envs.fetch.reach import MujocoFetchReachEnv

    return gym.wrappers.FlattenObservation(MujocoFetchReachEnv(**{"reward_type": "sparse", **kwargs}))


if "FetchReachFlat-v4" not in gym.registry:
    gym.register(id="FetchReachFlat-v4", entry_point="sc_rl.followup.fetch_env:make_flat", max_episode_steps=50)
