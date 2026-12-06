"""In-process batch of Gymnasium envs with explicit per-episode seeds and time-to-go.

The task horizon H is part of the objective: after H steps the episode is an
objective terminal (no bootstrap).  Environment `terminated` / `truncated`
flags are kept separately.  Episodes that terminate early stay inactive until
the batch finishes; inactive slots produce no actor actions.
"""

from __future__ import annotations

import gymnasium as gym
import numpy as np


class GymBatchEnv:
    action_kind = "continuous"

    def __init__(self, env_id: str, n: int, horizon: int, **make_kwargs):
        self.env_id = env_id
        self.n = n
        self.horizon = horizon
        self.envs = [gym.make(env_id, disable_env_checker=True, **make_kwargs) for _ in range(n)]
        space = self.envs[0].observation_space
        self.raw_obs_dim = int(np.prod(space.shape))
        self.obs_dim = self.raw_obs_dim + 1  # + remaining-time fraction
        aspace = self.envs[0].action_space
        if isinstance(aspace, gym.spaces.Discrete):
            self.action_kind = "discrete"
            self.n_actions = int(aspace.n)
        else:
            self.action_kind = "continuous"
            self.act_dim = int(np.prod(aspace.shape))
            self.action_low = aspace.low.astype(np.float32)
            self.action_high = aspace.high.astype(np.float32)
        self.preprocess_version = f"{env_id}_raw_plus_time_to_go_v1"
        self.t = 0
        self._raw = np.zeros((n, self.raw_obs_dim))
        self.active = np.ones(n, dtype=bool)

    def _proc(self) -> np.ndarray:
        ttg = np.full((self.n, 1), (self.horizon - self.t) / self.horizon)
        return np.concatenate([self._raw, ttg], axis=1).astype(np.float32)

    def raw_obs(self) -> np.ndarray:
        return self._raw.copy()

    def obs(self) -> np.ndarray:
        return self._proc()

    def reset(self, seeds) -> np.ndarray:
        self.t = 0
        self.active[:] = True
        for i, (env, seed) in enumerate(zip(self.envs, seeds)):
            o, _ = env.reset(seed=int(seed))
            self._raw[i] = np.asarray(o, dtype=np.float64).ravel()
        return self._proc()

    def step(self, actions):
        n = self.n
        reward = np.zeros(n)
        terminated = np.zeros(n, dtype=bool)
        truncated = np.zeros(n, dtype=bool)
        for i, env in enumerate(self.envs):
            if not self.active[i]:
                continue
            o, r, term, trunc, _ = env.step(actions[i])
            self._raw[i] = np.asarray(o, dtype=np.float64).ravel()
            reward[i] = float(r)
            terminated[i] = bool(term)
            truncated[i] = bool(trunc)
        self.t += 1
        if self.t >= self.horizon:
            truncated[self.active] = True
        self.active &= ~(terminated | truncated)
        return self._proc(), reward, terminated, truncated, {}
