"""Fully observable symbolic MiniGrid observations (optional transfer task).

Encoding (no RGB, no mission text):
  interior cells (outer wall ring dropped; it is constant) x [type one-hot(11), color one-hot(6), state one-hot(3)]
  + agent position one-hot + direction one-hot(4)
  + carried object type one-hot(11) + carried color one-hot(6)   (FullyObsWrapper drops this)
  + remaining-time fraction.
"""

from __future__ import annotations

import gymnasium as gym
import numpy as np

N_TYPES, N_COLORS, N_STATES = 11, 6, 3


class MiniGridBatchEnv:
    action_kind = "discrete"

    def __init__(self, env_id: str, n: int, horizon: int):
        import minigrid  # noqa: F401  (registers envs)
        from minigrid.core.constants import COLOR_TO_IDX, OBJECT_TO_IDX

        self._obj_idx, self._col_idx = OBJECT_TO_IDX, COLOR_TO_IDX
        self.env_id = env_id
        self.n = n
        self.envs = [gym.make(env_id, disable_env_checker=True) for _ in range(n)]
        u = self.envs[0].unwrapped
        self.width, self.height = u.width, u.height
        self.horizon = min(horizon, u.max_steps)
        self.n_actions = int(self.envs[0].action_space.n)
        self.n_cells = (self.width - 2) * (self.height - 2)
        self.obs_dim = self.n_cells * (N_TYPES + N_COLORS + N_STATES) + self.n_cells + 4 + N_TYPES + N_COLORS + 1
        self.raw_obs_dim = self.width * self.height * 3 + 5
        self.preprocess_version = f"{env_id}_symbolic_interior_carry_ttg_v1"
        self.t = 0
        self.active = np.ones(n, dtype=bool)
        self._obs = np.zeros((n, self.obs_dim), dtype=np.float32)
        self._raw = np.zeros((n, self.raw_obs_dim))

    def _encode(self, i: int) -> None:
        u = self.envs[i].unwrapped
        g = u.grid.encode()[1:-1, 1:-1].reshape(-1, 3)  # [cells, (type, color, state)]
        o = np.zeros(self.obs_dim, dtype=np.float32)
        cells = np.arange(self.n_cells)
        k = 0
        blk = np.zeros((self.n_cells, N_TYPES + N_COLORS + N_STATES), dtype=np.float32)
        blk[cells, g[:, 0]] = 1.0
        blk[cells, N_TYPES + g[:, 1]] = 1.0
        blk[cells, N_TYPES + N_COLORS + g[:, 2]] = 1.0
        o[: blk.size] = blk.ravel()
        k = blk.size
        ax, ay = u.agent_pos
        o[k + (ay - 1) * (self.width - 2) + (ax - 1)] = 1.0
        k += self.n_cells
        o[k + int(u.agent_dir)] = 1.0
        k += 4
        if u.carrying is not None:
            o[k + self._obj_idx[u.carrying.type]] = 1.0
            o[k + N_TYPES + self._col_idx[u.carrying.color]] = 1.0
        k += N_TYPES + N_COLORS
        o[k] = (self.horizon - self.t) / self.horizon
        self._obs[i] = o
        full = u.grid.encode().reshape(-1).astype(np.float64)
        carry = [-1.0, -1.0] if u.carrying is None else [self._obj_idx[u.carrying.type], self._col_idx[u.carrying.color]]
        self._raw[i] = np.concatenate([full, [ax, ay, u.agent_dir], carry])

    def obs(self) -> np.ndarray:
        return self._obs.copy()

    def raw_obs(self) -> np.ndarray:
        return self._raw.copy()

    def reset(self, seeds) -> np.ndarray:
        self.t = 0
        self.active[:] = True
        for i, (env, s) in enumerate(zip(self.envs, seeds)):
            env.reset(seed=int(s))
            self._encode(i)
        return self.obs()

    def step(self, actions):
        n = self.n
        reward = np.zeros(n)
        terminated = np.zeros(n, dtype=bool)
        truncated = np.zeros(n, dtype=bool)
        self.t += 1
        for i, env in enumerate(self.envs):
            if not self.active[i]:
                continue
            _, r, term, trunc, _ = env.step(int(actions[i]))
            reward[i], terminated[i], truncated[i] = float(r), bool(term), bool(trunc)
            self._encode(i)
        if self.t >= self.horizon:
            truncated[self.active & ~terminated] = True
        self.active &= ~(terminated | truncated)
        return self.obs(), reward, terminated, truncated, {"success": terminated & (reward > 0)}
