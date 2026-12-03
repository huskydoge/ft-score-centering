"""QueueSwitch-v0: single-server scheduling with switching cost (PROPOSAL.md 5.2).

A synthetic environment defined by this project, not a public benchmark.
Vectorised over n parallel episodes that share the fixed horizon (256).

Per step: (1) service/switch from the chosen action, (2) Bernoulli arrivals
using exactly four pre-drawn uniforms per step, so the external arrival stream
never depends on the actions taken; (3) overflow beyond capacity is dropped.
r_t = -(queue_cost * sum(next_queue_lengths) + drop_cost * dropped + switch_cost * switched)
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

IDLE = 4


@dataclass
class QueueSwitchSpec:
    n_queues: int = 4
    capacity: int = 32
    horizon: int = 256
    hot_prob: float = 0.35
    cold_prob: float = 0.10
    hot_period: int = 64
    queue_cost: float = 0.01
    drop_cost: float = 1.0
    switch_cost: float = 0.02

    @property
    def n_actions(self) -> int:
        return self.n_queues + 1

    @property
    def obs_dim(self) -> int:
        return 3 * self.n_queues + 2


class QueueSwitchVec:
    """n synchronised QueueSwitch episodes. Observations are fully Markov (14 dims)."""

    env_id = "QueueSwitch-v0"
    action_kind = "discrete"
    preprocess_version = "queue_switch_obs_v1"

    def __init__(self, n: int, spec: QueueSwitchSpec | None = None, **kwargs):
        self.spec = spec or QueueSwitchSpec(**kwargs)
        self.n = n
        s = self.spec
        self.horizon = s.horizon
        self.n_actions = s.n_actions
        self.obs_dim = s.obs_dim
        self.raw_obs_dim = s.n_queues + 3  # queue lengths, server, hot, t
        self.active = np.ones(n, dtype=bool)  # fixed horizon: all episodes share length H
        self.q = np.zeros((n, s.n_queues), dtype=np.int64)
        self.server = np.zeros(n, dtype=np.int64)
        self.hot0 = np.zeros(n, dtype=np.int64)
        self.t = 0
        self._u = np.zeros((n, s.horizon, s.n_queues))

    # -- state ---------------------------------------------------------------
    def hot(self) -> np.ndarray:
        return (self.hot0 + self.t // self.spec.hot_period) % self.spec.n_queues

    def raw_obs(self) -> np.ndarray:
        return np.concatenate(
            [self.q, self.server[:, None], self.hot()[:, None], np.full((self.n, 1), self.t)], axis=1
        ).astype(np.float64)

    def obs(self) -> np.ndarray:
        s = self.spec
        o = np.zeros((self.n, s.obs_dim), dtype=np.float32)
        o[:, : s.n_queues] = self.q / s.capacity
        o[np.arange(self.n), s.n_queues + self.server] = 1.0
        o[np.arange(self.n), 2 * s.n_queues + self.hot()] = 1.0
        o[:, 3 * s.n_queues] = (s.hot_period - self.t % s.hot_period) / s.hot_period
        o[:, 3 * s.n_queues + 1] = (s.horizon - self.t) / s.horizon
        return o

    def reset(self, seeds) -> np.ndarray:
        s = self.spec
        assert len(seeds) == self.n
        self.q[:] = 0
        self.t = 0
        self.active[:] = True
        for i, seed in enumerate(seeds):
            rng = np.random.Generator(np.random.PCG64(int(seed)))
            self.hot0[i] = rng.integers(s.n_queues)
            self.server[i] = rng.integers(s.n_queues)
            self._u[i] = rng.random((s.horizon, s.n_queues))  # 4 arrival uniforms per step
        return self.obs()

    def step(self, actions):
        s = self.spec
        a = np.asarray(actions, dtype=np.int64)
        assert a.shape == (self.n,) and self.t < s.horizon
        if np.any((a < 0) | (a >= s.n_actions)):
            raise ValueError("invalid QueueSwitch action")
        idx = np.arange(self.n)
        is_queue = a < s.n_queues
        serve = is_queue & (a == self.server) & (self.q[idx, np.minimum(a, s.n_queues - 1)] > 0)
        switched = is_queue & (a != self.server)
        self.q[idx[serve], a[serve]] -= 1
        self.server = np.where(switched, a, self.server)

        hot = self.hot()
        probs = np.full((self.n, s.n_queues), s.cold_prob)
        probs[idx, hot] = s.hot_prob
        arrivals = (self._u[:, self.t, :] < probs).astype(np.int64)
        newq = self.q + arrivals
        dropped = np.maximum(newq - s.capacity, 0).sum(1)
        self.q = np.minimum(newq, s.capacity)

        reward = -(s.queue_cost * self.q.sum(1) + s.drop_cost * dropped + s.switch_cost * switched)
        self.t += 1
        done = self.t >= s.horizon
        if done:
            self.active[:] = False
        info = {"dropped": dropped, "switched": switched.astype(np.int64), "served": serve.astype(np.int64),
                "queue_total": self.q.sum(1)}
        terminated = np.zeros(self.n, dtype=bool)
        truncated = np.full(self.n, done)
        return self.obs(), reward.astype(np.float64), terminated, truncated, info


# -- deterministic heuristics (PROPOSAL.md 5.2) --------------------------------


def heuristic_round_robin(env: QueueSwitchVec) -> np.ndarray:
    nq = env.spec.n_queues
    out = np.full(env.n, IDLE, dtype=np.int64)
    for i in range(env.n):
        pos = env.server[i]
        if env.q[i, pos] > 0:
            out[i] = pos
            continue
        for k in range(1, nq):
            j = (pos + k) % nq
            if env.q[i, j] > 0:
                out[i] = j
                break
    return out


def heuristic_hysteresis(env: QueueSwitchVec, margin: int = 2) -> np.ndarray:
    out = np.full(env.n, IDLE, dtype=np.int64)
    for i in range(env.n):
        qi = env.q[i]
        pos = env.server[i]
        longest = int(np.argmax(qi))  # ties -> smallest index
        if qi[longest] == 0:
            continue  # all empty -> idle
        if qi[pos] > 0 and qi[longest] <= qi[pos] + margin:
            out[i] = pos
        else:
            out[i] = longest
    return out


def heuristic_random(env: QueueSwitchVec, rng: np.random.Generator) -> np.ndarray:
    return rng.integers(0, env.spec.n_actions, size=env.n)


HEURISTICS = {"round_robin": heuristic_round_robin, "hysteresis": heuristic_hysteresis}
