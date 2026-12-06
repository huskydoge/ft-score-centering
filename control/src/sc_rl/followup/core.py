"""Shared pieces of the follow-up actor-critic study (FOLLOWUP_PROPOSAL.md sections 4-5).

* SlotEnvs: n in-process Gymnasium envs, each with its OWN episode step counter, so time-to-go
  (H - t) / H is per episode (the old GymBatchEnv used one global t and is only valid in lock-step).
* ObsNormalizer: running mean / variance of raw observations.  Its state is versioned together with the
  actor parameters inside every behaviour Snapshot and is frozen while a batch is collected and while the
  actor loss is computed; new statistics enter only after that batch's updates (next policy version).
* ScaledCritic: independent 2x128 tanh MLP, V(s) = mu0 + sigma0 * v_norm(s); mu0 / sigma0 come from the
  per-run calibration and stay fixed, the network is fitted in normalised coordinates.  Actor rewards and
  advantages are in physical units.
* BehaviorPolicy: float64 NumPy forward of a frozen (actor, normaliser) snapshot.  It records the full
  categorical distribution or the Gaussian parameters actually used, the pre-tanh latent action and its
  latent log-density.  Nothing is recomputed later as an "old log-prob".
* collect_batch: complete episodes from one frozen snapshot.  A free slot starts a new episode only while
  the number of transitions collected so far is below the target; already started episodes always finish.
* evaluate: stochastic (primary) or deterministic (mean / argmax, reference) learner evaluation on fixed
  env seeds.
"""

from __future__ import annotations

import copy
import hashlib
import math
from dataclasses import dataclass, field

import gymnasium as gym
import numpy as np
import torch
from torch import nn

from ..policies import CategoricalActor, TanhGaussianActor, mlp

LOG_2PI = math.log(2.0 * math.pi)


# ----------------------------------------------------------------------------
# Environments
# ----------------------------------------------------------------------------


class SlotEnvs:
    """n independent envs with per-slot episode time; the task horizon H is an objective terminal."""

    def __init__(self, env_id: str, n: int, horizon: int, **make_kwargs):
        self.env_id, self.n, self.H = env_id, int(n), int(horizon)
        # the registered TimeLimit equals H for the follow-up tasks; we pass it explicitly and also enforce H
        self.envs = [gym.make(env_id, disable_env_checker=True, max_episode_steps=self.H, **make_kwargs)
                     for _ in range(self.n)]
        ospace, aspace = self.envs[0].observation_space, self.envs[0].action_space
        self.raw_dim = int(np.prod(ospace.shape))
        self.obs_dim = self.raw_dim + 1
        if isinstance(aspace, gym.spaces.Discrete):
            self.action_kind, self.n_actions = "discrete", int(aspace.n)
        else:
            self.action_kind, self.act_dim = "continuous", int(np.prod(aspace.shape))
            self.action_low = aspace.low.astype(np.float32)
            self.action_high = aspace.high.astype(np.float32)
        self.t = np.zeros(self.n, dtype=np.int64)
        self.raw = np.zeros((self.n, self.raw_dim))
        self.preprocess_version = f"{env_id}_obsnorm_v1_plus_per_episode_time_to_go"

    def reset_slot(self, i: int, seed: int) -> dict:
        o, info = self.envs[i].reset(seed=int(seed))
        self.raw[i] = np.asarray(o, dtype=np.float64).ravel()
        self.t[i] = 0
        return info

    def ttg(self, idx) -> np.ndarray:
        return (self.H - self.t[idx]) / self.H

    def step_slot(self, i: int, action):
        o, r, term, trunc, info = self.envs[i].step(action)
        self.raw[i] = np.asarray(o, dtype=np.float64).ravel()
        self.t[i] += 1
        trunc = bool(trunc) or self.t[i] >= self.H
        return float(r), bool(term), trunc, info


# ----------------------------------------------------------------------------
# Observation normalisation (versioned, frozen per batch)
# ----------------------------------------------------------------------------


class ObsNormalizer:
    def __init__(self, dim: int, clip: float = 10.0, eps: float = 1e-8):
        self.dim, self.clip, self.eps = int(dim), float(clip), float(eps)
        self.mean = np.zeros(self.dim)
        self.var = np.ones(self.dim)
        self.count = 0.0
        self.version = 0

    def state(self) -> dict:
        return {"mean": self.mean.copy(), "var": self.var.copy(), "count": float(self.count),
                "version": int(self.version), "clip": self.clip, "eps": self.eps}

    def load(self, st: dict) -> None:
        self.mean, self.var = np.array(st["mean"], dtype=np.float64), np.array(st["var"], dtype=np.float64)
        self.count, self.version = float(st["count"]), int(st["version"])
        self.clip, self.eps = float(st["clip"]), float(st["eps"])

    def update(self, x: np.ndarray) -> None:
        """Parallel (Chan et al.) merge of the batch moments; bumps the version."""
        x = np.asarray(x, dtype=np.float64).reshape(-1, self.dim)
        n = x.shape[0]
        if n == 0:
            return
        bm, bv = x.mean(0), x.var(0)
        if self.count == 0:
            self.mean, self.var, self.count = bm, bv, float(n)
        else:
            tot = self.count + n
            delta = bm - self.mean
            m2 = self.var * self.count + bv * n + delta**2 * self.count * n / tot
            self.mean = self.mean + delta * n / tot
            self.var, self.count = m2 / tot, tot
        self.version += 1

    @staticmethod
    def apply_state(st: dict, raw: np.ndarray) -> np.ndarray:
        z = (np.asarray(raw, dtype=np.float64) - st["mean"]) / np.sqrt(st["var"] + st["eps"])
        return np.clip(z, -st["clip"], st["clip"])

    def apply(self, raw: np.ndarray) -> np.ndarray:
        return self.apply_state(self.state(), raw)

    @staticmethod
    def hash_state(st: dict) -> str:
        h = hashlib.sha256()
        for k in ("mean", "var"):
            h.update(np.ascontiguousarray(st[k], dtype=np.float64).tobytes())
        h.update(repr((float(st["count"]), int(st["version"]))).encode())
        return h.hexdigest()[:16]


def features(norm_state: dict, raw: np.ndarray, ttg: np.ndarray) -> np.ndarray:
    """[normalised raw obs, time-to-go] (float64); identical for actor, critic and every method."""
    return np.concatenate([ObsNormalizer.apply_state(norm_state, raw), np.asarray(ttg, dtype=np.float64)[..., None]],
                          axis=-1)


# ----------------------------------------------------------------------------
# Networks
# ----------------------------------------------------------------------------


class ScaledCritic(nn.Module):
    """V(s) = mu0 + sigma0 * v_norm(s); mu0 / sigma0 are calibration buffers fixed for the run."""

    def __init__(self, obs_dim: int, hidden: list[int]):
        super().__init__()
        self.net = mlp(obs_dim, hidden, 1, out_gain=1.0)
        self.register_buffer("mu0", torch.zeros((), dtype=torch.float64))
        self.register_buffer("sigma0", torch.ones((), dtype=torch.float64))

    def forward_norm(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.mu0 + self.sigma0 * self.forward_norm(x)

    def to_norm(self, v: torch.Tensor) -> torch.Tensor:
        return (v - self.mu0) / self.sigma0


def build_actor(env: SlotEnvs, task: dict, hidden: list[int], seed: int) -> nn.Module:
    torch.manual_seed(int(seed))
    if env.action_kind == "discrete":
        a = CategoricalActor(env.obs_dim, env.n_actions, list(hidden))
    else:
        a = TanhGaussianActor(env.obs_dim, env.act_dim, list(hidden), task.get("log_std_init", -0.5),
                              tuple(task.get("log_std_range", (-5.0, 2.0))), env.action_low, env.action_high)
    return a.double()


def build_critic(env: SlotEnvs, hidden: list[int], seed: int) -> ScaledCritic:
    torch.manual_seed(int(seed))
    return ScaledCritic(env.obs_dim, list(hidden)).double()


def module_hash(module: nn.Module) -> str:
    h = hashlib.sha256()
    for k, v in sorted(module.state_dict().items()):
        h.update(k.encode())
        h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()[:16]


# ----------------------------------------------------------------------------
# Snapshots and behaviour policies
# ----------------------------------------------------------------------------


@dataclass
class Snapshot:
    version: int
    actor_state: dict
    norm_state: dict
    hash: str


def make_snapshot(version: int, actor: nn.Module, norm: ObsNormalizer) -> Snapshot:
    st = {k: v.detach().cpu().clone() for k, v in actor.state_dict().items()}
    ns = norm.state()
    return Snapshot(int(version), st, ns, f"{module_hash(actor)}:{ObsNormalizer.hash_state(ns)}")


class SnapshotRing:
    """theta_{k-L..k} with their normaliser states; round k samples from version max(0, k - L)."""

    def __init__(self, lag: int):
        self.lag = int(lag)
        self.ring: list[Snapshot] = []

    def push(self, snap: Snapshot) -> None:
        self.ring.append(snap)
        if len(self.ring) > self.lag + 1:
            self.ring.pop(0)

    def sampler(self) -> Snapshot:
        return self.ring[0]

    def state_dict(self) -> dict:
        return {"lag": self.lag, "ring": [(s.version, s.actor_state, s.norm_state, s.hash) for s in self.ring]}

    def load_state_dict(self, d: dict) -> None:
        self.lag = int(d["lag"])
        self.ring = [Snapshot(*x) for x in d["ring"]]


class BehaviorPolicy:
    """Frozen float64 NumPy forward of an (actor, normaliser) snapshot."""

    def __init__(self, actor_template: nn.Module, snap: Snapshot):
        self.snap, self.version, self.hash = snap, snap.version, snap.hash
        self.kind = actor_template.kind
        sd = {k: v.detach().cpu().double().numpy() for k, v in snap.actor_state.items()}
        prefix = "net." if self.kind == "categorical" else "mean_net."
        idx = sorted({int(k.split(".")[1]) for k in sd if k.startswith(prefix) and k.endswith(".weight")})
        self.layers = [(sd[f"{prefix}{i}.weight"], sd[f"{prefix}{i}.bias"]) for i in idx]
        if self.kind == "gaussian":
            lo, hi = actor_template.log_std_min, actor_template.log_std_max
            self.log_std = np.clip(sd["log_std"], lo, hi)
            self.scale = sd["action_scale"]
            self.bias = sd["action_bias"]

    def features(self, raw: np.ndarray, ttg: np.ndarray) -> np.ndarray:
        return features(self.snap.norm_state, raw, ttg)

    def _forward(self, x: np.ndarray) -> np.ndarray:
        h = x
        for j, (W, b) in enumerate(self.layers):
            h = h @ W.T + b
            if j < len(self.layers) - 1:
                h = np.tanh(h)
        return h

    def dist(self, x: np.ndarray) -> dict:
        out = self._forward(x)
        if self.kind == "categorical":
            m = out.max(-1, keepdims=True)
            logq = out - m - np.log(np.exp(out - m).sum(-1, keepdims=True))
            return {"logq": logq}
        return {"mu_q": out, "log_std_q": np.broadcast_to(self.log_std, out.shape).copy()}

    def act(self, x: np.ndarray, rng: np.random.Generator | None, deterministic: bool = False) -> tuple:
        d = self.dist(x)
        n = x.shape[0]
        if self.kind == "categorical":
            logq = d["logq"]
            if deterministic:
                a = logq.argmax(-1)
            else:
                q = np.exp(logq)
                cdf = np.cumsum(q, axis=1)
                u = rng.random(n)
                a = np.minimum((cdf < u[:, None] * cdf[:, -1:]).sum(1), q.shape[1] - 1)
                a = np.where(q[np.arange(n), a] > 0, a, np.argmax(q, 1))
            d["action"] = a
            d["behavior_logp"] = logq[np.arange(n), a]
            return a, d
        mu, ls = d["mu_q"], d["log_std_q"]
        if deterministic:
            u = mu.copy()
            eps = np.zeros_like(mu)
        else:
            eps = rng.standard_normal(mu.shape)
            u = mu + np.exp(ls) * eps
        d["latent"] = u
        d["behavior_logp"] = -0.5 * (eps**2 + 2.0 * ls + LOG_2PI).sum(-1)
        a = self.scale * np.tanh(u) + self.bias
        d["action"] = a
        return a, d


# ----------------------------------------------------------------------------
# Collection
# ----------------------------------------------------------------------------


@dataclass
class EpisodeBatch:
    """Complete episodes, batch-major [E, H] with a valid prefix per row."""

    raw_obs: np.ndarray
    ttg: np.ndarray
    action: np.ndarray
    reward: np.ndarray
    terminated: np.ndarray
    truncated: np.ndarray
    objective_terminal: np.ndarray
    valid: np.ndarray
    behavior_logp: np.ndarray
    length: np.ndarray
    episode_seed: np.ndarray
    episode_id: np.ndarray
    policy_version: int
    snapshot_hash: str
    norm_hash: str
    logq: np.ndarray | None = None
    latent: np.ndarray | None = None
    mu_q: np.ndarray | None = None
    log_std_q: np.ndarray | None = None
    outcomes: list = field(default_factory=list)

    @property
    def n_transitions(self) -> int:
        return int(self.valid.sum())

    def flat(self) -> dict:
        """Valid transitions only (for compact diagnostic dumps)."""
        v = self.valid
        out = {"episode_row": np.nonzero(v)[0], "t": np.nonzero(v)[1], "length": self.length,
               "episode_seed": self.episode_seed, "episode_id": self.episode_id}
        for k in ("raw_obs", "ttg", "action", "reward", "terminated", "truncated", "objective_terminal",
                  "behavior_logp", "logq", "latent", "mu_q", "log_std_q"):
            x = getattr(self, k)
            if x is not None:
                out[k] = x[v]
        return out


def _episode_outcome(env_id: str, ep: dict, final_info: dict, reset_info: dict) -> dict:
    out = {"length": ep["n"], "return": float(np.sum(ep["rew"])), "terminated": ep["term"], "truncated": ep["trunc"]}
    if env_id.startswith("LunarLander"):
        last = ep["rew"][-1] if ep["rew"] else 0.0
        out["landed"] = bool(ep["term"] and last == 100.0)
        out["crashed"] = bool(ep["term"] and last == -100.0)
        out["timeout"] = bool(ep["trunc"] and not ep["term"])
    elif "x_position" in final_info:
        x0 = float(reset_info.get("x_position", 0.0))
        out["x_displacement"] = float(final_info["x_position"]) - x0
        out["survived_full_horizon"] = bool(not ep["term"])
    elif "is_success" in final_info:            # goal-conditioned robotics (FetchReach): success after the last step
        out["success"] = bool(final_info["is_success"])
    return out


def collect_batch(envs: SlotEnvs, behavior: BehaviorPolicy, target: int, seed_source, rng: np.random.Generator,
                  max_slots: int | None = None) -> EpisodeBatch:
    """Complete episodes from one frozen snapshot until >= target transitions (started episodes finish).

    seed_source() -> (env_seed, episode_id) for every launched episode.
    """
    n = envs.n if max_slots is None else min(envs.n, int(max_slots))
    H, disc = envs.H, behavior.kind == "categorical"
    finished: list[dict] = []
    cur: list[dict | None] = [None] * n
    steps = 0

    def start(i):
        s, eid = seed_source()
        info = envs.reset_slot(i, s)
        cur[i] = {"seed": s, "id": eid, "raw": [], "ttg": [], "act": [], "rew": [], "blogp": [], "lq": [], "u": [],
                  "mu": [], "ls": [], "term": False, "trunc": False, "n": 0, "reset_info": info}

    for i in range(n):
        start(i)
    while any(c is not None for c in cur):
        idx = [i for i in range(n) if cur[i] is not None]
        raw = envs.raw[idx].copy()
        tt = envs.ttg(idx)
        x = behavior.features(raw, tt)
        a, d = behavior.act(x, rng)
        for j, i in enumerate(idx):
            ep = cur[i]
            ep["raw"].append(raw[j])
            ep["ttg"].append(tt[j])
            ep["act"].append(a[j])
            ep["blogp"].append(d["behavior_logp"][j])
            if disc:
                ep["lq"].append(d["logq"][j])
            else:
                ep["u"].append(d["latent"][j])
                ep["mu"].append(d["mu_q"][j])
                ep["ls"].append(d["log_std_q"][j])
            r, te, tr, info = envs.step_slot(i, a[j])
            ep["rew"].append(r)
            ep["n"] += 1
            steps += 1
            if te or tr:
                ep["term"], ep["trunc"] = te, (tr and not te)
                ep["final_info"] = info
                finished.append(ep)
                cur[i] = None
                if steps < target:
                    start(i)
    return _to_batch(finished, envs, behavior, disc)


def _to_batch(eps: list[dict], envs: SlotEnvs, behavior: BehaviorPolicy, disc: bool) -> EpisodeBatch:
    E, H = len(eps), envs.H
    L = np.array([e["n"] for e in eps], dtype=np.int64)
    valid = np.arange(H)[None, :] < L[:, None]
    raw = np.zeros((E, H, envs.raw_dim))
    ttg = np.zeros((E, H))
    rew = np.zeros((E, H))
    blogp = np.zeros((E, H))
    term = np.zeros((E, H), dtype=bool)
    trunc = np.zeros((E, H), dtype=bool)
    obj = np.zeros((E, H), dtype=bool)
    if disc:
        act = np.zeros((E, H), dtype=np.int64)
        lq = np.full((E, H, envs.n_actions), -np.inf)
    else:
        act = np.zeros((E, H, envs.act_dim))
        U, MU, LS = (np.zeros((E, H, envs.act_dim)) for _ in range(3))
    outcomes = []
    for k, e in enumerate(eps):
        n = e["n"]
        raw[k, :n] = np.asarray(e["raw"])
        ttg[k, :n] = e["ttg"]
        rew[k, :n] = e["rew"]
        blogp[k, :n] = e["blogp"]
        act[k, :n] = np.asarray(e["act"])
        term[k, n - 1] = e["term"]
        trunc[k, n - 1] = e["trunc"]
        obj[k, n - 1] = True                   # end of the finite-horizon objective: no bootstrap
        if disc:
            lq[k, :n] = np.asarray(e["lq"])
        else:
            U[k, :n], MU[k, :n], LS[k, :n] = np.asarray(e["u"]), np.asarray(e["mu"]), np.asarray(e["ls"])
        outcomes.append(_episode_outcome(envs.env_id, e, e.get("final_info", {}), e["reset_info"]))
    b = EpisodeBatch(raw_obs=raw, ttg=ttg, action=act, reward=rew, terminated=term, truncated=trunc,
                     objective_terminal=obj, valid=valid, behavior_logp=blogp, length=L,
                     episode_seed=np.array([e["seed"] for e in eps], dtype=np.int64),
                     episode_id=np.array([e["id"] for e in eps], dtype=np.int64),
                     policy_version=behavior.version, snapshot_hash=behavior.hash,
                     norm_hash=ObsNormalizer.hash_state(behavior.snap.norm_state), outcomes=outcomes)
    if disc:
        b.logq = lq
    else:
        b.latent, b.mu_q, b.log_std_q = U, MU, LS
    return b


# ----------------------------------------------------------------------------
# Evaluation
# ----------------------------------------------------------------------------


def evaluate(envs: SlotEnvs, policy: BehaviorPolicy, seeds: list[int], rng: np.random.Generator, gamma: float,
             deterministic: bool = False) -> dict:
    """Complete episodes on fixed env seeds; per-episode undiscounted / discounted returns and outcomes."""
    queue = list(seeds)
    n = envs.n
    cur: list[dict | None] = [None] * n
    done: list[dict] = []

    def start(i):
        s = queue.pop(0)
        info = envs.reset_slot(i, s)
        cur[i] = {"seed": s, "rew": [], "disc": 0.0, "n": 0, "term": False, "trunc": False, "reset_info": info}

    for i in range(min(n, len(queue))):
        start(i)
    while any(c is not None for c in cur):
        idx = [i for i in range(n) if cur[i] is not None]
        x = policy.features(envs.raw[idx], envs.ttg(idx))
        a, _ = policy.act(x, rng, deterministic=deterministic)
        for j, i in enumerate(idx):
            ep = cur[i]
            r, te, tr, info = envs.step_slot(i, a[j])
            ep["disc"] += gamma ** ep["n"] * r
            ep["rew"].append(r)
            ep["n"] += 1
            if te or tr:
                ep["term"], ep["trunc"] = te, (tr and not te)
                o = _episode_outcome(envs.env_id, ep, info, ep["reset_info"])
                o["disc_return"], o["seed"] = ep["disc"], ep["seed"]
                done.append(o)
                cur[i] = None
                if queue:
                    start(i)
    done.sort(key=lambda o: seeds.index(o["seed"]))
    U = np.array([o["return"] for o in done])
    D = np.array([o["disc_return"] for o in done])
    L = np.array([o["length"] for o in done])
    res = {"undisc_return": float(U.mean()), "undisc_return_se": float(U.std(ddof=1) / math.sqrt(len(U)))
           if len(U) > 1 else float("nan"), "disc_return": float(D.mean()), "mean_length": float(L.mean()),
           "episodes": len(done), "transitions": int(L.sum()), "deterministic": bool(deterministic),
           "per_episode_undisc": U.tolist(), "per_episode_length": L.tolist()}
    for key in ("landed", "crashed", "timeout", "survived_full_horizon", "success"):
        if key in done[0]:
            res[f"{key}_rate"] = float(np.mean([o[key] for o in done]))
    if "x_displacement" in done[0]:
        res["x_displacement_mean"] = float(np.mean([o["x_displacement"] for o in done]))
    return res


def random_policy_reference(envs: SlotEnvs, seeds: list[int], rng: np.random.Generator, gamma: float) -> dict:
    """Uniform-random actions (discrete: uniform over actions; continuous: uniform in the action box)."""
    queue = list(seeds)
    rets, discs, lens, succ = [], [], [], []
    for s in queue:
        envs.reset_slot(0, s)
        R = Dd = 0.0
        n = 0
        while True:
            if envs.action_kind == "discrete":
                a = int(rng.integers(0, envs.n_actions))
            else:
                a = rng.uniform(envs.action_low, envs.action_high)
            r, te, tr, info = envs.step_slot(0, a)
            R += r
            Dd += gamma**n * r
            n += 1
            if te or tr:
                if "is_success" in info:
                    succ.append(float(info["is_success"]))
                break
        rets.append(R)
        discs.append(Dd)
        lens.append(n)
    return {"undisc_return": float(np.mean(rets)), "disc_return": float(np.mean(discs)),
            "undisc_return_se": float(np.std(rets, ddof=1) / math.sqrt(len(rets))), "episodes": len(rets),
            "transitions": int(np.sum(lens)), "per_episode_undisc": rets} \
        | ({"success_rate": float(np.mean(succ))} if succ else {})


def clone_module(m: nn.Module) -> nn.Module:
    return copy.deepcopy(m)
