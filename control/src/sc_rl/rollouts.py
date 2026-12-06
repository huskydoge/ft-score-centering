"""Complete-episode rollouts from frozen behavior snapshots.

The behavior distribution actually used for sampling (after any distortion,
temperature or mask) is recorded per transition, together with the snapshot
version/hash.  The sampler never changes inside an episode batch.
"""

from __future__ import annotations

import collections
import math
from dataclasses import dataclass, field

import numpy as np
import torch

from .estimators import SupportError, categorical_kl
from .policies import frozen_copy, state_hash


@dataclass
class Snapshot:
    version: int           # learner round whose parameters this is
    state: dict            # actor state_dict (CPU tensors)
    hash: str


class SnapshotRing:
    """Holds theta_{k-L..k}; sampler for round k is theta_{max(0, k-L)}."""

    def __init__(self, lag: int):
        self.lag = int(lag)
        self.ring: collections.deque[Snapshot] = collections.deque(maxlen=self.lag + 1)

    def push(self, version: int, actor: torch.nn.Module) -> None:
        state = {k: v.detach().cpu().clone() for k, v in actor.state_dict().items()}
        self.ring.append(Snapshot(version, state, state_hash(actor)))

    def sampler_snapshot(self) -> Snapshot:
        return self.ring[0]

    def state_dict(self) -> dict:
        return {"lag": self.lag, "ring": [(s.version, s.state, s.hash) for s in self.ring]}

    def load_state_dict(self, d: dict) -> None:
        self.lag = d["lag"]
        self.ring = collections.deque((Snapshot(*x) for x in d["ring"]), maxlen=self.lag + 1)


# ----------------------------------------------------------------------------
# Behavior distributions (with controlled distortion)
# ----------------------------------------------------------------------------


@dataclass
class Distortion:
    """Fixed-direction sampler distortion targeting KL(q || p_snapshot).

    categorical: logits + alpha * d, alpha re-calibrated each round by bisection
                 on fixed probe states to the target mean KL.
    gaussian:    mu + alpha * sigma * d with |d| = 1, alpha = sqrt(2 KL): the
                 latent KL(q || p_snapshot) equals the target exactly at every state.
    """

    target_kl: float
    direction: np.ndarray
    alpha: float = 0.0

    def to_dict(self) -> dict:
        return {"target_kl": self.target_kl, "alpha": self.alpha, "direction": self.direction.tolist()}


class BehaviorPolicy:
    """CPU frozen actor snapshot (+ optional distortion) used for sampling."""

    def __init__(self, actor_template: torch.nn.Module, snap: Snapshot, distortion: Distortion | None = None):
        self.actor = frozen_copy(actor_template).cpu()
        self.actor.load_state_dict(snap.state)
        self.version, self.hash = snap.version, snap.hash
        self.kind = self.actor.kind
        self.distortion = distortion

    @torch.no_grad()
    def dist(self, obs: np.ndarray) -> dict:
        x = torch.as_tensor(obs, dtype=torch.float32)
        if self.kind == "categorical":
            logits = self.actor.net(x)
            if self.distortion is not None and self.distortion.alpha != 0.0:
                logits = logits + self.distortion.alpha * torch.as_tensor(self.distortion.direction, dtype=torch.float32)
            return {"logq": torch.log_softmax(logits.double(), -1).numpy()}
        mu, ls = self.actor(x)
        mu = mu.double()
        ls = ls.double()
        if self.distortion is not None and self.distortion.alpha != 0.0:
            d = torch.as_tensor(self.distortion.direction, dtype=torch.float64)
            mu = mu + self.distortion.alpha * ls.exp() * d
        return {"mu_q": mu.numpy(), "log_std_q": ls.numpy()}

    def sample(self, obs: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray, dict]:
        d = self.dist(obs)
        n = obs.shape[0]
        if self.kind == "categorical":
            q = np.exp(d["logq"])
            u = rng.random(n)
            cdf = np.cumsum(q, axis=1)
            a = np.minimum((cdf < u[:, None] * cdf[:, -1:]).sum(1), q.shape[1] - 1)
            # guarantee a positive-probability action (searchsorted on the normalized cdf)
            a = np.where(q[np.arange(n), a] > 0, a, np.argmax(q, 1))
            d["action"] = a
            d["behavior_logp"] = d["logq"][np.arange(n), a]
        else:
            eps = rng.standard_normal(d["mu_q"].shape)
            u = d["mu_q"] + np.exp(d["log_std_q"]) * eps
            d["latent"] = u
            d["behavior_logp"] = -0.5 * (eps**2 + 2 * d["log_std_q"] + math.log(2 * math.pi)).sum(-1)
            scale = self.actor.action_scale.double().numpy()
            bias = self.actor.action_bias.double().numpy()
            d["action"] = scale * np.tanh(u) + bias
        return d["action"], d


def calibrate_categorical_distortion(actor: torch.nn.Module, snap_state: dict, probe_obs: np.ndarray,
                                     direction: np.ndarray, target_kl: float, iters: int = 60) -> float:
    """alpha >= 0 with mean_probe KL(softmax(l + alpha d) || softmax(l)) = target."""
    m = frozen_copy(actor).cpu()
    m.load_state_dict(snap_state)
    with torch.no_grad():
        logits = m.net(torch.as_tensor(probe_obs, dtype=torch.float32)).double()
        logp = torch.log_softmax(logits, -1)
        d = torch.as_tensor(direction, dtype=torch.float64)

        def kl(alpha):
            return float(categorical_kl(torch.log_softmax(logits + alpha * d, -1), logp).mean())

        lo, hi = 0.0, 1.0
        while kl(hi) < target_kl and hi < 1e4:
            hi *= 2.0
        for _ in range(iters):
            mid = 0.5 * (lo + hi)
            if kl(mid) < target_kl:
                lo = mid
            else:
                hi = mid
        alpha = 0.5 * (lo + hi)
        achieved = kl(alpha)
    if abs(achieved - target_kl) > 1e-3 * target_kl:
        raise SupportError(f"distortion target KL {target_kl} unreachable along the fixed direction "
                           f"(achieved {achieved:.3g} at alpha {alpha:.3g})")
    return alpha


# ----------------------------------------------------------------------------
# Episode collection
# ----------------------------------------------------------------------------


@dataclass
class Batch:
    obs: np.ndarray            # [B, H, obs_dim] processed obs (float32)
    raw_obs: np.ndarray        # [B, H, raw_dim]
    next_obs: np.ndarray       # [B, H, obs_dim]
    t: np.ndarray              # [B, H] time index
    action: np.ndarray         # [B, H] int or [B, H, d] env action
    reward: np.ndarray         # [B, H] float64
    terminated: np.ndarray     # [B, H] env terminal
    truncated: np.ndarray      # [B, H] env/time-limit truncation
    objective_terminal: np.ndarray  # [B, H] end of the finite-horizon objective (no bootstrap)
    valid: np.ndarray          # [B, H] step exists (padding False)
    behavior_logp: np.ndarray  # [B, H] behavior log-density of the sampled (latent) action
    episode_id: np.ndarray     # [B]
    episode_seed: np.ndarray   # [B]
    length: np.ndarray         # [B]
    policy_version: int
    snapshot_hash: str
    preprocess_version: str
    distortion: dict | None
    latent: np.ndarray | None = None      # [B, H, d] pre-tanh action
    logq: np.ndarray | None = None        # [B, H, A] full behavior distribution
    behavior_mask: np.ndarray | None = None  # [B, H, A]
    mu_q: np.ndarray | None = None        # [B, H, d]
    log_std_q: np.ndarray | None = None   # [B, H, d]
    temperature: float = 1.0
    extras: dict = field(default_factory=dict)

    @property
    def n_transitions(self) -> int:
        return int(self.valid.sum())

    def save_npz(self, path) -> None:
        arrays = {k: v for k, v in self.__dict__.items() if isinstance(v, np.ndarray)}
        meta = {"policy_version": self.policy_version, "snapshot_hash": self.snapshot_hash,
                "preprocess_version": self.preprocess_version, "distortion": str(self.distortion),
                "temperature": self.temperature}
        np.savez_compressed(path, **arrays, meta=np.array(str(meta)))


def collect_episodes(env, behavior: BehaviorPolicy, seeds, rng: np.random.Generator,
                     episode_ids, record_raw: bool = True) -> Batch:
    """Run len(seeds) complete episodes in lock-step with one frozen behavior policy."""
    B, H = env.n, env.horizon
    assert len(seeds) == B
    obs = env.reset(seeds)
    O = np.zeros((B, H, env.obs_dim), dtype=np.float32)
    NO = np.zeros_like(O)
    R = np.zeros((B, H, env.raw_obs_dim)) if record_raw else np.zeros((B, H, 0))
    rew = np.zeros((B, H))
    term = np.zeros((B, H), dtype=bool)
    trunc = np.zeros((B, H), dtype=bool)
    valid = np.zeros((B, H), dtype=bool)
    blogp = np.zeros((B, H))
    disc = behavior.kind == "categorical"
    if disc:
        A = np.zeros((B, H), dtype=np.int64)
        LQ = np.full((B, H, env.n_actions), -np.inf)
    else:
        A = np.zeros((B, H, env.act_dim))
        U = np.zeros((B, H, env.act_dim))
        MU = np.zeros((B, H, env.act_dim))
        LS = np.zeros((B, H, env.act_dim))
    for t in range(H):
        act = env.active.copy()
        if not act.any():
            break
        if record_raw:
            R[:, t] = env.raw_obs()
        O[:, t] = obs
        a, d = behavior.sample(obs, rng)
        a_env = a.copy()
        nobs, r, te, tr, _ = env.step(a_env)
        valid[act, t] = True
        NO[act, t] = nobs[act]
        rew[act, t] = r[act]
        term[act, t] = te[act]
        trunc[act, t] = tr[act]
        blogp[act, t] = d["behavior_logp"][act]
        if disc:
            A[act, t] = a[act]
            LQ[act, t] = d["logq"][act]
        else:
            A[act, t] = a[act]
            U[act, t] = d["latent"][act]
            MU[act, t] = d["mu_q"][act]
            LS[act, t] = d["log_std_q"][act]
        obs = nobs
    length = valid.sum(1)
    obj_term = np.zeros((B, H), dtype=bool)
    obj_term[np.arange(B), np.maximum(length - 1, 0)] = True
    tt = np.broadcast_to(np.arange(H), (B, H)).copy()
    batch = Batch(obs=O, raw_obs=R, next_obs=NO, t=tt, action=A, reward=rew, terminated=term, truncated=trunc,
                  objective_terminal=obj_term & valid, valid=valid, behavior_logp=blogp,
                  episode_id=np.asarray(episode_ids), episode_seed=np.asarray(seeds), length=length,
                  policy_version=behavior.version, snapshot_hash=behavior.hash,
                  preprocess_version=env.preprocess_version,
                  distortion=behavior.distortion.to_dict() if behavior.distortion else None)
    if disc:
        batch.logq = LQ
        batch.behavior_mask = np.isfinite(LQ)
    else:
        batch.latent, batch.mu_q, batch.log_std_q = U, MU, LS
    return batch


def discounted_returns(reward: np.ndarray, valid: np.ndarray, gamma: float) -> np.ndarray:
    """Finite-horizon MC return-to-go G_t = sum_{u>=t} gamma^{u-t} r_u, no bootstrap at H / termination."""
    B, H = reward.shape
    G = np.zeros((B, H))
    acc = np.zeros(B)
    for t in range(H - 1, -1, -1):
        acc = np.where(valid[:, t], reward[:, t] + gamma * acc, 0.0)
        G[:, t] = acc
    return G


# ----------------------------------------------------------------------------
# Evaluation
# ----------------------------------------------------------------------------


def evaluate(env, behavior: BehaviorPolicy, seeds, rng: np.random.Generator, gamma: float) -> dict:
    """Stochastic-policy evaluation over complete episodes with fixed env seeds."""
    disc_ret, undisc_ret, lengths, success = [], [], [], []
    for start in range(0, len(seeds), env.n):
        chunk = list(seeds[start:start + env.n])
        pad = env.n - len(chunk)
        run_seeds = chunk + [chunk[-1]] * pad
        obs = env.reset(run_seeds)
        G = np.zeros(env.n)
        U = np.zeros(env.n)
        L = np.zeros(env.n, dtype=np.int64)
        S = np.zeros(env.n, dtype=bool)
        for t in range(env.horizon):
            act = env.active.copy()
            if not act.any():
                break
            a, _ = behavior.sample(obs, rng)
            obs, r, te, tr, info = env.step(a)
            G[act] += gamma**t * r[act]
            U[act] += r[act]
            L[act] += 1
            if "success" in info:
                S |= info["success"]
        k = len(chunk)
        disc_ret += G[:k].tolist()
        undisc_ret += U[:k].tolist()
        lengths += L[:k].tolist()
        success += S[:k].tolist()
    return {"disc_return": float(np.mean(disc_ret)), "undisc_return": float(np.mean(undisc_ret)),
            "disc_return_se": float(np.std(disc_ret) / math.sqrt(len(disc_ret))),
            "success_rate": float(np.mean(success)), "mean_length": float(np.mean(lengths)),
            "episodes": len(seeds), "transitions": int(np.sum(lengths)),
            "per_episode_disc": disc_ret}
