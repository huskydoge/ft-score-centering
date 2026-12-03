"""Finite-horizon MDP dynamic-programming oracles (PROPOSAL.md 5.1, 6.1, 6.2, 11).

Everything here is exact float64 arithmetic on known tables, plus a vectorized
Monte Carlo simulator used only to confirm the exact expectations and to measure
finite-batch variance.  None of it is an RL training result.

Notation: learner p_theta(a|s[,t]), behavior q, score z = grad_theta log p,
rho = p/q, w = f(rho), m_w(s) = E_q[w z].  With d_t the (undiscounted) state
distribution at step t and Q_t the discounted return-to-go,

    g_*        = sum_t gamma^t sum_s d_t^p(s) sum_a p Q_t^p z      (= grad J(p))
    g_{dq,Qp}  = sum_t gamma^t sum_s d_t^q(s) sum_a p Q_t^p z
    g_{dq,Qq}  = sum_t gamma^t sum_s d_t^q(s) sum_a p Q_t^q z

and a trainer estimator run on q-episodes with MC returns has the exact mean

    E = sum_t gamma^t sum_s d_t^q(s) [ sum_a q (Q_t^q - b_t) w z - [sc] (V_t^q - b_t) m_w ].

All gradients are unnormalized per-episode quantities.  The MC trainer's loss
divides by B * Z_H; compare g / Z_H with it, never report the fixed scaling as
bias (relative norms and cosines here are scale free).
"""

from __future__ import annotations

import gzip
import json
import math
import time
import zlib
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path

import numpy as np
import torch

from .diagnostics import cosine
from .rollouts import discounted_returns
from .utils import discount_sum, to_jsonable, write_json

DTYPE = torch.float64
TINY = 1e-12  # norms below this make relative quantities / angles undefined (NaN), never epsilon-patched
TARGETS = ("g_star", "g_dq_Qp", "g_dq_Qq")
POLICY_KINDS = ("tabular", "linear", "mlp", "linear_t", "mlp_t")
BASELINES = ("none", "global", "vq", "vp", "vq_err")
# baselines that depend only on what q can reach (vp needs the learner's values; vq_err's scale uses the full R table)
LOGGED_BASELINES = ("none", "global", "vq")
TRAINER_ESTIMATORS = ("pg", "sc", "tis", "tis_sc", "is", "is_sc")
ORACLE_ESTIMATORS = ("is_pdis", "occ_is", "occ_is_pdis", "traj_is")


# ----------------------------------------------------------------------------
# MDPs
# ----------------------------------------------------------------------------


@dataclass
class FiniteMDP:
    """Finite-horizon MDP with explicit time-indexed tables.

    P[t, s, a, s'] transition probabilities, R[t, s, a] expected rewards, mu0[s]
    initial distribution, horizon H = P.shape[0] (no bootstrap at H), discount gamma.
    reward_noise is the std of zero-mean Gaussian noise added to *sampled* rewards
    (Monte Carlo only; the DP uses the mean R).
    """

    P: np.ndarray
    R: np.ndarray
    mu0: np.ndarray
    gamma: float
    name: str = "finite_mdp"
    reward_noise: float = 0.0
    info: dict = field(default_factory=dict)

    def __post_init__(self):
        self.P = np.ascontiguousarray(self.P, dtype=np.float64)
        self.R = np.ascontiguousarray(self.R, dtype=np.float64)
        self.mu0 = np.ascontiguousarray(self.mu0, dtype=np.float64)
        if self.P.ndim != 4 or self.P.shape[1] != self.P.shape[3]:
            raise ValueError(f"P must be [H, S, A, S], got {self.P.shape}")
        H, S, A, _ = self.P.shape
        if self.R.shape != (H, S, A) or self.mu0.shape != (S,):
            raise ValueError("R must be [H, S, A] and mu0 [S]")
        if (self.P < 0).any() or np.abs(self.P.sum(-1) - 1.0).max() > 1e-12:
            raise ValueError("P rows must be probability vectors")
        if (self.mu0 < 0).any() or abs(self.mu0.sum() - 1.0) > 1e-12:
            raise ValueError("mu0 must be a probability vector")
        if not 0.0 < float(self.gamma) <= 1.0:
            raise ValueError("gamma must be in (0, 1]")
        self.gamma = float(self.gamma)

    @property
    def H(self) -> int:
        return self.P.shape[0]

    @property
    def S(self) -> int:
        return self.P.shape[1]

    @property
    def A(self) -> int:
        return self.P.shape[2]

    @property
    def disc(self) -> np.ndarray:
        """gamma^t for t < H."""
        return self.gamma ** np.arange(self.H, dtype=np.float64)

    @property
    def Z_H(self) -> float:
        return discount_sum(self.gamma, self.H)

    @cached_property
    def tensors(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return (torch.as_tensor(self.P, dtype=DTYPE), torch.as_tensor(self.R, dtype=DTYPE),
                torch.as_tensor(self.mu0, dtype=DTYPE))

    def with_tables(self, *, P: np.ndarray | None = None, R: np.ndarray | None = None,
                    name: str | None = None) -> "FiniteMDP":
        """Plain FiniteMDP copy with some tables replaced."""
        return FiniteMDP(self.P.copy() if P is None else P, self.R.copy() if R is None else R, self.mu0.copy(),
                         self.gamma, name or self.name, self.reward_noise, dict(self.info))


def _tile(x: np.ndarray, H: int) -> np.ndarray:
    return np.broadcast_to(x, (H,) + x.shape).copy()


class ForkMDP(FiniteMDP):
    """Root state 0: action 0 -> low branch, 1 -> high branch, 2 -> stay at root (small reward).

    Branches are absorbing: inside a branch, transitions are fixed-seed Dirichlet
    draws over that branch's states and rewards are mean_b + spread * U(-1, 1) per
    (s, a), so later rewards depend on in-branch actions.  How often the behavior
    visits the high-value branch is controlled by `fork_behavior(..., high_visit)`.
    With H = 1 only the root reward (0, 0, stay_reward) matters (a bandit).
    """

    LOW, HIGH, STAY = 0, 1, 2

    def __init__(self, n_states: int = 4, horizon: int = 8, gamma: float = 0.99, seed: int = 0, *,
                 high_mean: float = 0.5, low_mean: float = 0.0, spread: float = 0.5, stay_reward: float = 0.1,
                 dirichlet: float = 1.0, reward_noise: float = 0.0):
        if n_states < 3:
            raise ValueError("ForkMDP needs a root and at least one state per branch")
        rng = np.random.default_rng(seed)
        S, A = n_states, 3
        n_low = (S - 1) // 2
        low, high = np.arange(1, 1 + n_low), np.arange(1 + n_low, S)
        P = np.zeros((S, A, S))
        R = np.zeros((S, A))
        P[0, self.LOW, low[0]] = 1.0
        P[0, self.HIGH, high[0]] = 1.0
        P[0, self.STAY, 0] = 1.0
        R[0, self.STAY] = stay_reward
        for states, mean in ((low, low_mean), (high, high_mean)):
            for s in states:
                for a in range(A):
                    P[s, a, states] = rng.dirichlet(np.full(len(states), dirichlet))
                    R[s, a] = mean + spread * rng.uniform(-1.0, 1.0)
        mu0 = np.zeros(S)
        mu0[0] = 1.0
        super().__init__(_tile(P, horizon), _tile(R, horizon), mu0, gamma, f"fork_S{S}", reward_noise,
                         {"kind": "fork", "seed": seed, "root": 0, "low_states": low.tolist(),
                          "high_states": high.tolist(), "high_mean": high_mean, "low_mean": low_mean})
        self.root, self.low_states, self.high_states = 0, low, high


class RandomFiniteMDP(FiniteMDP):
    """Fixed-seed random stationary MDP: P(.|s,a) ~ Dirichlet(dirichlet), R ~ N(0, reward_scale^2), mu0 ~ Dir(1)."""

    def __init__(self, n_states: int = 4, n_actions: int = 3, horizon: int = 8, gamma: float = 0.99, seed: int = 0,
                 *, dirichlet: float = 0.5, reward_scale: float = 1.0, reward_noise: float = 0.0):
        rng = np.random.default_rng(seed)
        S, A = n_states, n_actions
        P = rng.dirichlet(np.full(S, dirichlet), size=(S, A))
        P /= P.sum(-1, keepdims=True)
        R = reward_scale * rng.standard_normal((S, A))
        mu0 = rng.dirichlet(np.ones(S))
        super().__init__(_tile(P, horizon), _tile(R, horizon), mu0 / mu0.sum(), gamma, f"random_S{S}", reward_noise,
                         {"kind": "random", "seed": seed, "dirichlet": dirichlet})


def bandit_mdp(rewards: np.ndarray, context_probs: np.ndarray | None = None, gamma: float = 0.99) -> FiniteMDP:
    """H = 1 MDP equal to a (contextual) bandit: R[0, c, a] = rewards[c, a], contexts ~ context_probs."""
    r = np.atleast_2d(np.asarray(rewards, dtype=np.float64))
    C, A = r.shape
    mu0 = np.full(C, 1.0 / C) if context_probs is None else np.asarray(context_probs, dtype=np.float64)
    P = np.zeros((1, C, A, C))
    P[0, np.arange(C), :, np.arange(C)] = 1.0  # irrelevant at H = 1
    return FiniteMDP(P, r[None], mu0, gamma, f"bandit_C{C}_A{A}", info={"kind": "bandit"})


def build_mdp(kind: str, n_states: int, n_actions: int, horizon: int, gamma: float, seed: int) -> FiniteMDP:
    if kind == "fork":
        if n_actions != 3:
            raise ValueError("ForkMDP has exactly 3 actions")
        return ForkMDP(n_states, horizon, gamma, seed)
    if kind == "random":
        return RandomFiniteMDP(n_states, n_actions, horizon, gamma, seed)
    raise ValueError(f"unknown MDP kind {kind!r}")


# ----------------------------------------------------------------------------
# Policies (flat float64 parameter vector)
# ----------------------------------------------------------------------------


class SoftmaxPolicy:
    """p_theta(a | s[, time-to-go]) over a finite MDP; theta is one flat float64 vector.

    kinds: tabular (logits[s, a]); linear (shared features phi(s) in R^k, k < S, so
    states share parameters); mlp (16-unit tanh MLP on one-hot(s)).  The `_t`
    variants of linear/mlp also take time-to-go (H - t) / H as an input.
    """

    def __init__(self, kind: str, n_states: int, n_actions: int, horizon: int, *, n_features: int | None = None,
                 hidden: int = 16, seed: int = 0, init_scale: float = 1.0):
        if kind not in POLICY_KINDS:
            raise ValueError(f"unknown policy kind {kind!r}")
        self.kind, self.base, self.time_input = kind, kind.removesuffix("_t"), kind.endswith("_t")
        self.S, self.A, self.H = n_states, n_actions, horizon
        S, A, H = n_states, n_actions, horizon
        rng = np.random.default_rng(seed)
        if self.base == "tabular":
            feats = None
            shapes = [("logits", (S, A))]
            init = [init_scale * rng.standard_normal((S, A))]
        elif self.base == "linear":
            k = n_features if n_features is not None else max(1, S // 2)
            if S > 1 and not 1 <= k < S:
                raise ValueError("shared linear features need 1 <= k < n_states")
            feats = rng.standard_normal((S, k))
            d_in = k + int(self.time_input)
            shapes = [("W", (d_in, A)), ("b", (A,))]
            init = [init_scale * rng.standard_normal((d_in, A)) / math.sqrt(d_in),
                    0.5 * init_scale * rng.standard_normal(A)]
        else:
            feats = np.eye(S)
            d_in = S + int(self.time_input)
            shapes = [("W1", (d_in, hidden)), ("b1", (hidden,)), ("W2", (hidden, A)), ("b2", (A,))]
            # one-hot inputs give N(0,1) pre-activations; E[tanh(N(0,1))^2] ~ 0.4 -> logit std ~ init_scale
            init = [rng.standard_normal((d_in, hidden)), np.zeros(hidden),
                    init_scale * rng.standard_normal((hidden, A)) / math.sqrt(0.4 * hidden), np.zeros(A)]
        self.shapes = shapes
        self.n_params = int(sum(np.prod(s) for _, s in shapes))
        self.theta0 = torch.as_tensor(np.concatenate([x.ravel() for x in init]), dtype=DTYPE)
        self.features = feats
        if feats is None:
            self.X = None
        elif self.time_input:
            ttg = (H - np.arange(H, dtype=np.float64)) / H
            X = np.concatenate([np.broadcast_to(feats, (H,) + feats.shape),
                                np.broadcast_to(ttg[:, None, None], (H, S, 1))], -1)
            self.X = torch.as_tensor(X, dtype=DTYPE)
        else:
            self.X = torch.as_tensor(feats, dtype=DTYPE)

    @property
    def stationary(self) -> bool:
        return not self.time_input

    def unpack(self, theta: torch.Tensor) -> dict[str, torch.Tensor]:
        out, i = {}, 0
        for name, shape in self.shapes:
            n = int(np.prod(shape))
            out[name] = theta[i:i + n].reshape(shape)
            i += n
        return out

    def logits(self, theta: torch.Tensor) -> torch.Tensor:
        """[S, A] for stationary kinds, [H, S, A] for time-conditioned kinds."""
        w = self.unpack(theta)
        if self.base == "tabular":
            return w["logits"]
        if self.base == "linear":
            return self.X @ w["W"] + w["b"]
        return torch.tanh(self.X @ w["W1"] + w["b1"]) @ w["W2"] + w["b2"]

    def compact_log_probs(self, theta: torch.Tensor) -> torch.Tensor:
        return torch.log_softmax(self.logits(theta), -1)

    def log_probs(self, theta: torch.Tensor) -> torch.Tensor:
        """[H, S, A] (stationary kinds are broadcast over t)."""
        lp = self.compact_log_probs(theta)
        return lp.expand(self.H, self.S, self.A) if lp.dim() == 2 else lp

    def scores(self, theta: torch.Tensor) -> np.ndarray:
        """z = d log p / d theta: [S, A, D] (stationary) or [H, S, A, D]."""
        return torch.func.jacrev(self.compact_log_probs)(theta.detach().to(DTYPE)).numpy()


# ----------------------------------------------------------------------------
# Differentiable float64 dynamic programming
# ----------------------------------------------------------------------------


@dataclass
class DPTables:
    V: torch.Tensor  # [H+1, S]; V[H] = 0 (no bootstrap at the horizon)
    Q: torch.Tensor  # [H, S, A] discounted return-to-go
    d: torch.Tensor  # [H, S] undiscounted state distribution at step t
    J: torch.Tensor  # scalar sum_s mu0 V_0


def dynamic_programming(mdp: FiniteMDP, pi: torch.Tensor) -> DPTables:
    """V_t, Q_t, d_t and J for a (possibly sub-stochastic) time-indexed policy pi[t, s, a]."""
    P, R, mu0 = mdp.tensors
    H, S = mdp.H, mdp.S
    pi = pi.to(DTYPE)
    V = [None] * (H + 1)
    Q = [None] * H
    V[H] = torch.zeros(S, dtype=DTYPE)
    for t in range(H - 1, -1, -1):
        Q[t] = R[t] + mdp.gamma * P[t] @ V[t + 1]
        V[t] = (pi[t] * Q[t]).sum(-1)
    d = [mu0]
    for t in range(H - 1):
        d.append(torch.einsum("s,sa,sax->x", d[t], pi[t], P[t]))
    return DPTables(torch.stack(V), torch.stack(Q), torch.stack(d), mu0 @ V[0])


def objective(mdp: FiniteMDP, policy: SoftmaxPolicy, theta: torch.Tensor) -> torch.Tensor:
    """J(p_theta) = sum_t gamma^t E_p r_t (differentiable in theta)."""
    return dynamic_programming(mdp, policy.log_probs(theta).exp()).J


def autograd_policy_gradient(mdp: FiniteMDP, policy: SoftmaxPolicy, theta: torch.Tensor) -> np.ndarray:
    th = theta.detach().clone().to(DTYPE).requires_grad_(True)
    (g,) = torch.autograd.grad(objective(mdp, policy, th), th)
    return g.numpy()


def finite_difference_gradient(mdp: FiniteMDP, policy: SoftmaxPolicy, theta: torch.Tensor,
                               coords=None, h: float = 1e-6) -> np.ndarray:
    """Central differences of J on the given coordinates (all by default)."""
    th = theta.detach().clone().to(DTYPE)
    coords = range(th.numel()) if coords is None else coords
    out = []
    with torch.no_grad():
        for i in coords:
            e = torch.zeros_like(th)
            e[i] = h
            out.append(float(objective(mdp, policy, th + e) - objective(mdp, policy, th - e)) / (2.0 * h))
    return np.asarray(out)


# ----------------------------------------------------------------------------
# Frozen (mdp, p, q) pair with exact tables
# ----------------------------------------------------------------------------


@dataclass
class MDPPair:
    """Everything exact about one frozen learner/behavior pair (float64 numpy)."""

    mdp: FiniteMDP
    policy: SoftmaxPolicy
    theta: torch.Tensor
    p: np.ndarray          # [H, S, A]
    q: np.ndarray          # [H, S, A]
    z: np.ndarray          # [S, A, D] or [H, S, A, D]
    Vp: np.ndarray
    Qp: np.ndarray
    dp: np.ndarray
    Jp: float
    Vq: np.ndarray
    Qq: np.ndarray
    dq: np.ndarray
    Jq: float
    Q_pdis: np.ndarray     # E_q[per-decision-IS return | s, a]: Q of p * 1[q > 0] (= Qp under full support)
    d_pdis: np.ndarray     # E_q[prod_{k<t} rho_k ; s_t = s]: occupancy of p * 1[q > 0] (= dp under full support)

    @property
    def disc(self) -> np.ndarray:
        return self.mdp.disc

    @property
    def n_params(self) -> int:
        return self.z.shape[-1]

    @property
    def full_action_support(self) -> bool:
        return bool((self.q > 0).all())


def _as_time_table(x: np.ndarray, H: int) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    return np.broadcast_to(x, (H,) + x.shape).copy() if x.ndim == 2 else x.copy()


def make_pair(mdp: FiniteMDP, policy: SoftmaxPolicy, theta: torch.Tensor, q: np.ndarray) -> MDPPair:
    """Run the exact DP for learner p_theta and behavior q ([S, A] or [H, S, A], zeros allowed)."""
    if (policy.S, policy.A, policy.H) != (mdp.S, mdp.A, mdp.H):
        raise ValueError("policy and MDP shapes differ")
    theta = theta.detach().to(DTYPE)
    q = _as_time_table(q, mdp.H)
    if q.shape != (mdp.H, mdp.S, mdp.A) or (q < 0).any() or np.abs(q.sum(-1) - 1.0).max() > 1e-12:
        raise ValueError("behavior q must be [H, S, A] probability rows")
    with torch.no_grad():
        p_t = policy.log_probs(theta).exp()
        q_t = torch.as_tensor(q, dtype=DTYPE)
        tp, tq = dynamic_programming(mdp, p_t), dynamic_programming(mdp, q_t)
        support = q_t > 0
        tpd = tp if bool(support.all()) else dynamic_programming(mdp, p_t * support)
    n = lambda x: x.detach().numpy().copy()  # noqa: E731
    return MDPPair(mdp, policy, theta, n(p_t), q, policy.scores(theta),
                   n(tp.V), n(tp.Q), n(tp.d), float(tp.J), n(tq.V), n(tq.Q), n(tq.d), float(tq.J),
                   n(tpd.Q), n(tpd.d))


def _contract(z: np.ndarray, K: np.ndarray) -> np.ndarray:
    """sum_{t,s,a} K[t, s, a] z[(t,) s, a, :]."""
    if z.ndim == 3:
        return np.einsum("sa,sad->d", K.sum(0), z)
    return np.einsum("tsa,tsad->d", K, z)


def target_gradient(pair: MDPPair, d: np.ndarray, Q: np.ndarray) -> np.ndarray:
    """T(d, Q) = sum_t gamma^t sum_s d_t(s) sum_a p Q_t z."""
    return _contract(pair.z, pair.disc[:, None, None] * d[:, :, None] * pair.p * Q)


def targets(pair: MDPPair) -> dict[str, np.ndarray]:
    """The three named targets plus the hybrid T(d^p, Q^q) reached by occupancy + action IS with q-returns."""
    return {"g_star": target_gradient(pair, pair.dp, pair.Qp),
            "g_dq_Qp": target_gradient(pair, pair.dq, pair.Qp),
            "g_dq_Qq": target_gradient(pair, pair.dq, pair.Qq),
            "g_dp_Qq": target_gradient(pair, pair.dp, pair.Qq)}


# ----------------------------------------------------------------------------
# Estimators and their exact expectations
# ----------------------------------------------------------------------------


@dataclass(frozen=True)
class Estimator:
    """Per-step update omega_t gamma^t (G_t - b_t(s_t)) (w z - [sc] m_w(s_t)) on q-episodes.

    weight: none | tis (min(rho, cap)) | is (rho).
    state_weight: none | occupancy (oracle d^p_t/d^q_t, not computable from logs) |
                  prefix (prod_{k<t} rho_k, trajectory IS).
    returns: mc (behavior return-to-go, mean Q^q) | pdis (per-decision IS return, mean Q^p under full support).
    """

    name: str
    weight: str = "none"
    sc: bool = False
    cap: float = 2.0
    state_weight: str = "none"
    returns: str = "mc"

    @property
    def uses_oracle(self) -> bool:
        return self.state_weight == "occupancy"


_TRAINER_SPECS = {"pg": ("none", False), "sc": ("none", True), "tis": ("tis", False), "tis_sc": ("tis", True),
                  "is": ("is", False), "is_sc": ("is", True)}
_ORACLE_SPECS = {"is_pdis": dict(weight="is", returns="pdis"),
                 "occ_is": dict(weight="is", state_weight="occupancy"),
                 "occ_is_pdis": dict(weight="is", state_weight="occupancy", returns="pdis"),
                 "traj_is": dict(weight="is", state_weight="prefix", returns="pdis")}


def make_estimator(name: str, cap: float = 2.0) -> Estimator:
    if name in _TRAINER_SPECS:
        w, sc = _TRAINER_SPECS[name]
        return Estimator(name, w, sc, float(cap))
    if name in _ORACLE_SPECS:
        return Estimator(name, cap=float(cap), **_ORACLE_SPECS[name])
    raise ValueError(f"unknown estimator {name!r}")


def action_measure(p: np.ndarray, q: np.ndarray, weight: str, cap: float = 2.0) -> np.ndarray:
    """nu = q * w(rho), exactly 0 where q = 0 (no epsilon): q | min(p, cap q) | p 1[q > 0]."""
    if weight == "none":
        return q.copy()
    if weight == "tis" and not math.isinf(cap):
        return np.minimum(p, cap * q)
    if weight in ("tis", "is"):
        return np.where(q > 0, p, 0.0)
    raise ValueError(f"unknown weight {weight!r}")


def weight_values(rho: np.ndarray, weight: str, cap: float = 2.0) -> np.ndarray:
    if weight == "none":
        return np.ones_like(rho)
    if weight == "tis":
        return np.minimum(rho, cap)
    if weight == "is":
        return rho
    raise ValueError(f"unknown weight {weight!r}")


def state_measure(pair: MDPPair, est: Estimator) -> np.ndarray:
    """E_q[omega_t ; s_t = s] -- the state weighting the estimator actually applies."""
    if est.state_weight == "none":
        return pair.dq
    if est.state_weight == "occupancy":
        return np.where(pair.dq > 0, pair.dp, 0.0)  # ratio undefined where d^q = 0: that mass is dropped, reported
    if est.state_weight == "prefix":
        return pair.d_pdis
    raise ValueError(est.state_weight)


def return_values(pair: MDPPair, est: Estimator) -> np.ndarray:
    """E[return used by the estimator | s_t, a_t]."""
    return pair.Qq if est.returns == "mc" else pair.Q_pdis


def center(pair: MDPPair, weight: str, cap: float = 2.0) -> np.ndarray:
    """m_w[t, s, :] = sum_a q w z."""
    nu = action_measure(pair.p, pair.q, weight, cap)
    if pair.z.ndim == 3:
        return np.einsum("tsa,sad->tsd", nu, pair.z)
    return np.einsum("tsa,tsad->tsd", nu, pair.z)


def expected_gradient(pair: MDPPair, est: Estimator, baseline: np.ndarray, *, D: np.ndarray | None = None,
                      Q: np.ndarray | None = None) -> np.ndarray:
    """Exact per-episode mean of the estimator (ascent direction, unnormalized).

    sum_t gamma^t sum_s D_t(s) sum_a nu [(Q - b) - [sc] (sum_a' q Q - b)] z, nu = q w.
    D and Q default to what the estimator actually sees; overriding them gives
    the counterfactual terms of the bias decomposition.
    """
    D = state_measure(pair, est) if D is None else D
    Q = return_values(pair, est) if Q is None else Q
    nu = action_measure(pair.p, pair.q, est.weight, est.cap)
    if est.sc:
        V = (pair.q * Q).sum(-1)               # E[G | s] under the behavior action
        coef = nu * (Q - V[..., None])         # baseline cancels exactly
    else:
        coef = nu * (Q - baseline[..., None])
    return _contract(pair.z, pair.disc[:, None, None] * D[:, :, None] * coef)


def literal_expected_gradient(pair: MDPPair, est: Estimator, baseline: np.ndarray) -> np.ndarray:
    """The same exact mean written literally, with the baseline actually used (for checks only).

    sum_t gamma^t sum_s D [ sum_a q w (Q - b) z - [sc] (V_Q - b) m_w ],  V_Q = sum_a q Q,  m_w = center(...).
    expected_gradient's SC branch uses the closed form nu (Q - V_Q) in which b cancels algebraically, so baseline
    invariance and PG(b = V^q) == SC can only be tested numerically against this function.
    """
    D, Q = state_measure(pair, est), return_values(pair, est)
    w = pair.disc[:, None] * D
    nu = action_measure(pair.p, pair.q, est.weight, est.cap)
    g = _contract(pair.z, w[:, :, None] * nu * (Q - baseline[..., None]))
    if est.sc:
        V = (pair.q * Q).sum(-1)
        g = g - np.einsum("ts,tsd->d", w * (V - baseline), center(pair, est.weight, est.cap))
    return g


def baseline_drift(pair: MDPPair, weight: str, baseline: np.ndarray, cap: float = 2.0, *,
                   D: np.ndarray | None = None, V: np.ndarray | None = None) -> np.ndarray:
    """sum_t gamma^t sum_s D (V - b) m_w: the term SC removes (E_nonSC - E_SC).

    Defaults D = d^q and V = V^q from the DP (behavior states, MC returns: the trainer family).
    """
    D = pair.dq if D is None else D
    V = pair.Vq[:-1] if V is None else V
    nu = action_measure(pair.p, pair.q, weight, cap)
    return _contract(pair.z, pair.disc[:, None, None] * D[:, :, None] * (V - baseline)[..., None] * nu)


def baseline_table(pair: MDPPair, kind: str, *, error: float = 0.5, seed: int = 0) -> np.ndarray:
    """b_t(s), fixed before any return is sampled: none | global | vq | vp | vq_err.

    global = per-step mean of V^q under d^q (state independent); vq_err = V^q plus a
    fixed-seed N(0, 1) error scaled by error * std(R).
    """
    H, S = pair.mdp.H, pair.mdp.S
    if kind == "none":
        return np.zeros((H, S))
    if kind == "global":
        return np.broadcast_to((pair.dq * pair.Vq[:-1]).sum(-1, keepdims=True), (H, S)).copy()
    if kind == "vq":
        return pair.Vq[:-1].copy()
    if kind == "vp":
        return pair.Vp[:-1].copy()
    if kind == "vq_err":
        scale = float(pair.mdp.R.std()) or 1.0
        return pair.Vq[:-1] + error * scale * np.random.default_rng(seed).standard_normal((H, S))
    raise ValueError(f"unknown baseline {kind!r}")


DECOMP_COMPONENTS = ("action", "occupancy", "return", "drift")


def bias_decomposition(pair: MDPPair, est: Estimator, baseline: np.ndarray,
                       tg: dict[str, np.ndarray] | None = None) -> dict[str, np.ndarray]:
    """E - g_* = action + occupancy + return + drift (exact, residual-preserving).

    D is the estimator's state measure, Q_e the mean of the return it uses, V_Q = sum_a q Q the behavior-action
    mean of a return table, F(D, Q, b) = expected_gradient with those overrides, T(D, Q) = target_gradient:

    drift     = [not sc] sum_t gamma^t sum_s D (V_{Q_e} - b) m_w
                baseline residual x weighted centre, exactly the term SC removes (PROPOSAL 2.3).  Zero for SC
                variants, for b = V^q in the trainer family, and for exact IS with full support (m_rho = 0).
    action    = F(D, Q^p, b') - drift - T(D, Q^p),   b' = b + V_{Q^p} - V_{Q_e}
              = sum_t gamma^t sum_s D [sum_a q w (Q^p - V_{Q^p}) z - sum_a p Q^p z]
                the Q^p counterfactual keeps the baseline residual of the actual run.
    occupancy = T(D, Q^p) - T(d^p, Q^p)
    return    = F(D, Q_e, b) - F(D, Q^p, b')
              = sum_t gamma^t sum_s D sum_a q w [(Q_e - V_{Q_e}) - (Q^p - V_{Q^p})] z

    action, occupancy and return depend on neither b nor SC.  An SC variant and the uncentered estimator with
    the same w share them and differ only in drift, so with b = V^q PG == SC and TIS == TIS SC component by
    component.  (Holding b rather than the residual fixed would move sum d^q (V_{Q^p} - V^q) m_w into action
    and its negative into return.)  The four terms telescope, so closure_error is a rounding check only.
    For the trainer family, E - g_{dq,Qq} = drift + the action formula with Q^p replaced by Q^q.
    """
    tg = targets(pair) if tg is None else tg
    D, Qe = state_measure(pair, est), return_values(pair, est)
    Ve, Vqp = (pair.q * Qe).sum(-1), (pair.q * pair.Qp).sum(-1)
    full = expected_gradient(pair, est, baseline, D=D, Q=Qe)
    drift = np.zeros_like(full) if est.sc else baseline_drift(pair, est.weight, baseline, est.cap, D=D, V=Ve)
    f_qp = expected_gradient(pair, est, baseline + Vqp - Ve, D=D, Q=pair.Qp)
    t_qp = target_gradient(pair, D, pair.Qp)
    out = {"expected": full, "action": f_qp - drift - t_qp, "occupancy": t_qp - tg["g_star"],
           "return": full - f_qp, "drift": drift, "total": full - tg["g_star"]}
    out["closure_error"] = np.abs(sum(out[k] for k in DECOMP_COMPONENTS) - out["total"]).max()
    for k in TARGETS:
        out[f"bias_{k}"] = full - tg[k]
    return out


def support_gaps(pair: MDPPair) -> dict[str, float]:
    """Discounted, Z_H-normalized mass the learner puts where the behavior has no support.

    action_gap_dq: sum gamma^t d^q sum_{a: q=0} p / Z_H (what a trainer's batch support_gap measures)
    action_gap_dp: same under the learner's own occupancy
    state_gap:     sum gamma^t sum_{s: d^q_t(s)=0} d^p_t(s) / Z_H (occupancy ratio undefined there)
    """
    Z, w = pair.mdp.Z_H, pair.disc
    off = np.where(pair.q > 0, 0.0, pair.p).sum(-1)
    return {"action_gap_dq": float((w[:, None] * pair.dq * off).sum() / Z),
            "action_gap_dp": float((w[:, None] * pair.dp * off).sum() / Z),
            "state_gap": float((w[:, None] * np.where(pair.dq > 0, 0.0, pair.dp)).sum() / Z)}


# which exact correction recovers which target (PROPOSAL 6.1); claim None = recovers no named target
CORRECTIONS = (
    ("behavior PG (no correction)", "pg", None, None),
    ("action IS", "is", None, "g_dq_Qq"),
    ("action IS + oracle Q^p", "is", "Qp", "g_dq_Qp"),
    ("action IS + per-decision IS returns", "is_pdis", None, "g_dq_Qp"),
    ("occupancy + action IS", "occ_is", None, "g_dp_Qq"),
    ("occupancy + action IS + oracle Q^p", "occ_is", "Qp", "g_star"),
    ("occupancy + action IS + per-decision IS returns", "occ_is_pdis", None, "g_star"),
    ("trajectory PDIS (prefix IS x action IS x PDIS returns)", "traj_is", None, "g_star"),
    ("occupancy + oracle Q^p, no action IS", "occ_pg", "Qp", None),
)


def oracle_corrections(pair: MDPPair, tg: dict[str, np.ndarray] | None = None) -> list[dict]:
    """Exact expectation of each correction vs every target (baseline none).

    With full state/action support every claim holds to float64 precision; with
    gaps the claims fail and the gap mass is reported (nothing is epsilon-patched).
    """
    tg = targets(pair) if tg is None else tg
    gaps = support_gaps(pair)
    b0 = np.zeros((pair.mdp.H, pair.mdp.S))
    out = []
    for label, name, q_override, claim in CORRECTIONS:
        est = Estimator("occ_pg", state_weight="occupancy") if name == "occ_pg" else make_estimator(name)
        g = expected_gradient(pair, est, b0, Q=pair.Qp if q_override == "Qp" else None)
        errs = {k: float(np.abs(g - v).max()) for k, v in tg.items()}
        out.append({"correction": label, "estimator": name, "q_override": q_override, "claimed_target": claim,
                    "claimed_error": errs[claim] if claim else None, "errors": errs,
                    "logged_data_only": not est.uses_oracle and q_override is None,
                    "full_support": all(v == 0.0 for v in gaps.values())})
    return out


# ----------------------------------------------------------------------------
# KL-controlled and fork behaviors
# ----------------------------------------------------------------------------


def _log_softmax(x: np.ndarray) -> np.ndarray:
    m = x.max(-1, keepdims=True)
    return x - m - np.log(np.exp(x - m).sum(-1, keepdims=True))


def kl_rows(q: np.ndarray, p: np.ndarray) -> np.ndarray:
    """KL(q || p) per row, summing where q > 0 (inf if p = 0 there)."""
    with np.errstate(divide="ignore", invalid="ignore"):
        terms = np.where(q > 0, q * (np.log(q) - np.log(p)), 0.0)
    return terms.sum(-1)


def kl_direction(n_states: int, n_actions: int, seed: int) -> np.ndarray:
    """Fixed per-state logit perturbation direction (rows zero-mean, unit norm)."""
    d = np.random.default_rng(seed).standard_normal((n_states, n_actions))
    d -= d.mean(-1, keepdims=True)
    return d / np.linalg.norm(d, axis=-1, keepdims=True)


def kl_controlled_behavior(logits_p: np.ndarray, target_kl: float, direction: np.ndarray, *,
                           max_iter: int = 200) -> tuple[np.ndarray, float, float]:
    """q = softmax(logits_p + alpha d) with alpha >= 0 bisected to mean-over-rows KL(q || p) = target.

    logits_p is [S, A] or [H, S, A] (rows = states, or (t, s) for time-conditioned p).
    Returns (q, alpha, realized mean KL).  KL is increasing in alpha >= 0.
    """
    logits_p = np.asarray(logits_p, dtype=np.float64)
    logp = _log_softmax(logits_p)

    def q_of(alpha):
        return np.exp(_log_softmax(logits_p + alpha * direction))

    def kl(alpha):
        return float(kl_rows(q_of(alpha), np.exp(logp)).mean())

    if target_kl <= 0.0:
        return q_of(0.0), 0.0, 0.0
    lo, hi = 0.0, 1.0
    while kl(hi) < target_kl:
        hi *= 2.0
        if hi > 1e8:
            raise ValueError(f"target KL {target_kl} unreachable along this direction")
    for _ in range(max_iter):
        mid = 0.5 * (lo + hi)
        if kl(mid) < target_kl:
            lo = mid
        else:
            hi = mid
        if hi - lo <= 1e-15 * hi:
            break
    alpha = 0.5 * (lo + hi)
    return q_of(alpha), alpha, kl(alpha)


def fork_behavior(mdp: ForkMDP, p: np.ndarray, high_visit: float) -> np.ndarray:
    """q = p except at the root, where q(high) = high_visit and the rest keeps p's proportions.

    high_visit = 0 gives exact zero support on the high branch (support failure).
    """
    q = np.array(p, dtype=np.float64, copy=True)
    others = [a for a in range(mdp.A) if a != ForkMDP.HIGH]
    rest = q[:, mdp.root, others]
    q[:, mdp.root, others] = (1.0 - high_visit) * rest / rest.sum(-1, keepdims=True)
    q[:, mdp.root, ForkMDP.HIGH] = high_visit
    return q


def mean_kl_under(pair: MDPPair, d: np.ndarray) -> float:
    """(1/H) sum_t sum_s d_t(s) KL(q||p)(t, s): the expected batch-mean KL a trainer would log."""
    return float((d * kl_rows(pair.q, pair.p)).sum() / pair.mdp.H)


# ----------------------------------------------------------------------------
# Monte Carlo episodes (vectorized numpy, explicit RNG)
# ----------------------------------------------------------------------------


def _sample_rows(probs: np.ndarray, u: np.ndarray) -> np.ndarray:
    """Inverse-CDF row sampling; zero-probability entries are never selected."""
    cdf = np.cumsum(probs, axis=1)
    idx = np.minimum((cdf <= (u * cdf[:, -1])[:, None]).sum(1), probs.shape[1] - 1)
    if not (probs[np.arange(len(idx)), idx] > 0).all():
        raise RuntimeError("sampler selected a zero-probability entry")
    return idx


def simulate_episodes(mdp: FiniteMDP, q: np.ndarray, n_episodes: int, rng: np.random.Generator) -> dict:
    """n complete H-step episodes under behavior q: states, actions, rewards [n, H]."""
    H, S = mdp.H, mdp.S
    q = _as_time_table(q, H)
    M = int(n_episodes)
    states = np.empty((M, H), dtype=np.int64)
    actions = np.empty((M, H), dtype=np.int64)
    rewards = np.empty((M, H))
    s = _sample_rows(np.broadcast_to(mdp.mu0, (M, S)), rng.random(M))
    for t in range(H):
        a = _sample_rows(q[t, s], rng.random(M))
        r = mdp.R[t, s, a]
        if mdp.reward_noise > 0:
            r = r + mdp.reward_noise * rng.standard_normal(M)
        states[:, t], actions[:, t], rewards[:, t] = s, a, r
        if t + 1 < H:
            s = _sample_rows(mdp.P[t, s, a], rng.random(M))
    return {"states": states, "actions": actions, "rewards": rewards}


def mc_gradient_samples(pair: MDPPair, estimators: list[Estimator], baselines: dict[str, np.ndarray],
                        batch_size: int, n_batches: int, rng: np.random.Generator,
                        logs: dict | None = None, diag: dict | None = None) -> dict[str, np.ndarray]:
    """Per-batch estimates (mean over batch_size episodes) of every estimator x baseline: [n_batches, D].

    All estimators share the same simulated episodes (strictly paired comparison).
    If `diag` is a dict it receives per-step weight diagnostics (max weight, ESS fraction):
    occupancy / prefix weights can be heavy tailed, making MC standard errors unreliable.
    """
    mdp, H, S, A = pair.mdp, pair.mdp.H, pair.mdp.S, pair.mdp.A
    B, nb = int(batch_size), int(n_batches)
    logs = simulate_episodes(mdp, pair.q, B * nb, rng) if logs is None else logs
    st, ac, rw = logs["states"], logs["actions"], logs["rewards"]
    tt = np.broadcast_to(np.arange(H), st.shape)
    rho = pair.p[tt, st, ac] / pair.q[tt, st, ac]
    G = discounted_returns(rw, np.ones_like(rw, dtype=bool), mdp.gamma)
    G_pd = np.empty_like(rw)
    G_pd[:, -1] = rw[:, -1]
    for t in range(H - 2, -1, -1):
        G_pd[:, t] = rw[:, t] + mdp.gamma * rho[:, t + 1] * G_pd[:, t + 1]
    omegas = {"none": np.ones_like(rho),
              "occupancy": pair.dp[tt, st] / pair.dq[tt, st],
              "prefix": np.concatenate([np.ones((len(rho), 1)), np.cumprod(rho, 1)[:, :-1]], 1)}
    if diag is not None:
        diag["max_rho"] = float(rho.max())
        for k in ("occupancy", "prefix"):
            om = omegas[k]
            diag[f"max_omega_{k}"] = float(om.max())
            diag[f"ess_frac_{k}"] = float(om.sum() ** 2 / (om.size * (om**2).sum()))
    bid = np.repeat(np.arange(nb), B)[:, None]
    idx_tsa = (bid * H * S * A + (tt * S + st) * A + ac).ravel()
    idx_ts = (bid * H * S + tt * S + st).ravel()
    D = pair.n_params
    zf = pair.z.reshape(-1, D)
    out = {}
    for est in estimators:
        w = weight_values(rho, est.weight, est.cap)
        ret = G if est.returns == "mc" else G_pd
        m_w = center(pair, est.weight, est.cap).reshape(H * S, D) if est.sc else None
        for bname, b in baselines.items():
            coef = omegas[est.state_weight] * pair.disc[None, :] * (ret - b[tt, st])
            K = np.bincount(idx_tsa, weights=(coef * w).ravel(), minlength=nb * H * S * A).reshape(nb, H, S * A)
            g = (K.sum(1) if pair.z.ndim == 3 else K.reshape(nb, H * S * A)) @ zf
            if est.sc:
                Kc = np.bincount(idx_ts, weights=coef.ravel(), minlength=nb * H * S).reshape(nb, H * S)
                g = g - Kc @ m_w
            out[f"{est.name}|{bname}"] = g / B
    return out


def mc_summary(pair: MDPPair, samples: dict[str, np.ndarray], estimators: list[Estimator],
               baselines: dict[str, np.ndarray], tg: dict[str, np.ndarray] | None = None) -> list[dict]:
    """Finite-batch variance / MSE vs each target and agreement of the MC mean with the exact mean."""
    tg = targets(pair) if tg is None else tg
    by_name = {e.name: e for e in estimators}
    rows = []
    for key, X in samples.items():
        name, bname = key.split("|")
        exact = expected_gradient(pair, by_name[name], baselines[bname])
        n = X.shape[0]
        mean = X.mean(0)
        se = X.std(0, ddof=1) / math.sqrt(n)
        dev = np.abs(mean - exact)
        pos = se > 0
        zmax = float((dev[pos] / se[pos]).max()) if pos.any() else 0.0
        zero_se_dev = float(dev[~pos].max()) if (~pos).any() else 0.0
        var = float(((X - mean) ** 2).sum(1).sum() / (n - 1))
        row = {"estimator": name, "baseline": bname, "n_batches": n, "max_abs_z": zmax,
               "zero_se_max_dev": zero_se_dev, "variance": var, "exact_norm": float(np.linalg.norm(exact))}
        for k in TARGETS:
            bias = float(np.linalg.norm(exact - tg[k]))
            row[f"bias_{k}"] = bias
            row[f"mse_{k}"] = bias**2 + var
            row[f"mse_mc_{k}"] = float(((X - tg[k]) ** 2).sum(1).mean())
            row[f"cos_{k}"] = cosine(exact, tg[k], TINY)
        rows.append(row)
    return rows


# ----------------------------------------------------------------------------
# Support failure
# ----------------------------------------------------------------------------


def support_failure_pair(n_states: int = 4, horizon: int = 8, gamma: float = 0.99, seed: int = 0,
                         policy_kind: str = "tabular", reward_shift: float = -1.0,
                         n_check_episodes: int = 2000) -> dict:
    """Two ForkMDPs identical on everything q can reach; they differ only in high-branch rewards.

    q never takes the root action leading to the high branch.  Logged-data
    distributions (and every logged-data estimator's expectation) coincide, while
    the true gradients differ: logs cannot identify the missing part.
    """
    m_a = ForkMDP(n_states, horizon, gamma, seed)
    R_b = m_a.R.copy()
    R_b[:, m_a.high_states, :] += reward_shift
    m_b = m_a.with_tables(R=R_b, name=m_a.name + "_shifted")
    policy = SoftmaxPolicy(policy_kind, n_states, 3, horizon, seed=seed + 1)
    theta = policy.theta0
    with torch.no_grad():
        p = policy.log_probs(theta).exp().numpy()
    q = fork_behavior(m_a, p, 0.0)
    pa, pb = make_pair(m_a, policy, theta, q), make_pair(m_b, policy, theta, q)

    reach = (pa.dq[:, :, None] * q) > 0  # (t, s, a) the behavior can reach
    dP = np.abs(m_a.P - m_b.P).max(-1)
    dR = np.abs(m_a.R - m_b.R)
    logs_a = simulate_episodes(m_a, q, n_check_episodes, np.random.default_rng(seed + 7))
    logs_b = simulate_episodes(m_b, q, n_check_episodes, np.random.default_rng(seed + 7))
    logs_identical = all(np.array_equal(logs_a[k], logs_b[k]) for k in logs_a)

    tga, tgb = targets(pa), targets(pb)
    est_rows = {}
    for name in TRAINER_ESTIMATORS + ("is_pdis", "traj_is"):
        est = make_estimator(name)
        for bname in LOGGED_BASELINES:
            ea = expected_gradient(pa, est, baseline_table(pa, bname))
            eb = expected_gradient(pb, est, baseline_table(pb, bname))
            est_rows[f"{name}|{bname}"] = {"max_abs_diff_between_mdps": float(np.abs(ea - eb).max()),
                                          "norm": float(np.linalg.norm(ea)),
                                          "bias_vs_g_star_a": float(np.linalg.norm(ea - tga["g_star"])),
                                          "bias_vs_g_star_b": float(np.linalg.norm(eb - tgb["g_star"]))}
    occ_a = {r["correction"]: r for r in oracle_corrections(pa, tga)}
    occ_b = {r["correction"]: r for r in oracle_corrections(pb, tgb)}
    key = "occupancy + action IS + oracle Q^p"
    g_diff = float(np.linalg.norm(tga["g_star"] - tgb["g_star"]))
    est_max = max(r["max_abs_diff_between_mdps"] for r in est_rows.values())
    return {
        "description": ("ForkMDP pair identical on every behavior-reachable (t, s, a); high-branch rewards "
                        f"shifted by {reward_shift}; behavior never takes the high-branch root action."),
        "mdp_a": m_a.name, "mdp_b": m_b.name, "n_states": n_states, "horizon": horizon, "gamma": gamma,
        "policy": policy_kind, "behavior_high_visit": 0.0,
        "max_abs_diff_P_on_q_support": float(dP[reach].max()),
        "max_abs_diff_R_on_q_support": float(dR[reach].max()),
        "max_abs_diff_R_off_q_support": float(dR[~reach].max()),
        "dq_max_abs_diff": float(np.abs(pa.dq - pb.dq).max()),
        "J_q_a": pa.Jq, "J_q_b": pb.Jq, "J_p_a": pa.Jp, "J_p_b": pb.Jp,
        "simulated_logs_identical": logs_identical, "n_check_episodes": n_check_episodes,
        "logged_estimator_expectations": est_rows,
        "logged_estimator_max_abs_diff": est_max,
        "g_star_a": tga["g_star"], "g_star_b": tgb["g_star"], "g_star_diff_norm": g_diff,
        "g_star_rel_diff": _rel(g_diff, float(np.linalg.norm(tga["g_star"]))),
        "support_gap": support_gaps(pa),
        "occupancy_oracle": {"defined_everywhere": support_gaps(pa)["state_gap"] == 0.0,
                             "error_vs_g_star_a": occ_a[key]["errors"]["g_star"],
                             "error_vs_g_star_b": occ_b[key]["errors"]["g_star"]},
        "identifiable_from_logs": not (logs_identical and est_max <= 1e-12 and g_diff > 1e-6),
    }


# ----------------------------------------------------------------------------
# Suite
# ----------------------------------------------------------------------------

SUITE_DEFAULTS = {
    "n_states": [4, 8], "n_actions": 3, "horizons": [1, 8, 32], "selected_horizon": 128,
    "gamma": 0.99, "mdps": ["fork", "random"], "policies": list(POLICY_KINDS),
    "selected_policies": ["tabular", "mlp"], "kls": [0.0, 0.001, 0.01, 0.1, 0.5],
    "estimators": list(TRAINER_ESTIMATORS), "baselines": list(BASELINES), "baseline_error": 0.5,
    "cap": 2.0, "seed": 0, "step_size": 0.01, "fork_high_visit": [0.05, 0.25, 0.5, 0.75, 0.95],
    "fd": {"kl": 0.1, "max_horizon": 8, "coords": 8, "h": 1e-6},
    "mc": {"n_states": 4, "horizon": 8, "policies": ["tabular", "mlp"], "kls": [0.01, 0.1, 0.5],
           "batch_size": 16, "n_batches": 1000, "baselines": ["none", "vq"],
           "estimators": list(TRAINER_ESTIMATORS) + list(ORACLE_ESTIMATORS)},
    "support_failure": {"n_states": 4, "horizon": 8, "policy": "tabular", "reward_shift": -1.0},
}


def _seed(*parts) -> int:
    return int(np.random.SeedSequence([zlib.crc32(str(x).encode()) for x in parts]).generate_state(1)[0])


def _merge(defaults: dict, cfg: dict | None) -> dict:
    out = {k: (dict(v) if isinstance(v, dict) else v) for k, v in defaults.items()}
    for k, v in (cfg or {}).items():
        out[k] = {**out[k], **v} if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def _bounded(est: Estimator) -> bool:
    """Per-step weights bounded (w = 1 or min(rho, cap)) and plain MC returns."""
    return (est.weight == "none" or (est.weight == "tis" and not math.isinf(est.cap))) and \
        est.state_weight == "none" and est.returns == "mc"


def _rel(x: float, ref: float) -> float:
    return x / ref if ref > TINY else math.nan


def _analyze(pair: MDPPair, info: dict, c: dict) -> tuple[dict, list[dict]]:
    """Config-level exact checks + one record per estimator x baseline."""
    tg = targets(pair)
    g_star = tg["g_star"]
    gs_norm = float(np.linalg.norm(g_star))
    scale = max(1.0, gs_norm)
    ag = autograd_policy_gradient(pair.mdp, pair.policy, pair.theta)
    gaps = support_gaps(pair)
    corr = oracle_corrections(pair, tg)
    bl = {b: baseline_table(pair, b, error=c["baseline_error"], seed=_seed(c["seed"], "berr", info["config_id"]))
          for b in c["baselines"]}
    ests = [make_estimator(e, c["cap"]) for e in c["estimators"]]
    ex = {(e.name, b): expected_gradient(pair, e, bl[b]) for e in ests for b in bl}
    info = dict(info)
    info.update({
        "n_params": pair.n_params, "J_p": pair.Jp, "J_q": pair.Jq, "Z_H": pair.mdp.Z_H,
        "kl_dq": mean_kl_under(pair, pair.dq), "kl_dp": mean_kl_under(pair, pair.dp),
        **{f"{k}_norm": float(np.linalg.norm(v)) for k, v in tg.items()},
        "cos_g_star_g_dq_Qq": cosine(g_star, tg["g_dq_Qq"], TINY),
        "g_star_vs_autograd_max_abs": float(np.abs(g_star - ag).max()), "scale": scale, **gaps,
        "corrections": [{k: r[k] for k in ("correction", "claimed_target", "claimed_error", "full_support")}
                        for r in corr],
    })
    decs = {(e.name, b): bias_decomposition(pair, e, bl[b], tg) for e in ests for b in bl}
    by_name = {e.name: e for e in ests}
    # (uncentered, SC variant) pairs with the same weight
    sc_pairs = [(u, s) for u, s in (("pg", "sc"), ("tis", "tis_sc"), ("is", "is_sc")) if {u, s} <= set(by_name)]
    sc_ests = [e for e in ests if e.sc]
    b0 = np.zeros((pair.mdp.H, pair.mdp.S))
    lit0 = {e.name: literal_expected_gradient(pair, e, b0) for e in sc_ests}

    def mx(xs):
        return float(max(xs, default=0.0))

    for b in bl:  # exact identities, recorded per config (all numerical: no term is cancelled symbolically)
        if {"is", "is_sc"} <= set(by_name):
            info[f"is_sc_minus_is|{b}"] = float(np.abs(ex["is_sc", b] - ex["is", b]).max())
        if sc_ests:
            lit = {e.name: literal_expected_gradient(pair, e, bl[b]) for e in sc_ests}
            info[f"sc_literal_baseline_dependence|{b}"] = mx(np.abs(lit[n] - lit0[n]).max() for n in lit)
            info[f"sc_literal_minus_closed_form|{b}"] = mx(np.abs(lit[n] - ex[n, b]).max() for n in lit)
        if sc_pairs:
            info[f"uncentered_minus_sc_minus_drift|{b}"] = mx(np.abs(
                ex[u, b] - ex[s, b] - baseline_drift(pair, by_name[u].weight, bl[b], by_name[u].cap)).max()
                for u, s in sc_pairs)
            info[f"uncentered_minus_sc_components|{b}"] = mx(np.abs(decs[u, b][k] - decs[s, b][k]).max()
                                                            for u, s in sc_pairs for k in ("action", "occupancy",
                                                                                           "return"))
    if "vq" in bl:  # an exact V^q baseline vs the SC variant evaluated literally at b = 0
        for u, s in sc_pairs:
            if u != "is":
                info[f"{u}_vq_minus_{s}_literal_b0"] = float(np.abs(ex[u, "vq"] - lit0[s]).max())
    J0 = pair.Jp
    recs = []
    for e in ests:
        for b in bl:
            dec = decs[e.name, b]
            g = dec["expected"]
            gn = float(np.linalg.norm(g))
            with torch.no_grad():
                dJ = (float(objective(pair.mdp, pair.policy, pair.theta + c["step_size"] * torch.as_tensor(g / gn)))
                      - J0) if gn > TINY else math.nan
            r = {"config_id": info["config_id"], "behavior": info["behavior"], "mdp": info["mdp"],
                 "n_states": info["n_states"], "horizon": info["horizon"], "policy": info["policy"],
                 "kl_target": info.get("kl_target"), "high_visit": info.get("high_visit"),
                 "estimator": e.name, "baseline": b, "g_star_norm": gs_norm, "expected_norm": gn}
            for k in DECOMP_COMPONENTS + ("total",):
                n = float(np.linalg.norm(dec[k]))
                r[f"{k}_norm"], r[f"{k}_rel"] = n, _rel(n, gs_norm)
            for k in TARGETS:
                r[f"bias_{k}"] = float(np.linalg.norm(dec[f"bias_{k}"]))
                r[f"cos_{k}"] = cosine(g, tg[k], TINY)
            # drift the same-weight estimator carries without SC at this baseline (= drift_norm unless e.sc)
            r["uncentered_drift_norm"] = float(np.linalg.norm(baseline_drift(pair, e.weight, bl[b], e.cap)))
            r["dJ_normalized_step"] = dJ
            r["closure_error"] = float(dec["closure_error"])
            recs.append(r)
    return info, recs


def _median(xs) -> float:
    xs = [x for x in xs if x is not None and np.isfinite(x)]
    return float(np.median(xs)) if xs else math.nan


# (component, baseline the records are taken at, row label).  action / occupancy / return are baseline independent.
FIG_ROWS = (("action", "none", "action mismatch (any b)"), ("occupancy", "none", "occupancy mismatch (d^q vs d^p)"),
            ("return", "none", "return mismatch (Q^q vs Q^p)"), ("drift", "none", "baseline drift, b = 0"),
            ("drift", "vq_err", "baseline drift, b = V^q + error"))
WEIGHT_LABELS = {"none": "w = 1: PG, SC", "tis": "w = min(rho, 2): TIS, TIS SC", "is": "w = rho: IS, IS SC"}


def figure_data(records: list[dict], horizons: list[int], kls: list[float], estimators: list[str]) -> dict:
    """Median over (mdp, n_states, policy) of ||component|| / ||g_*|| for KL-controlled configs."""
    groups: dict[tuple, list[dict]] = {}
    for r in records:
        if r["behavior"] == "kl":
            groups.setdefault((r["horizon"], r["estimator"], r["baseline"], r["kl_target"]), []).append(r)
    data = {}
    for comp, b, _ in FIG_ROWS:
        for H in horizons:
            for e in estimators:
                ys, ns = [], []
                for kl in kls:
                    sel = [r[f"{comp}_rel"] for r in groups.get((H, e, b, kl), [])]
                    ys.append(_median(sel))
                    ns.append(len(sel))
                data[f"{comp}|{b}|H{H}|{e}"] = {"kl": list(kls), "median_rel": ys, "n_configs": ns}
    return data


def plot_bias_decomposition(fig_data: dict, path: Path, horizons: list[int], kls: list[float],
                            estimators: list[str], zero_tol: float = 1e-12) -> None:
    """Rows: bias components; columns: horizon; x: target KL(q||p) > 0 (log); y: median ||comp|| / ||g_*|| (log).

    One series per weight family: action / return are shared by an SC variant and its uncentered counterpart
    (checked in mdp_suite), drift rows show the uncentered member (SC variants have drift 0 by definition).
    Medians at or below zero_tol are zeros of the identities (e.g. the IS action term, ~1e-16); they are not
    drawn on the log axis but listed in the panel instead.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ink, ink2, grid, axis, surf = "#0b0b0b", "#52514e", "#e1e0d9", "#c3c2b7", "#fcfcfb"
    hue = {"none": "#2a78d6", "tis": "#eb6834", "is": "#1baf7a"}  # weight family
    short = {"pg": "PG", "sc": "SC", "tis": "TIS", "tis_sc": "TIS SC", "is": "IS", "is_sc": "IS SC"}
    specs = [make_estimator(e) for e in estimators]
    family: dict[str, list] = {}
    for s in specs:
        family.setdefault(s.weight, []).append(s)
    pos = [i for i, k in enumerate(kls) if k > 0]
    xs = [kls[i] for i in pos]
    nr, nc = len(FIG_ROWS), len(horizons)
    fig, axes = plt.subplots(nr, nc, figsize=(3.0 * nc + 0.8, 2.25 * nr + 1.1), sharey="row", sharex=True,
                             squeeze=False)
    fig.patch.set_facecolor(surf)
    for i, (comp, b, title) in enumerate(FIG_ROWS):
        for j, H in enumerate(horizons):
            ax = axes[i, j]
            ax.set_facecolor(surf)
            if comp == "occupancy":  # estimator independent for the trainer family
                lab = "all trainer estimators"
                series = [(specs[0], lab, lab, dict(color=ink2, ls="-", marker="o"))]
            else:
                series = []
                for wkind, members in family.items():
                    pick = [m for m in members if not m.sc] if comp == "drift" else members
                    if pick:
                        names = [pick[0].name] if comp == "drift" else [m.name for m in members]
                        series.append((pick[0], WEIGHT_LABELS.get(wkind, wkind), "/".join(short.get(n, n)
                                       for n in names), dict(color=hue.get(wkind, ink), ls="-", marker="o")))
            zeros: dict[str, list[str]] = {}  # zero pattern -> series names
            for spec, label, zname, kw in series:
                d = fig_data.get(f"{comp}|{b}|H{H}|{spec.name}")
                if d is None:
                    continue
                ys = np.array([d["median_rel"][k] for k in pos], dtype=float)
                is_zero = np.isfinite(ys) & (ys <= zero_tol)
                if is_zero.any():
                    pat = "" if is_zero.all() else " at KL " + ", ".join(f"{x:g}" for x, zz in zip(xs, is_zero) if zz)
                    zeros.setdefault(pat, []).append(zname)
                ax.plot(xs, np.where(is_zero, np.nan, ys), lw=2, ms=4.5, label=label, **kw)
            if zeros:
                lines = [", ".join(v) + k for k, v in zeros.items()]
                ax.text(0.03, 0.97, f"median <= {zero_tol:g}:\n" + "\n".join(lines), transform=ax.transAxes,
                        fontsize=6.2, color=ink2, va="top", linespacing=1.15)
            ax.set_xscale("log")
            ax.set_yscale("log")
            ax.set_xticks(xs, [f"{k:g}" for k in xs])
            ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
            ax.tick_params(which="both", labelsize=7, colors=ink2)
            ax.grid(True, color=grid, lw=0.6)
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
            for side in ("left", "bottom"):
                ax.spines[side].set_color(axis)
            if i == 0:
                ax.set_title(f"H = {H}", fontsize=9, color=ink)
            if j == 0:
                ax.set_ylabel(title.replace(", ", ",\n").replace(" (", "\n("), fontsize=7.5, color=ink)
            if i == nr - 1:
                ax.set_xlabel("target mean state KL(q||p)", fontsize=7.5, color=ink2)
    handles = {}
    for ax in axes.ravel():
        for h, lab in zip(*ax.get_legend_handles_labels()):
            handles.setdefault(lab, h)
    fig.suptitle("Exact bias components / ||g_*|| (E - g_* = action + occupancy + return + drift), median over "
                 "MDPs x sizes x policies\nSC variants share action / occupancy / return with their uncentered "
                 "counterpart and have drift 0; KL = 0 (p = q): all components vanish",
                 fontsize=9.5, color=ink, y=0.995)
    fig.legend(list(handles.values()), list(handles.keys()), loc="upper center", bbox_to_anchor=(0.5, 0.962),
               ncol=len(handles), fontsize=7.5, frameon=False, labelcolor=ink)
    fig.tight_layout(rect=(0, 0, 1, 0.945))
    fig.savefig(path, dpi=150, facecolor=surf)
    plt.close(fig)


def mdp_suite(out_dir: Path, cfg: dict | None = None) -> dict:
    """Run the finite-MDP oracle suite (cfg like experiment_plan.yaml oracles.finite_mdp).

    Writes out_dir/mdp_oracles.json (summary + checks), out_dir/mdp_records.jsonl.gz,
    out_dir/mdp_support_failure.json and out_dir/bias_decomposition.png; returns the
    full JSON-serializable result (records included).
    """
    t0 = time.time()
    c = _merge(SUITE_DEFAULTS, cfg)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    A, gamma = int(c["n_actions"]), float(c["gamma"])
    horizons = [int(h) for h in c["horizons"]]
    sel_h = c.get("selected_horizon")
    configs, records = [], []

    def run(mdp_kind, S, H, pol_kind, behavior):
        mdp = build_mdp(mdp_kind, S, A, H, gamma, _seed(c["seed"], "mdp", mdp_kind, S))
        policy = SoftmaxPolicy(pol_kind, S, A, H, seed=_seed(c["seed"], "policy", pol_kind, S))
        theta = policy.theta0
        with torch.no_grad():
            logits = policy.logits(theta).numpy()
            p = policy.log_probs(theta).exp().numpy()
        if behavior == "kl":
            direction = kl_direction(S, A, _seed(c["seed"], "kl_dir", mdp_kind, S))
            for kl in c["kls"]:
                q, alpha, real = kl_controlled_behavior(logits, float(kl), direction)
                info = {"behavior": "kl", "kl_target": float(kl), "alpha": alpha, "kl_uniform": real}
                yield mdp, policy, theta, q, info
        else:
            for hv in c["fork_high_visit"]:
                yield mdp, policy, theta, fork_behavior(mdp, p, float(hv)), {"behavior": "fork_visit",
                                                                              "high_visit": float(hv)}

    plan = [(m, S, H, pk, "kl") for m in c["mdps"] for S in c["n_states"] for H in horizons for pk in c["policies"]]
    if sel_h:
        plan += [(m, S, int(sel_h), pk, "kl") for m in c["mdps"] for S in c["n_states"]
                 for pk in c["selected_policies"]]
    if "fork" in c["mdps"]:
        plan += [("fork", S, H, pk, "fork_visit") for S in c["n_states"] for H in horizons
                 for pk in c["selected_policies"]]
    fd_rows = []
    for mdp_kind, S, H, pk, beh in plan:
        for mdp, policy, theta, q, extra in run(mdp_kind, S, H, pk, beh):
            cid = f"{mdp_kind}.S{S}.H{H}.{pk}." + (f"kl{extra['kl_target']:g}" if beh == "kl"
                                                    else f"hv{extra['high_visit']:g}")
            pair = make_pair(mdp, policy, theta, q)
            info = {"config_id": cid, "mdp": mdp_kind, "n_states": S, "horizon": H, "policy": pk, **extra}
            ci, recs = _analyze(pair, info, c)
            configs.append(ci)
            records += recs
            if beh == "kl" and extra["kl_target"] == c["fd"]["kl"] and H <= c["fd"]["max_horizon"]:
                rng = np.random.default_rng(_seed(c["seed"], "fd", cid))
                coords = np.sort(rng.choice(policy.n_params, min(c["fd"]["coords"], policy.n_params), replace=False))
                fd = finite_difference_gradient(mdp, policy, theta, coords, c["fd"]["h"])
                ag = autograd_policy_gradient(mdp, policy, theta)[coords]
                fd_rows.append({"config_id": cid, "max_abs_err": float(np.abs(fd - ag).max()),
                                "max_abs_grad": float(np.abs(ag).max())})

    # Monte Carlo: finite-batch variance / MSE of the actual estimators with sampled returns
    mc = c["mc"]
    mc_rows = []
    for mdp_kind in c["mdps"]:
        S, H = int(mc["n_states"]), int(mc["horizon"])
        mdp = build_mdp(mdp_kind, S, A, H, gamma, _seed(c["seed"], "mdp", mdp_kind, S))
        for pk in mc["policies"]:
            policy = SoftmaxPolicy(pk, S, A, H, seed=_seed(c["seed"], "policy", pk, S))
            theta = policy.theta0
            with torch.no_grad():
                logits = policy.logits(theta).numpy()
            direction = kl_direction(S, A, _seed(c["seed"], "kl_dir", mdp_kind, S))
            for kl in mc["kls"]:
                q, alpha, real = kl_controlled_behavior(logits, float(kl), direction)
                pair = make_pair(mdp, policy, theta, q)
                cid = f"mc.{mdp_kind}.S{S}.H{H}.{pk}.kl{kl:g}"
                bl = {b: baseline_table(pair, b, error=c["baseline_error"], seed=_seed(c["seed"], "berr", cid))
                      for b in mc["baselines"]}
                ests = [make_estimator(e, c["cap"]) for e in mc["estimators"]]
                rng = np.random.default_rng(_seed(c["seed"], "mc_rollout", cid))
                diag: dict = {}
                samples = mc_gradient_samples(pair, ests, bl, mc["batch_size"], mc["n_batches"], rng, diag=diag)
                for r in mc_summary(pair, samples, ests, bl):
                    mc_rows.append({"config_id": cid, "mdp": mdp_kind, "policy": pk, "kl_target": float(kl),
                                    "batch_size": mc["batch_size"], "Z_H": mdp.Z_H,
                                    "bounded_weights": _bounded(make_estimator(r["estimator"], c["cap"])), **r, **diag})

    sf_cfg = c["support_failure"]
    sf = support_failure_pair(int(sf_cfg["n_states"]), int(sf_cfg["horizon"]), gamma,
                              _seed(c["seed"], "support_failure"), sf_cfg["policy"], float(sf_cfg["reward_shift"]))

    # aggregate exact checks (tolerances scale with ||g_*||, float64)
    def worst(key, pred=lambda ci: True):
        vals = [ci[key] / ci["scale"] for ci in configs if key in ci and pred(ci)]
        return float(max(vals)) if vals else math.nan

    full = {ci["config_id"]: all(ci[k] == 0.0 for k in ("action_gap_dq", "action_gap_dp", "state_gap"))
            for ci in configs}
    corr_err = [cr["claimed_error"] / ci["scale"] for ci in configs if full[ci["config_id"]]
                for cr in ci["corrections"] if cr["claimed_target"]]
    kl0 = [r["total_norm"] / max(1.0, r["g_star_norm"]) for r in records if r["behavior"] == "kl"
           and r["kl_target"] == 0.0]
    is_action = [r["action_norm"] / max(1.0, r["g_star_norm"]) for r in records
                 if r["estimator"] in ("is", "is_sc") and full[r["config_id"]]]
    def worst_b(key):
        return max((worst(f"{key}|{b}") for b in c["baselines"]), default=math.nan)

    errs = {
        "g_star_equals_autograd": worst("g_star_vs_autograd_max_abs"),
        "finite_difference_max_abs_err": max((r["max_abs_err"] for r in fd_rows), default=math.nan),
        # the four components telescope: a rounding check, not evidence
        "decomposition_closure_by_construction": max((r["closure_error"] / max(1.0, r["g_star_norm"])
                                                      for r in records), default=math.nan),
        "p_equals_q_max_rel_deviation": max(kl0, default=math.nan),
        "is_sc_minus_is": worst_b("is_sc_minus_is"),
        # literal SC formula with b actually used (expected_gradient's SC closed form cancels b symbolically)
        "sc_literal_baseline_invariance": worst_b("sc_literal_baseline_dependence"),
        "sc_literal_equals_closed_form": worst_b("sc_literal_minus_closed_form"),
        "uncentered_minus_sc_equals_drift": worst_b("uncentered_minus_sc_minus_drift"),
        "uncentered_components_equal_sc_variant": worst_b("uncentered_minus_sc_components"),
        "pg_vq_equals_sc_literal_b0": worst("pg_vq_minus_sc_literal_b0"),
        "tis_vq_equals_tis_sc_literal_b0": worst("tis_vq_minus_tis_sc_literal_b0"),
        "is_action_component_full_support": max(is_action, default=math.nan),
        "oracle_corrections_full_support": max(corr_err, default=math.nan),
        "mc_max_abs_z": max((r["max_abs_z"] for r in mc_rows if r["bounded_weights"]), default=math.nan),
        # informational: rho, occupancy and prefix weights are unbounded / heavy tailed (see max_rho, ess_frac_*),
        # so sample standard errors are unreliable at a few thousand episodes; exact identities are checked above
        "mc_max_abs_z_unbounded_weights": max((r["max_abs_z"] for r in mc_rows if not r["bounded_weights"]),
                                              default=math.nan),
        "mc_zero_se_max_dev": max((r["zero_se_max_dev"] for r in mc_rows), default=math.nan),
    }
    checks = {k: bool(v <= 1e-9) for k, v in errs.items() if not k.startswith(("mc_", "finite_difference"))}
    checks["finite_difference"] = bool(errs["finite_difference_max_abs_err"] <= 1e-6)
    # statistical: bounded-weight estimators (w <= cap, MC returns) within 6 SE on every coordinate
    checks["mc_bounded_weights_within_6_se"] = bool(errs["mc_max_abs_z"] <= 6.0 and errs["mc_zero_se_max_dev"] <= 1e-10)
    checks["support_failure_not_identifiable"] = not sf["identifiable_from_logs"]

    fig_h = horizons + ([int(sel_h)] if sel_h else [])
    kls = [float(k) for k in c["kls"]]
    fdata = figure_data(records, fig_h, kls, list(c["estimators"]))
    plot_bias_decomposition(fdata, out_dir / "bias_decomposition.png", fig_h, kls, list(c["estimators"]))
    findings = _mdp_findings(records, mc_rows, sf, fdata, fig_h, kls, errs)

    result = {
        "note": ("Exact float64 DP oracles on synthetic finite MDPs plus Monte Carlo confirmation; "
                 "mathematical/mechanism evidence, not RL training results."),
        "scale_convention": ("gradients are unnormalized per-episode sums; the MC trainer's loss gradient equals "
                             "value / Z_H (per config Z_H recorded); *_rel quantities are scale free"),
        "config": c, "checks": checks, "all_passed": all(checks.values()), "identity_max_errors": errs,
        "findings": findings, "configs": configs, "finite_difference": fd_rows, "mc": mc_rows,
        "support_failure": sf, "figure_data": fdata, "figures": ["bias_decomposition.png"],
        "records_file": "mdp_records.jsonl.gz", "n_records": len(records), "runtime_seconds": time.time() - t0,
    }
    write_json(out_dir / "mdp_oracles.json", result)
    write_json(out_dir / "mdp_support_failure.json", sf)
    with gzip.open(out_dir / "mdp_records.jsonl.gz", "wt") as f:
        for r in records:
            f.write(json.dumps(to_jsonable(r)) + "\n")
    return to_jsonable(result)


def read_records(out_dir: Path) -> list[dict]:
    """Per (config, estimator, baseline) exact records written by mdp_suite."""
    with gzip.open(Path(out_dir) / "mdp_records.jsonl.gz", "rt") as f:
        return [json.loads(line) for line in f if line.strip()]


def _mdp_findings(records: list[dict], mc_rows: list[dict], sf: dict, fdata: dict, horizons: list[int],
                  kls: list[float], errs: dict) -> list[str]:
    """Short statements computed from this run's results (no hard-coded numbers)."""
    out = []
    kmax, Hm = max(kls), horizons[-1]

    def last(key):
        return fdata.get(key, {}).get("median_rel", [math.nan])[-1]

    out.append("Decomposition E - g_* = action + occupancy + return + drift with the Q^p counterfactual at a fixed "
               "baseline residual; action, occupancy and return are baseline independent and shared by each SC "
               "variant and its uncentered counterpart (max rel dev "
               f"{errs['uncentered_components_equal_sc_variant']:.1e}), so SC changes only the drift term.")
    occ = {H: last(f"occupancy|none|H{H}|pg") for H in horizons}
    out.append("Occupancy mismatch (estimator independent): median ||g_dq_Qp - g_*|| / ||g_*|| at KL "
               f"{kmax:g} = " + ", ".join(f"H={H}: {v:.3g}" for H, v in occ.items()) + ".")
    fam = (("w=1 (PG, SC)", "pg"), ("TIS, TIS SC", "tis"), ("IS, IS SC", "is"))
    for comp in ("action", "return"):
        parts = [f"{lab}: {last(f'{comp}|none|H{Hm}|{e}'):.3g}" for lab, e in fam if f"{comp}|none|H{Hm}|{e}" in fdata]
        out.append(f"{comp.capitalize()} component at H={Hm}, KL {kmax:g} (median ||.|| / ||g_*||, any baseline): "
                   + ", ".join(parts) + ".")
    drift = []
    for b, lab in (("none", "b=0"), ("vq_err", "b=V^q+error")):
        parts = [f"{short} {last(f'drift|{b}|H{Hm}|{e}'):.3g}" for short, e in (("PG", "pg"), ("TIS", "tis"),
                                                                                 ("IS", "is"))
                 if f"drift|{b}|H{Hm}|{e}" in fdata]
        if parts:
            drift.append(f"{lab}: " + ", ".join(parts))
    if drift:
        out.append(f"Baseline drift sum_t gamma^t d^q (V^q - b) m_w (the term SC removes; no residual when b = V^q) "
                   f"at H={Hm}, KL {kmax:g} (median ||.|| / ||g_*||): " + "; ".join(drift) + ".")
    tot = [r["total_rel"] for r in records if r["estimator"] == "is" and r["baseline"] == "none"
           and r["behavior"] == "kl" and (r["kl_target"] or 0) > 0 and r["horizon"] > 1]
    if tot:
        out.append("Exact action IS removes only the action term (max rel "
                   f"{errs['is_action_component_full_support']:.1e}); its total bias vs g_* over KL > 0, H > 1 "
                   f"configs: median rel {_median(tot):.3g}, min {min(tot):.3g} (occupancy + return terms).")
    out.append("SC evaluated literally with the baseline used is baseline invariant (max rel dev "
               f"{errs['sc_literal_baseline_invariance']:.1e}); PG with an exact V^q baseline equals SC at b = 0 "
               f"(max rel dev {errs['pg_vq_equals_sc_literal_b0']:.1e}) and TIS(V^q) equals TIS SC (max rel dev "
               f"{errs['tis_vq_equals_tis_sc_literal_b0']:.1e}); every uncentered estimator minus its SC variant "
               f"equals the drift (max rel dev {errs['uncentered_minus_sc_equals_drift']:.1e}).")
    neg = {}
    for r in records:
        if r["behavior"] == "kl" and (r["kl_target"] or 0) > 0 and r["baseline"] in ("none", "vq"):
            k = (r["estimator"], r["baseline"])
            n, m = neg.get(k, (0, 0))
            neg[k] = (n + (r["dJ_normalized_step"] < 0), m + 1)
    out.append("Expected update decreases J at a small normalized step in: " + ", ".join(
        f"{e}/b={b}: {n}/{m}" for (e, b), (n, m) in sorted(neg.items())) + " KL > 0 configs.")
    bnd = [r for r in mc_rows if r["bounded_weights"]]
    unb = [r for r in mc_rows if not r["bounded_weights"]]
    if mc_rows:
        out.append(f"Monte Carlo ({mc_rows[0]['n_batches']} batches x {mc_rows[0]['batch_size']} episodes): bounded-"
                   f"weight estimators match exact means (max |z| {max(r['max_abs_z'] for r in bnd):.2f}); "
                   f"unbounded-weight estimators reach max rho {max(r['max_rho'] for r in unb):.3g} and "
                   f"max |z| {max(r['max_abs_z'] for r in unb):.2f}, so their sample SEs are unreliable.")
    out.append(f"Support failure: logs identical = {sf['simulated_logs_identical']}, logged-estimator expectations "
               f"differ by {sf['logged_estimator_max_abs_diff']:.1e}, while ||g_*^a - g_*^b|| / ||g_*^a|| = "
               f"{sf['g_star_rel_diff']:.3g}; state gap {sf['support_gap']['state_gap']:.3g}, action gap "
               f"{sf['support_gap']['action_gap_dp']:.3g} (learner occupancy, Z_H-normalized).")
    return out
