"""FrozenLake-v1 finite-horizon exact-DP mechanism oracle (FOLLOWUP_PROPOSAL.md 3.1, 4, 7.1).

Exact float64 dynamic programming on the REAL gymnasium ``FrozenLake-v1`` transition table
(``env.unwrapped.P``), plus Monte Carlo validation on the real environment (``env.step``).
Everything here is mathematical / mechanism evidence about frozen (p, q) pairs, not an RL
training result.

Conventions
-----------
* Horizon H = 100 (= the registered TimeLimit), gamma = 1, so J(theta) = P(reach G within H
  actions).  Time index t = number of actions already taken (0..H-1); time-to-go = H - t.
  ``V[t, s]`` is the expected return-to-go from s with H - t actions left; ``V[H] = 0``.
* Holes 'H' and the goal 'G' are absorbing with reward 0 in the table (verified, raises
  otherwise); reward 1 is earned on the transition INTO G.  Because the DP runs H steps
  through the absorbing terminals, d_t puts the mass of already-ended episodes on terminal
  states.  ``mask_pair`` zeroes d^q, d^p (and the PDIS measure) there, so baselines b != 0
  never create phantom updates after termination; g_* is unchanged (terminal Q = 0, asserted).
* Learner p: tabular softmax logits theta [16, 4] (64 parameters, stationary).  Behavior q:
  [16, 4] or [H, 16, 4].  z = grad log p, rho = p / q, w in {1, min(rho, 2), rho}.
  m_w(s) = sum_a q w z (full action sum); SC update = A (w z - m_w).  A, q and w are detached.
  Exact IS (w = rho) under full support: m_rho = sum_a p z = 0 identically; the oracle uses that
  identity (is_sc := is) and checks it numerically.
* Reduction = the FrozenLake training loss: mean over trajectories of within-trajectory sums,
  loss = -(1/B) sum_i sum_t A_it surrogate_it.  Its exact mean (per trajectory) is
      E = sum_t sum_s d^q_live(t, s) [ sum_a q w (Q^q - b) z - [sc] (V^q - b) m_w ]
  (``oracles_mdp.expected_gradient`` on the masked pair, gamma = 1).

Stable API (for the follow-up FrozenLake trainer)
-------------------------------------------------
build_frozenlake_mdp(map_name="4x4", is_slippery=True, horizon=100, gamma=1.0) -> (FiniteMDP, info)
    info (also in mdp.info): terminal_mask [S] bool, goal int, holes list, desc list[str],
    env_id, max_episode_steps, gymnasium_version.
exact_values(mdp, pi) -> dict(V [H+1,S], Q [H,S,A], d [H,S], d_live [H,S], J, expected_length)
    pi [S,A] (stationary) or [H,S,A] probability rows.  The trainer's 'oracle_state' baseline
    at step t of a q-episode is exact_values(mdp, q)["V"][t, s_t].
success_probability(mdp, logits) -> float   exact J of softmax(logits [S,A]); [K,S,A] -> array [K]
optimal_success(mdp) -> float                J* (backward induction, max over actions)
uniform_success(mdp) -> float                J0 (uniform random policy)
gate_threshold(mdp, frac=0.5) -> float       J0 + frac * (J* - J0)  (fresh-learner gate)
group_loo_baseline(returns, group_size) -> per-trajectory b_i = mean of the OTHER trajectories'
    total returns in its group (consecutive groups); its expectation is V^q(s0, 0) and it is
    independent of trajectory i, so the exact expected update equals the 'init_exact' one.
oracle_state_baseline(V, states, valid) -> b[i, t] = V[t, states[i, t]] (0 on padding)
mask_pair(pair) / frozenlake_pair(mdp, logits_p, q) -> masked oracles_mdp.MDPPair
expected_update(pair, estimator, baseline) -> exact expected per-trajectory update (ascent)
vtrace_expectation(pair, V) -> exact V-trace (rho_bar = c_bar = lambda = 1) actor expectations
FrozenLakeSampler -> Monte Carlo episodes from the real env (independent per-trajectory action
    RNG, slippery RNG via env.reset(seed)), counting every env.step.
oracle_suite(out_dir, cfg=None) -> summary dict (writes JSON, jsonl.gz records and PNGs).
"""

from __future__ import annotations

import bisect
import dataclasses
import gzip
import json
import math
import time
import zlib
from pathlib import Path

import numpy as np
import torch

from ..diagnostics import cosine
from ..estimators import categorical_actor_terms
from ..oracles_mdp import (Estimator, FiniteMDP, MDPPair, SoftmaxPolicy, autograd_policy_gradient, baseline_drift,
                           center, dynamic_programming, expected_gradient, finite_difference_gradient, kl_rows,
                           literal_expected_gradient, make_estimator, make_pair, target_gradient, targets,
                           weight_values)
from ..rollouts import discounted_returns
from ..train_vtrace import batch_vtrace_targets
from ..utils import to_jsonable, write_json

ENV_ID = "FrozenLake-v1"
DTYPE = torch.float64
TINY = 1e-12            # norms below this make cosines / relative quantities undefined (NaN)
IDENTITY_TOL = 1e-12    # exact identities, relative to max(1, ||g_*||)
CHANGE_TOL = 1e-9       # ||E_nonSC - E_SC|| / ||g_*|| above this counts as "SC changes the expected update"
BASELINES = ("zero", "init_exact", "state_exact", "group_loo")
ESTIMATORS = ("pg", "sc", "tis", "tis_sc", "is", "is_sc")
SC_PAIRS = (("pg", "sc"), ("tis", "tis_sc"), ("is", "is_sc"))
WEIGHT_OF = {"pg": "none", "sc": "none", "tis": "tis", "tis_sc": "tis", "is": "is", "is_sc": "is"}
CRITICS = ("V_p", "V_q", "V_pirho")


# ----------------------------------------------------------------------------
# Real transition table -> FiniteMDP
# ----------------------------------------------------------------------------


def _desc_chars(desc) -> np.ndarray:
    return np.array([c.decode() if isinstance(c, bytes) else str(c) for c in np.asarray(desc).ravel()])


def table_from_gym(P_dict: dict, desc, n_states: int, n_actions: int):
    """(P [S,A,S], R [S,A], terminal [S], goal, holes, cells) from a gymnasium toy-text table.

    Verifies (raises ValueError otherwise): holes / goal are absorbing with reward 0, the
    termination flag of every listed transition equals 'next state is H or G', and reward is 1
    exactly on transitions into G (0 elsewhere).  Duplicate (s, a, s') entries are summed.
    """
    cells = _desc_chars(desc)
    S, A = int(n_states), int(n_actions)
    if cells.size != S:
        raise ValueError(f"desc has {cells.size} cells for {S} states")
    terminal = np.isin(cells, ("H", "G"))
    goals, holes = np.flatnonzero(cells == "G"), np.flatnonzero(cells == "H")
    if goals.size != 1:
        raise ValueError("expected exactly one goal cell")
    goal = int(goals[0])
    P, R = np.zeros((S, A, S)), np.zeros((S, A))
    for s in range(S):
        for a in range(A):
            for prob, s2, r, done in P_dict[s][a]:
                prob, s2, r, done = float(prob), int(s2), float(r), bool(done)
                if prob < 0:
                    raise ValueError("negative transition probability")
                if terminal[s]:
                    if prob > 0 and (s2 != s or r != 0.0 or not done):
                        raise ValueError(f"terminal state {s} ({cells[s]}) is not absorbing with reward 0: "
                                         f"action {a} -> {(prob, s2, r, done)}")
                else:
                    if prob > 0 and done != bool(terminal[s2]):
                        raise ValueError(f"termination flag {done} for {s} -{a}-> {s2} ({cells[s2]}) disagrees "
                                         "with desc")
                    if prob > 0 and r != (1.0 if s2 == goal else 0.0):
                        raise ValueError(f"reward {r} on {s} -{a}-> {s2}: expected 1 exactly into G, else 0")
                P[s, a, s2] += prob
                R[s, a] += prob * r
    if np.abs(P.sum(-1) - 1.0).max() > 1e-12:
        raise ValueError("transition rows do not sum to 1")
    return P, R, terminal, goal, holes.tolist(), cells


def build_frozenlake_mdp(map_name: str = "4x4", is_slippery: bool = True, horizon: int = 100,
                         gamma: float = 1.0) -> tuple[FiniteMDP, dict]:
    """FiniteMDP from the real gymnasium FrozenLake-v1 table, P/R tiled over t < horizon."""
    import gymnasium as gym

    env = gym.make(ENV_ID, map_name=map_name, is_slippery=is_slippery)
    try:
        u = env.unwrapped
        S, A = int(u.observation_space.n), int(u.action_space.n)
        P, R, terminal, goal, holes, cells = table_from_gym(u.P, u.desc, S, A)
        mu0 = np.asarray(u.initial_state_distrib, dtype=np.float64)
        nrow, ncol = np.asarray(u.desc).shape
        max_steps = env.spec.max_episode_steps if env.spec is not None else None
    finally:
        env.close()
    if (mu0[terminal] > 0).any():
        raise ValueError("initial distribution puts mass on a terminal state")
    H = int(horizon)
    info = {"env_id": ENV_ID, "map_name": map_name, "is_slippery": bool(is_slippery), "horizon": H,
            "gamma": float(gamma), "terminal_mask": terminal, "goal": goal, "holes": holes,
            "desc": ["".join(cells[r * ncol:(r + 1) * ncol]) for r in range(nrow)],
            "max_episode_steps": max_steps, "gymnasium_version": gym.__version__,
            "n_states": S, "n_actions": A}
    tile = lambda x: np.broadcast_to(x, (H,) + x.shape).copy()  # noqa: E731
    mdp = FiniteMDP(tile(P), tile(R), mu0, gamma, f"frozenlake_{map_name}_{'slip' if is_slippery else 'det'}_H{H}",
                    info=dict(info))
    return mdp, info


def _terminal(mdp: FiniteMDP) -> np.ndarray:
    if "terminal_mask" not in mdp.info:
        raise ValueError("MDP has no terminal_mask (build it with build_frozenlake_mdp)")
    return np.asarray(mdp.info["terminal_mask"], dtype=bool)


def tabular_policy(mdp: FiniteMDP) -> SoftmaxPolicy:
    return SoftmaxPolicy("tabular", mdp.S, mdp.A, mdp.H, seed=0)


def softmax(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    e = np.exp(x - x.max(-1, keepdims=True))
    return e / e.sum(-1, keepdims=True)


def _np(x) -> np.ndarray:
    if isinstance(x, torch.Tensor):
        x = x.detach().cpu().numpy()
    return np.asarray(x, dtype=np.float64)


# ----------------------------------------------------------------------------
# Exact values and objectives
# ----------------------------------------------------------------------------


def _time_table(pi, mdp: FiniteMDP) -> np.ndarray:
    pi = _np(pi)
    if pi.ndim == 2:
        pi = np.broadcast_to(pi, (mdp.H,) + pi.shape).copy()
    if pi.shape != (mdp.H, mdp.S, mdp.A) or (pi < 0).any() or np.abs(pi.sum(-1) - 1.0).max() > 1e-12:
        raise ValueError("pi must be [S, A] or [H, S, A] probability rows")
    return pi


def exact_values(mdp: FiniteMDP, pi) -> dict:
    """Exact V [H+1,S], Q [H,S,A], d [H,S] (incl. absorbed mass), d_live [H,S], J, expected episode length."""
    pi = _time_table(pi, mdp)
    with torch.no_grad():
        tb = dynamic_programming(mdp, torch.as_tensor(pi, dtype=DTYPE))
    d = tb.d.numpy().copy()
    d_live = d * (~_terminal(mdp))[None, :]
    return {"V": tb.V.numpy().copy(), "Q": tb.Q.numpy().copy(), "d": d, "d_live": d_live, "J": float(tb.J),
            "expected_length": float(d_live.sum())}


def _J_batch(mdp: FiniteMDP, pi: np.ndarray) -> np.ndarray:
    """J for K stationary policies pi [K, S, A] (numpy backward induction)."""
    V = np.zeros((pi.shape[0], mdp.S))
    for t in range(mdp.H - 1, -1, -1):
        Q = mdp.R[t][None] + mdp.gamma * np.einsum("sax,kx->ksa", mdp.P[t], V)
        V = (pi * Q).sum(-1)
    return V @ mdp.mu0


def success_probability(mdp: FiniteMDP, logits):
    """Exact J (= success probability within H for gamma = 1) of softmax(logits); [S,A] -> float, [K,S,A] -> [K]."""
    x = _np(logits)
    single = x.ndim == 2 or x.size == mdp.S * mdp.A and x.ndim == 1
    J = _J_batch(mdp, softmax(x.reshape(-1, mdp.S, mdp.A)))
    return float(J[0]) if single else J


def optimal_values(mdp: FiniteMDP) -> tuple[np.ndarray, np.ndarray]:
    """V*[H+1, S] and a greedy optimal deterministic policy [H, S] (finite-horizon backward induction)."""
    V = np.zeros((mdp.H + 1, mdp.S))
    act = np.zeros((mdp.H, mdp.S), dtype=np.int64)
    for t in range(mdp.H - 1, -1, -1):
        Q = mdp.R[t] + mdp.gamma * mdp.P[t] @ V[t + 1]
        V[t], act[t] = Q.max(-1), Q.argmax(-1)
    return V, act


def optimal_success(mdp: FiniteMDP) -> float:
    return float(mdp.mu0 @ optimal_values(mdp)[0][0])


def uniform_success(mdp: FiniteMDP) -> float:
    return success_probability(mdp, np.zeros((mdp.S, mdp.A)))


def gate_threshold(mdp: FiniteMDP, frac: float = 0.5) -> float:
    J0, Js = uniform_success(mdp), optimal_success(mdp)
    return J0 + float(frac) * (Js - J0)


def delta_J(mdp: FiniteMDP, theta, directions: np.ndarray, etas) -> np.ndarray:
    """J(theta + eta * u / ||u||) - J(theta) for each direction u [K, D] and eta; NaN where ||u|| < TINY."""
    th = _np(theta).ravel()
    U = np.atleast_2d(np.asarray(directions, dtype=np.float64))
    n = np.linalg.norm(U, axis=1)
    ok = n >= TINY
    out = np.full((U.shape[0], len(etas)), np.nan)
    if ok.any():
        Uu = U[ok] / n[ok, None]
        cand = np.concatenate([th[None] + float(e) * Uu for e in etas])
        J = _J_batch(mdp, softmax(cand.reshape(-1, mdp.S, mdp.A)))
        J0 = _J_batch(mdp, softmax(th.reshape(1, mdp.S, mdp.A)))[0]
        out[ok] = (J.reshape(len(etas), -1) - J0).T
    return out


# ----------------------------------------------------------------------------
# Baselines (trainer side)
# ----------------------------------------------------------------------------


def group_loo_baseline(returns, group_size: int) -> np.ndarray:
    """b_i = mean of the other trajectories' total returns in i's group (consecutive groups of group_size)."""
    G = np.asarray(returns, dtype=np.float64).ravel()
    n = int(group_size)
    if n < 2 or G.size % n:
        raise ValueError("need group_size >= 2 dividing the number of trajectories")
    g = G.reshape(-1, n)
    return ((g.sum(1, keepdims=True) - g) / (n - 1)).ravel()


def oracle_state_baseline(V: np.ndarray, states: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """b[i, t] = V[t, states[i, t]] on valid steps, 0 on padding (V from exact_values(mdp, q))."""
    states = np.asarray(states)
    tt = np.broadcast_to(np.arange(states.shape[1]), states.shape)
    return np.where(valid, np.asarray(V)[tt, states], 0.0)


# ----------------------------------------------------------------------------
# Frozen pairs (masked live measures) and exact expected updates
# ----------------------------------------------------------------------------


def g_star_mask_error(pair: MDPPair, masked: MDPPair) -> float:
    a = target_gradient(pair, pair.dp, pair.Qp)
    b = target_gradient(masked, masked.dp, masked.Qp)
    return float(np.abs(a - b).max())


def mask_pair(pair: MDPPair, terminal: np.ndarray | None = None) -> MDPPair:
    """Copy of pair with d^q, d^p, d_pdis zeroed on terminal states (episode already ended there).

    mu0 has no terminal mass and terminals are absorbing, so 'at a terminal state at step t' is
    exactly 'the episode ended before t'.  Asserts terminal Q = 0 and g_* unchanged.
    """
    term = _terminal(pair.mdp) if terminal is None else np.asarray(terminal, dtype=bool)
    for name in ("Qp", "Qq", "Q_pdis"):
        if np.abs(getattr(pair, name)[:, term]).max(initial=0.0) != 0.0:
            raise ValueError(f"{name} is not exactly 0 on terminal states")
    live = (~term).astype(np.float64)[None, :]
    out = dataclasses.replace(pair, dq=pair.dq * live, dp=pair.dp * live, d_pdis=pair.d_pdis * live)
    gs = target_gradient(pair, pair.dp, pair.Qp)
    err = g_star_mask_error(pair, out)
    if err > IDENTITY_TOL * max(1.0, float(np.linalg.norm(gs))):
        raise AssertionError(f"masking changed g_* by {err}")
    return out


def frozenlake_pair(mdp: FiniteMDP, logits_p, q, policy: SoftmaxPolicy | None = None) -> MDPPair:
    """Masked exact pair for learner softmax(logits_p [S,A]) and behavior q ([S,A] or [H,S,A], zeros allowed)."""
    policy = tabular_policy(mdp) if policy is None else policy
    theta = torch.as_tensor(_np(logits_p).ravel(), dtype=DTYPE)
    return mask_pair(make_pair(mdp, policy, theta, _np(q)))


def init_value(pair: MDPPair) -> float:
    """V^q(s0, 0) = E_{s0 ~ mu0} V^q_0(s0)."""
    return float(pair.mdp.mu0 @ pair.Vq[0])


def baseline_table(pair: MDPPair, kind: str) -> np.ndarray:
    """b[t, s] (expected baseline; values on terminal states are irrelevant after masking).

    group_loo's exact expectation is the init_exact table: the LOO mean of the other trajectories'
    total returns has mean V^q(s0, 0) and is independent of the current trajectory.
    """
    H, S = pair.mdp.H, pair.mdp.S
    if kind == "zero":
        return np.zeros((H, S))
    if kind in ("init_exact", "group_loo"):
        return np.full((H, S), init_value(pair))
    if kind == "state_exact":
        return pair.Vq[:-1].copy()
    raise ValueError(f"unknown baseline {kind!r}")


def expected_update(pair: MDPPair, name: str, baseline: np.ndarray, cap: float = 2.0) -> np.ndarray:
    """Exact expected per-trajectory update of estimator `name` (ascent direction).

    Exact IS + SC under full action support uses the identity m_rho = sum_a p z = 0 (is_sc := is);
    with support gaps the literal centre sum_{a: q>0} p z is used (it is not zero).
    """
    est = make_estimator(name, cap)
    if est.weight == "is" and est.sc and pair.full_action_support:
        est = make_estimator("is", cap)
    return expected_gradient(pair, est, baseline)


def live_rms_max(pair: MDPPair, x: np.ndarray) -> tuple[float, float]:
    """d^q_live-weighted RMS and max |x| over visited live (t, s)."""
    d = pair.dq
    m = d > 0
    tot = float(d.sum())
    if tot <= 0 or not m.any():
        return math.nan, math.nan
    return float(math.sqrt(float((d * x**2).sum()) / tot)), float(np.abs(x[m]).max())


def live_mean(pair: MDPPair, x: np.ndarray) -> float:
    tot = float(pair.dq.sum())
    return float((pair.dq * x).sum() / tot) if tot > 0 else math.nan


def tail_mass(pair: MDPPair, cap: float) -> np.ndarray:
    """E_q[(rho - cap)_+ | t, s] = sum_a (p - cap q)_+ (truncated share of the IS weight)."""
    return np.maximum(pair.p - cap * pair.q, 0.0).sum(-1)


# ----------------------------------------------------------------------------
# V-trace exact expectations (rho_bar, c_bar, lambda; pg weight min(rho, pg_rho_bar))
# ----------------------------------------------------------------------------


def pi_rho_policy(pair: MDPPair, rho_bar: float = 1.0) -> np.ndarray:
    """V-trace target policy pi_rho(a|s) proportional to min(rho_bar q, p) ([H, S, A])."""
    m = np.minimum(rho_bar * pair.q, pair.p)
    tot = m.sum(-1, keepdims=True)
    if (tot <= 0).any():
        raise ValueError("min(rho_bar q, p) has no mass in some state")
    return m / tot


def vtrace_expectation(pair: MDPPair, V: np.ndarray, rho_bar: float = 1.0, c_bar: float = 1.0, lam: float = 1.0,
                       pg_rho_bar: float = 1.0) -> dict:
    """Exact E_q of the V-trace quantities for an (s, t)-indexed critic table V ([H,S] or [H+1,S]).

    D(x, t) = E_q[v_t - V(x, t) | x_t = x] by backward recursion of
        v_t - V_t = rho_bar_t delta_t + gamma c_t (v_{t+1} - V_{t+1}),  zero after termination / at H,
    Acond(x, a, t) = E[A_VT | x, a, t] = r(x,a) + gamma sum_x' P [x' live] (V + D)(x', t+1) - V(x, t),
    A_VT = r_t + gamma v_{t+1} - V(x_t) (unweighted; the actor ratio enters once, via w).
    native = sum_t sum_x d^q_live sum_a q min(rho, pg_rho_bar) z Acond
    sc     = native - sum_t sum_x d^q_live E_q[A_VT | x, t] m_w(x),  w = min(rho, pg_rho_bar).
    Both are per-trajectory sums (the FrozenLake reduction).  The V-trace trainer averages over valid
    transitions instead; that rescales the expected update by ~1/E[length] (exactly only for large batches)
    and leaves directions, cosines and normalized-step Delta J unchanged.  The SC drift factor is
    E_q[A_VT | x, t] (``Aq``), in general != V^q - V.
    """
    mdp = pair.mdp
    H, S = mdp.H, mdp.S
    live = (~_terminal(mdp)).astype(np.float64)
    V = np.asarray(V, dtype=np.float64)
    if V.shape not in ((H, S), (H + 1, S)):
        raise ValueError("critic table must be [H, S] or [H+1, S]")
    Vt = V[:H]
    a_rho = np.minimum(rho_bar * pair.q, pair.p)        # q * min(rho_bar, rho)
    a_c = lam * np.minimum(c_bar * pair.q, pair.p)      # q * c
    D = np.zeros((H + 1, S))
    Qhat = np.zeros((H, S, mdp.A))
    for t in range(H - 1, -1, -1):
        if t + 1 < H:
            Vn, Dn = Vt[t + 1] * live, D[t + 1] * live
        else:
            Vn = Dn = np.zeros(S)
        PV, PD = mdp.P[t] @ Vn, mdp.P[t] @ Dn
        Qhat[t] = mdp.R[t] + mdp.gamma * (PV + PD)
        D[t] = (a_rho[t] * (mdp.R[t] + mdp.gamma * PV - Vt[t][:, None])).sum(-1) + mdp.gamma * (a_c[t] * PD).sum(-1)
    Acond = Qhat - Vt[:, :, None]
    Aq = (pair.q * Acond).sum(-1)
    native = expected_gradient(pair, Estimator("vtrace", "tis", False, float(pg_rho_bar)), Vt, Q=Qhat)
    sc = expected_gradient(pair, Estimator("vtrace_sc", "tis", True, float(pg_rho_bar)), Vt, Q=Qhat)
    drift = baseline_drift(pair, "tis", np.zeros((H, S)), float(pg_rho_bar), V=Aq)
    return {"D": D[:H], "Qhat": Qhat, "Acond": Acond, "Aq": Aq, "native": native, "sc": sc, "drift": drift,
            "drift_identity_err": float(np.abs(native - sc - drift).max())}


# ----------------------------------------------------------------------------
# Probe families
# ----------------------------------------------------------------------------


def _seed(*parts) -> int:
    return int(np.random.SeedSequence([zlib.crc32(str(x).encode()) for x in parts]).generate_state(1)[0])


def init_logits(root: int, seed: int, scale: float, S: int = 16, A: int = 4) -> np.ndarray:
    return scale * np.random.default_rng(_seed(root, "init_logits", seed)).standard_normal((S, A))


def behavior_direction(root: int, seed: int, S: int = 16, A: int = 4) -> np.ndarray:
    return np.random.default_rng(_seed(root, "behavior_direction", seed)).standard_normal((S, A))


def mid_logits(mdp: FiniteMDP, logits0: np.ndarray, target_J: float, step: float = 0.25,
               max_iter: int = 1000) -> tuple[np.ndarray, dict]:
    """Pre-specified 'mid' learner: exact normalized gradient ascent theta += step * g / ||g|| from logits0,
    stopping at the first iterate with J >= target_J (= the fresh-learner gate J0 + 0.5 (J* - J0))."""
    policy = tabular_policy(mdp)
    th = torch.as_tensor(_np(logits0).ravel(), dtype=DTYPE)
    J = success_probability(mdp, th.numpy())
    k = 0
    while J < target_J:
        if k >= max_iter:
            raise RuntimeError(f"mid policy did not reach J >= {target_J} in {max_iter} steps (J = {J})")
        g = torch.as_tensor(autograd_policy_gradient(mdp, policy, th))
        th = th + step * g / g.norm()
        k += 1
        J = success_probability(mdp, th.numpy())
    return th.numpy().reshape(mdp.S, mdp.A), {"iterations": k, "J": J, "start_J": success_probability(mdp, logits0)}


def support_gap_behavior(pair_full: MDPPair, n_states: int = 4) -> tuple[np.ndarray, list[int]]:
    """q with zero probability on the learner's preferred action in the n most visited live states.

    Rule fixed in advance: states ranked by sum_t d^q_live(t, s) under the full-support q; at each
    selected state the action argmax_a p(a|s) gets q = 0 and the row is renormalized (no epsilon).
    """
    occ = pair_full.dq.sum(0)
    sel = [int(s) for s in np.argsort(-occ, kind="stable")[:n_states] if occ[s] > 0]
    q = pair_full.q[0].copy()
    for s in sel:
        q[s, int(np.argmax(pair_full.p[0, s]))] = 0.0
        q[s] /= q[s].sum()
    return q, sel


# ----------------------------------------------------------------------------
# Probe sweep (exact)
# ----------------------------------------------------------------------------


def _rel(x: float, ref: float) -> float:
    return x / ref if ref > TINY else math.nan


def analyze_pair(pair: MDPPair, meta: dict, cap: float, etas) -> tuple[dict, list[dict], list[dict], list[dict]]:
    """Exact metrics for one frozen pair: (pair row, estimator records, SC comparisons, V-trace records)."""
    mdp = pair.mdp
    tg = targets(pair)
    gs = tg["g_star"]
    gsn = float(np.linalg.norm(gs))
    scale = max(1.0, gsn)
    th = pair.theta.numpy()
    bl = {b: baseline_table(pair, b) for b in BASELINES}
    E = {(e, b): expected_update(pair, e, bl[b], cap) for e in ESTIMATORS for b in BASELINES}
    kl = kl_rows(pair.q, pair.p)
    row = dict(meta)
    row.update({
        "J_p": pair.Jp, "J_q": pair.Jq, "V_q_init": init_value(pair), "g_star_norm": gsn,
        "kl_q_p_live_mean": live_mean(pair, kl), "kl_q_p_per_traj": float((pair.dq * kl).sum()),
        "tail_mass_cap2_live_mean": live_mean(pair, tail_mass(pair, cap)),
        "tail_mass_cap1_live_mean": live_mean(pair, tail_mass(pair, 1.0)),
        "expected_length_q": float(pair.dq.sum()),
        "occupancy_mismatch_rel": _rel(float(np.linalg.norm(tg["g_dq_Qp"] - gs)), gsn),
        "return_mismatch_rel": _rel(float(np.linalg.norm(tg["g_dq_Qq"] - tg["g_dq_Qp"])), gsn),
        "g_dq_Qq_vs_g_star_rel": _rel(float(np.linalg.norm(tg["g_dq_Qq"] - gs)), gsn),
        "cos_g_dq_Qq_g_star": cosine(tg["g_dq_Qq"], gs, TINY),
    })
    # exact identities (numerical, never symbolic)
    is_center = center(pair, "is", cap)
    row["is_center_max_norm_live"] = float(np.linalg.norm(is_center, axis=-1)[pair.dq > 0].max())
    lit = {(e, b): literal_expected_gradient(pair, make_estimator(e, cap), bl[b])
           for e in ("sc", "tis_sc", "is_sc") for b in BASELINES}
    row["is_sc_literal_minus_is"] = max(float(np.abs(lit["is_sc", b] - E["is", b]).max()) for b in BASELINES) / scale
    row["is_minus_g_dq_Qq"] = max(float(np.abs(E["is", b] - tg["g_dq_Qq"]).max()) for b in BASELINES) / scale
    row["sc_literal_baseline_invariance"] = max(float(np.abs(lit[e, b] - lit[e, "zero"]).max())
                                                for e in ("sc", "tis_sc") for b in BASELINES) / scale
    row["state_exact_uncentered_minus_sc"] = max(
        max(float(np.abs(E[u, "state_exact"] - E[s, "state_exact"]).max()),
            float(np.abs(E[u, "state_exact"] - lit[s, "state_exact"]).max()),
            float(np.abs(E[u, "state_exact"] - lit[s, "zero"]).max())) for u, s in SC_PAIRS) / scale
    row["drift_identity_err"] = max(float(np.abs(E[u, b] - E[s, b] - baseline_drift(
        pair, WEIGHT_OF[u], bl[b], cap)).max()) for u, s in SC_PAIRS for b in BASELINES) / scale
    keys = [(e, b) for e in ESTIMATORS for b in BASELINES]
    dJ = delta_J(mdp, th, np.stack([E[k] for k in keys]), etas)
    dJ = {k: dJ[i] for i, k in enumerate(keys)}
    resid = {b: live_rms_max(pair, pair.Vq[:-1] - bl[b]) for b in BASELINES}
    recs = []
    for e, b in keys:
        g = E[e, b]
        u = next(x for x, y in SC_PAIRS if e in (x, y))
        s_ = next(y for x, y in SC_PAIRS if e in (x, y))
        r = dict(meta)
        r.update({"estimator": e, "baseline": b, "weight": WEIGHT_OF[e], "sc": e.endswith("sc"),
                  "norm": float(np.linalg.norm(g)), "g_star_norm": gsn,
                  "rel_bias": _rel(float(np.linalg.norm(g - gs)), gsn), "cos_g_star": cosine(g, gs, TINY),
                  "cos_g_dq_Qq": cosine(g, tg["g_dq_Qq"], TINY),
                  "sc_drift_rel": _rel(float(np.linalg.norm(E[u, b] - E[s_, b])), gsn),
                  "resid_rms": resid[b][0], "resid_max": resid[b][1],
                  "kl_q_p_live_mean": row["kl_q_p_live_mean"]})
        for i, eta in enumerate(etas):
            r[f"dJ_{eta:g}"] = float(dJ[e, b][i])
        recs.append(r)
    comps = []
    for u, s_ in SC_PAIRS:
        for b in BASELINES:
            ru = next(x for x in recs if x["estimator"] == u and x["baseline"] == b)
            rs = next(x for x in recs if x["estimator"] == s_ and x["baseline"] == b)
            c = dict(meta)
            c.update({"weight": WEIGHT_OF[u], "uncentered": u, "centered": s_, "baseline": b,
                      "drift_rel": ru["sc_drift_rel"], "changed": bool(ru["sc_drift_rel"] > CHANGE_TOL),
                      "cos_u": ru["cos_g_star"], "cos_s": rs["cos_g_star"],
                      "bias_u": ru["rel_bias"], "bias_s": rs["rel_bias"],
                      "resid_rms": ru["resid_rms"], "kl": row["kl_q_p_live_mean"],
                      "tail_mass": row["tail_mass_cap2_live_mean"]})
            for eta in etas:
                c[f"dJ_u_{eta:g}"], c[f"dJ_s_{eta:g}"] = ru[f"dJ_{eta:g}"], rs[f"dJ_{eta:g}"]
            comps.append(c)
    # V-trace probes (rho_bar = c_bar = lambda = 1, w = min(rho, 1))
    pi_rho = pi_rho_policy(pair, 1.0)
    ev_pr = exact_values(mdp, pi_rho)
    critics = {"V_p": pair.Vp, "V_q": pair.Vq, "V_pirho": ev_pr["V"]}
    vt_recs, vt_vecs = [], []
    for cname, Vtab in critics.items():
        vx = vtrace_expectation(pair, Vtab)
        D_rms, D_max = live_rms_max(pair, vx["D"])
        Aq_rms, Aq_max = live_rms_max(pair, vx["Aq"])
        dev_rms, _ = live_rms_max(pair, vx["Aq"] - (pair.Vq[:-1] - Vtab[:mdp.H]))
        base = dict(meta)
        base.update({"critic": cname, "D_rms": D_rms, "D_max": D_max, "Aq_rms": Aq_rms, "Aq_max": Aq_max,
                     "Aq_minus_VqmV_rms": dev_rms, "drift_identity_err": vx["drift_identity_err"] / scale,
                     "sc_change_rel": _rel(float(np.linalg.norm(vx["native"] - vx["sc"])), gsn),
                     "kl_q_p_live_mean": row["kl_q_p_live_mean"],
                     "tail_mass_cap1_live_mean": row["tail_mass_cap1_live_mean"]})
        if cname == "V_pirho":
            ident = (pair.q - pi_rho) * ev_pr["Q"]
            base["fixed_point_D_max"] = D_max
            base["Aq_identity_err"] = float(np.abs(vx["Aq"] - ident.sum(-1))[pair.dq > 0].max())
        for variant in ("native", "sc"):
            g = vx[variant]
            r = dict(base)
            r.update({"variant": variant, "norm": float(np.linalg.norm(g)),
                      "rel_bias": _rel(float(np.linalg.norm(g - gs)), gsn), "cos_g_star": cosine(g, gs, TINY)})
            vt_recs.append(r)
            vt_vecs.append(g)
    dJv = delta_J(mdp, th, np.stack(vt_vecs), etas)
    for r, d in zip(vt_recs, dJv):
        for i, eta in enumerate(etas):
            r[f"dJ_{eta:g}"] = float(d[i])
    return row, recs, comps, vt_recs


def summarize_comparisons(comps: list[dict], etas, by=("baseline", "weight")) -> list[dict]:
    """Per group: how often SC changes the expected update and improves / worsens cos and Delta J."""
    groups: dict[tuple, list[dict]] = {}
    for c in comps:
        groups.setdefault(tuple(c[k] for k in by), []).append(c)
    out = []
    for key, rows in sorted(groups.items(), key=lambda kv: str(kv[0])):
        n = len(rows)
        ch = [r for r in rows if r["changed"]]
        s = dict(zip(by, key))
        s.update({"n": n, "n_changed": len(ch), "frac_changed": len(ch) / n if n else math.nan})
        dc = [r["cos_s"] - r["cos_u"] for r in ch if np.isfinite(r["cos_s"]) and np.isfinite(r["cos_u"])]
        s["frac_cos_improved"] = sum(d > CHANGE_TOL for d in dc) / n if n else math.nan
        s["frac_cos_worsened"] = sum(d < -CHANGE_TOL for d in dc) / n if n else math.nan
        s["median_d_cos_changed"] = float(np.median(dc)) if dc else math.nan
        if dc:
            iw = int(np.argmin(dc))
            wr = [r for r in ch if np.isfinite(r["cos_s"]) and np.isfinite(r["cos_u"])][iw]
            s["worst_d_cos"] = {"d_cos": dc[iw], "family": wr["family"], "seed": wr["seed"], "kappa": wr["kappa"],
                                "cos_u": wr["cos_u"], "cos_s": wr["cos_s"]}
            ib = int(np.argmax(dc))
            br = [r for r in ch if np.isfinite(r["cos_s"]) and np.isfinite(r["cos_u"])][ib]
            s["best_d_cos"] = {"d_cos": dc[ib], "family": br["family"], "seed": br["seed"], "kappa": br["kappa"],
                               "cos_u": br["cos_u"], "cos_s": br["cos_s"]}
        for eta in etas:
            k = f"{eta:g}"
            dd = [(r[f"dJ_s_{k}"] - r[f"dJ_u_{k}"], r) for r in ch
                  if np.isfinite(r[f"dJ_s_{k}"]) and np.isfinite(r[f"dJ_u_{k}"])]
            s[f"frac_dJ_improved_{k}"] = sum(d > 1e-12 for d, _ in dd) / n if n else math.nan
            s[f"frac_dJ_worsened_{k}"] = sum(d < -1e-12 for d, _ in dd) / n if n else math.nan
            s[f"frac_sc_dJ_negative_{k}"] = sum(r[f"dJ_s_{k}"] < 0 for r in rows) / n if n else math.nan
            s[f"frac_uncentered_dJ_negative_{k}"] = sum(r[f"dJ_u_{k}"] < 0 for r in rows) / n if n else math.nan
            if dd:
                d, r = min(dd, key=lambda x: x[0])
                s[f"worst_d_dJ_{k}"] = {"d_dJ": d, "family": r["family"], "seed": r["seed"], "kappa": r["kappa"],
                                        "dJ_u": r[f"dJ_u_{k}"], "dJ_s": r[f"dJ_s_{k}"]}
        out.append(s)
    return out


def summarize_vtrace(vt_recs: list[dict], etas, by=("critic",)) -> list[dict]:
    comps = []
    idx = {}
    for r in vt_recs:
        idx[(r["family"], r["seed"], r["kappa"], r["critic"], r["variant"])] = r
    for (f, sd, k, cr, v), r in idx.items():
        if v != "native":
            continue
        s = idx[(f, sd, k, cr, "sc")]
        c = {"family": f, "seed": sd, "kappa": k, "critic": cr, "changed": bool(r["sc_change_rel"] > CHANGE_TOL),
             "cos_u": r["cos_g_star"], "cos_s": s["cos_g_star"], "bias_u": r["rel_bias"], "bias_s": s["rel_bias"]}
        for eta in etas:
            c[f"dJ_u_{eta:g}"], c[f"dJ_s_{eta:g}"] = r[f"dJ_{eta:g}"], s[f"dJ_{eta:g}"]
        comps.append(c)
    out = summarize_comparisons(comps, etas, by=by)
    for s in out:
        rows = [r for r in vt_recs if all(r[b] == s[b] for b in by) and r["variant"] == "native"]
        for k in ("D_rms", "Aq_rms", "Aq_minus_VqmV_rms", "sc_change_rel"):
            vals = [r[k] for r in rows if np.isfinite(r[k])]
            s[f"median_{k}"] = float(np.median(vals)) if vals else math.nan
            s[f"min_{k}"] = float(np.min(vals)) if vals else math.nan
        for var in ("native", "sc"):
            vals = [r["cos_g_star"] for r in vt_recs if all(r[b] == s[b] for b in by) and r["variant"] == var
                    and np.isfinite(r["cos_g_star"])]
            s[f"median_cos_{var}"] = float(np.median(vals)) if vals else math.nan
    return out


# ----------------------------------------------------------------------------
# Monte Carlo on the real environment
# ----------------------------------------------------------------------------


class FrozenLakeSampler:
    """Complete episodes from gymnasium.make(FrozenLake-v1) (TimeLimit included) under a tabular policy.

    Trajectory i: env.reset(seed=env_seeds[i]) seeds the slippery-transition RNG; actions use its
    own Generator(SeedSequence(action_entropy + [i])) (inverse CDF; zero-probability actions are
    never selected).  Every env.step is counted in `transitions`.
    """

    def __init__(self, info: dict):
        import gymnasium as gym

        self.env = gym.make(ENV_ID, map_name=info["map_name"], is_slippery=info["is_slippery"])
        self.H = int(info["horizon"])
        if self.env.spec.max_episode_steps != self.H:
            raise ValueError(f"env TimeLimit {self.env.spec.max_episode_steps} != DP horizon {self.H}")
        self.terminal = np.asarray(info["terminal_mask"], dtype=bool).tolist()
        self.goal = int(info["goal"])
        self.transitions = 0
        self.episodes = 0

    def close(self):
        self.env.close()

    def sample(self, probs: np.ndarray, action_entropy: list[int], env_seeds) -> dict:
        probs = np.asarray(probs, dtype=np.float64)
        if probs.ndim != 2 or (probs < 0).any() or np.abs(probs.sum(-1) - 1).max() > 1e-12:
            raise ValueError("probs must be [S, A] probability rows")
        A = probs.shape[1]
        cdf = np.cumsum(probs, -1)
        cdf_l, tot_l, pos = cdf.tolist(), cdf[:, -1].tolist(), (probs > 0).tolist()
        n, H = len(env_seeds), self.H
        states = np.zeros((n, H), dtype=np.int64)
        actions = np.zeros((n, H), dtype=np.int64)
        rewards = np.zeros((n, H))
        valid = np.zeros((n, H), dtype=bool)
        reset, step = self.env.reset, self.env.step
        for i in range(n):
            s, _ = reset(seed=int(env_seeds[i]))
            s = int(s)
            u = np.random.default_rng(list(action_entropy) + [i]).random(H).tolist()
            st, ac, rw = [], [], []
            ended = False
            for t in range(H):
                a = bisect.bisect_right(cdf_l[s], u[t] * tot_l[s])
                if a >= A or not pos[s][a]:
                    raise RuntimeError("sampler selected a zero-probability action")
                s2, r, term, trunc, _ = step(a)
                s2 = int(s2)
                st.append(s)
                ac.append(a)
                rw.append(float(r))
                if term:
                    if not self.terminal[s2] or (r == 1.0) != (s2 == self.goal):
                        raise RuntimeError(f"termination into {s2} with reward {r} disagrees with the table")
                    ended = True
                    break
                if self.terminal[s2] or r != 0.0:
                    raise RuntimeError("non-terminating step into a terminal state or with reward")
                if trunc:
                    if t != H - 1:
                        raise RuntimeError(f"truncated at t={t} < H-1")
                    ended = True
                    break
                s = s2
            if not ended:
                raise RuntimeError("episode neither terminated nor truncated within H steps")
            L = len(st)
            states[i, :L], actions[i, :L], rewards[i, :L], valid[i, :L] = st, ac, rw, True
            self.transitions += L
        self.episodes += n
        return {"states": states, "actions": actions, "rewards": rewards, "valid": valid}


SE_FLOOR = 1e-13  # SEs at float64 rounding level (e.g. coordinates whose TIS centre is exactly 0) are not z-tested


def _ztest(samples: np.ndarray, exact: np.ndarray) -> dict:
    """Per-coordinate z of the batch-mean vs an exact mean.

    Coordinates with SE <= SE_FLOOR (identically zero up to rounding) are not z-scored; they must match the
    exact value to within `zero_se_max_dev` (checked by the caller against a 1e-11 tolerance).
    """
    X = np.atleast_2d(np.asarray(samples, dtype=np.float64))
    exact = np.atleast_1d(np.asarray(exact, dtype=np.float64))
    n = X.shape[0]
    mean = X.mean(0)
    se = X.std(0, ddof=1) / math.sqrt(n)
    dev = np.abs(mean - exact)
    pos = se > SE_FLOOR
    return {"n_batches": n, "max_abs_z": float((dev[pos] / se[pos]).max()) if pos.any() else 0.0,
            "n_coords": int(pos.sum()), "zero_se_max_dev": float(dev[~pos].max()) if (~pos).any() else 0.0,
            "mean_norm": float(np.linalg.norm(mean)), "exact_norm": float(np.linalg.norm(exact)),
            "max_se": float(se.max())}


class PairMC:
    """Per-batch Monte Carlo statistics of the production estimators for one frozen pair."""

    def __init__(self, pair: MDPPair, cap: float, group_size: int, loo_sizes, production: bool,
                 vtrace: bool, autograd_vtrace_batches: int = 10):
        self.pair, self.cap, self.group_size, self.loo_sizes = pair, float(cap), int(group_size), list(loo_sizes)
        self.production, self.vtrace = production, vtrace
        mdp = pair.mdp
        self.S, self.A, self.H, self.D = mdp.S, mdp.A, mdp.H, pair.n_params
        if pair.z.ndim != 3:
            raise ValueError("PairMC expects a stationary (tabular) policy")
        self.zf = pair.z.reshape(self.S * self.A, self.D)
        # m_w[t, s] tables: w = 1, w = min(rho, cap) (TIS) and w = min(rho, 1) (V-trace actor weight)
        self.m = {k: center(pair, kind, c).reshape(self.H * self.S, self.D)
                  for k, kind, c in (("none", "none", cap), ("tis", "tis", cap), ("tis1", "tis", 1.0))}
        self.logq_tab = np.log(np.where(pair.q > 0, pair.q, 1.0)) + np.where(pair.q > 0, 0.0, -np.inf)
        self.logp_tab = np.log(pair.p)
        self.theta = pair.theta.numpy().reshape(self.S, self.A)
        self.samples: dict[str, list] = {}
        self.cross_dev = 0.0      # numpy vs production autograd (same keys)
        self.vt_cross_dev = 0.0
        self.autograd_vtrace_batches = int(autograd_vtrace_batches)
        self.n_batches = 0
        if vtrace:
            pi_rho = pi_rho_policy(pair, 1.0)
            self.critics = {"V_p": pair.Vp, "V_q": pair.Vq, "V_pirho": exact_values(mdp, pi_rho)["V"]}

    def _add(self, key, v):
        self.samples.setdefault(key, []).append(np.asarray(v, dtype=np.float64))

    def _np_grad(self, ss, aa, tt, coef_main, coef_center, center_key, B):
        g = np.bincount(ss * self.A + aa, weights=coef_main, minlength=self.S * self.A) @ self.zf
        if coef_center is not None:
            g = g - np.bincount(tt * self.S + ss, weights=coef_center, minlength=self.H * self.S) @ self.m[center_key]
        return g / B

    def add_batch(self, batch: dict) -> None:
        pair = self.pair
        st, ac, rw, va = batch["states"], batch["actions"], batch["rewards"], batch["valid"]
        B, H = st.shape
        G = discounted_returns(rw, va, 1.0)
        G0 = G[:, 0]
        tt = np.broadcast_to(np.arange(H), st.shape)[va]
        bi = np.broadcast_to(np.arange(B)[:, None], st.shape)[va]
        ss, aa, Gv = st[va], ac[va], G[va]
        rho = pair.p[tt, ss, aa] / pair.q[tt, ss, aa]
        b_state = pair.Vq[tt, ss]
        loo_n = sorted(set(self.loo_sizes) | {self.group_size})
        loo = {n: group_loo_baseline(G0, n)[bi] for n in loo_n}
        w = {"none": np.ones_like(rho), "tis": weight_values(rho, "tis", self.cap)}
        npg = {}
        for e in ("pg", "sc", "tis", "tis_sc"):
            kind = WEIGHT_OF[e]
            sc = e.endswith("sc")
            for bname, b in [(f"loo{n}", loo[n]) for n in loo_n] + [("state_exact", b_state)]:
                Aadv = Gv - b
                npg[f"{e}|{bname}"] = self._np_grad(ss, aa, tt, Aadv * w[kind], Aadv if sc else None, kind, B)
        for k, v in npg.items():
            self._add(f"np|{k}", v)
        if self.production:
            theta = torch.tensor(self.theta, dtype=DTYPE, requires_grad=True)
            logp_all = torch.log_softmax(theta, -1)[torch.as_tensor(ss)]
            logq = torch.as_tensor(self.logq_tab[tt, ss])
            acts = torch.as_tensor(aa)
            terms = {sc: categorical_actor_terms(logp_all, logq, acts, "tis", sc, self.cap) for sc in (False, True)}
            for bname, b in (("group_loo", loo[self.group_size]), ("state_exact", b_state)):
                Aadv = torch.as_tensor(Gv - b)
                for sc in (False, True):
                    loss = -(Aadv * terms[sc].surrogate).sum() / B
                    (g,) = torch.autograd.grad(loss, theta, retain_graph=True)
                    e = "tis_sc" if sc else "tis"
                    v = -g.numpy().ravel()
                    self._add(f"prod|{e}|{bname}", v)
                    ref = npg[f"{e}|{f'loo{self.group_size}' if bname == 'group_loo' else bname}"]
                    self.cross_dev = max(self.cross_dev, float(np.abs(v - ref).max()))
            if self.n_batches == 0:  # production exact-IS SC centre gradient is (numerically) zero
                t_is = categorical_actor_terms(logp_all, logq, acts, "is", True, math.inf)
                (gc,) = torch.autograd.grad(t_is.correction.sum(), theta, retain_graph=True)
                self.is_center_grad_max = float(gc.abs().max()) / max(1, len(ss))  # per step (rounding only)
        if self.vtrace:
            lengths = va.sum(1)
            obj = np.zeros_like(va)
            obj[np.arange(B), lengths - 1] = True
            log_rho = np.zeros(st.shape)
            log_rho[va] = self.logp_tab[tt, ss, aa] - self.logq_tab[tt, ss, aa]
            w1 = np.minimum(rho, 1.0)
            for cname, Vtab in self.critics.items():
                values = np.zeros(st.shape)
                values[va] = Vtab[tt, ss]
                vt = batch_vtrace_targets(rw, va, obj, values, log_rho, 1.0, 1.0, 1.0, 1.0, 1.0)
                pg, qmv = vt.pg_advantages[va], vt.q_minus_v[va]
                g_nat = self._np_grad(ss, aa, tt, pg, None, "tis1", B)
                g_sc = self._np_grad(ss, aa, tt, qmv * w1, qmv, "tis1", B)
                self._add(f"vt|{cname}|native", g_nat)
                self._add(f"vt|{cname}|sc", g_sc)
                self._add(f"vtD0|{cname}", [float((vt.vs[:, 0] - values[:, 0]).mean())])
                if self.n_batches < self.autograd_vtrace_batches:  # trainer's own loss forms, autograd
                    theta = torch.tensor(self.theta, dtype=DTYPE, requires_grad=True)
                    logp_all = torch.log_softmax(theta, -1)[torch.as_tensor(ss)]
                    acts = torch.as_tensor(aa)
                    logp_a = logp_all.gather(-1, acts[:, None]).squeeze(-1)
                    (gn,) = torch.autograd.grad(-(torch.as_tensor(pg) * logp_a).sum() / B, theta, retain_graph=True)
                    terms = categorical_actor_terms(logp_all, torch.as_tensor(self.logq_tab[tt, ss]), acts, "tis",
                                                    True, 1.0)
                    au = torch.as_tensor(qmv)
                    (gs_,) = torch.autograd.grad(-(au * terms.main).sum() / B + (au * terms.correction).sum() / B,
                                                 theta)
                    self.vt_cross_dev = max(self.vt_cross_dev, float(np.abs(-gn.numpy().ravel() - g_nat).max()),
                                            float(np.abs(-gs_.numpy().ravel() - g_sc).max()))
        self.n_batches += 1

    def results(self, z_max: float, zero_tol: float = 1e-11) -> dict:
        pair, cap = self.pair, self.cap
        bl = {b: baseline_table(pair, b) for b in BASELINES}
        X = {k: np.stack(v) for k, v in self.samples.items()}
        out = {"n_batches": self.n_batches, "tests": {}}

        def test(name, samples, exact, other=None):
            r = _ztest(samples, exact)
            if other is not None:
                r["max_abs_z_vs_other_variant"] = _ztest(samples, other)["max_abs_z"]
            r["pass"] = bool(r["max_abs_z"] < z_max and r["zero_se_max_dev"] <= zero_tol)
            out["tests"][name] = r

        ex = {(e, b): expected_update(pair, e, bl[b], cap) for e in ("pg", "sc", "tis", "tis_sc")
              for b in ("init_exact", "state_exact")}
        if self.production:
            for b in ("group_loo", "state_exact"):
                eb = "init_exact" if b == "group_loo" else b
                for e, o in (("tis", "tis_sc"), ("tis_sc", "tis")):
                    test(f"production|{e}|{b}", X[f"prod|{e}|{b}"], ex[e, eb], ex[o, eb])
            test("production|state_exact|tis_minus_tis_sc", X["prod|tis|state_exact"] - X["prod|tis_sc|state_exact"],
                 np.zeros(self.D))
            out["numpy_vs_production_autograd_max_abs"] = self.cross_dev
            out["production_is_center_grad_max_abs_per_step"] = getattr(self, "is_center_grad_max", math.nan)
        for e in ("pg", "sc", "tis", "tis_sc"):
            for n in self.loo_sizes:
                test(f"loo|n{n}|{e}", X[f"np|{e}|loo{n}"], ex[e, "init_exact"])
            ns = sorted(self.loo_sizes)
            for a_, b_ in zip(ns[:-1], ns[1:]):
                test(f"loo_diff|n{a_}-n{b_}|{e}", X[f"np|{e}|loo{a_}"] - X[f"np|{e}|loo{b_}"], np.zeros(self.D))
            test(f"state_exact|{e}", X[f"np|{e}|state_exact"], ex[e, "state_exact"])
        for u, s_ in (("pg", "sc"), ("tis", "tis_sc")):
            drift = ex[u, "init_exact"] - ex[s_, "init_exact"]
            out[f"exact_drift_rel_init_exact|{u}"] = _rel(float(np.linalg.norm(drift)),
                                                         float(np.linalg.norm(targets(pair)["g_star"])))
            for n in self.loo_sizes:
                test(f"loo_drift|n{n}|{u}", X[f"np|{u}|loo{n}"] - X[f"np|{s_}|loo{n}"], drift, np.zeros(self.D))
        if self.vtrace:
            for cname, Vtab in self.critics.items():
                vx = vtrace_expectation(pair, Vtab)
                test(f"vtrace|{cname}|native", X[f"vt|{cname}|native"], vx["native"], vx["sc"])
                test(f"vtrace|{cname}|sc", X[f"vt|{cname}|sc"], vx["sc"], vx["native"])
                test(f"vtrace|{cname}|D0", X[f"vtD0|{cname}"], [float(pair.mdp.mu0 @ vx["D"][0])])
            out["vtrace_numpy_vs_autograd_max_abs"] = self.vt_cross_dev
        return out


class PoolStats:
    """Success rate, live occupancy d_t(s) and conditional return-to-go means vs the exact DP."""

    def __init__(self, mdp: FiniteMDP, probs: np.ndarray):
        self.mdp = mdp
        self.ev = exact_values(mdp, probs)
        self.counts = np.zeros((mdp.H, mdp.S))
        self.sumG = np.zeros((mdp.H, mdp.S))
        self.n = 0
        self.successes = 0
        self.transitions = 0

    def add_batch(self, batch: dict) -> None:
        st, rw, va = batch["states"], batch["rewards"], batch["valid"]
        H, S = self.mdp.H, self.mdp.S
        G = discounted_returns(rw, va, 1.0)
        tt = np.broadcast_to(np.arange(H), st.shape)[va]
        idx = tt * S + st[va]
        self.counts += np.bincount(idx, minlength=H * S).reshape(H, S)
        self.sumG += np.bincount(idx, weights=G[va], minlength=H * S).reshape(H, S)
        self.n += st.shape[0]
        self.successes += int((rw.sum(1) > 0).sum())
        self.transitions += int(va.sum())

    def results(self, min_expected: float = 50.0, min_count: int = 500, z_success: float = 4.0,
                z_cell: float = 5.0) -> dict:
        J, N = self.ev["J"], self.n
        rate = self.successes / N
        se = math.sqrt(J * (1 - J) / N) if 0 < J < 1 else 0.0
        z = (rate - J) / se if se > 0 else (0.0 if rate == J else math.inf)
        d = self.ev["d_live"]
        exp_c = N * d
        var = exp_c * (1 - d)
        cells = (exp_c >= min_expected) & (var > 0)
        zc = (self.counts - exp_c)[cells] / np.sqrt(var[cells])
        # deterministic cells (d = 0 or 1, e.g. s0 at t = 0) must match exactly
        live_out = (var == 0) & (np.abs(self.counts - exp_c) > 1e-9)
        V = self.ev["V"][:-1]
        vc = self.counts >= min_count
        mean = np.where(vc, self.sumG / np.maximum(self.counts, 1), 0.0)
        sev = np.sqrt(np.maximum(V * (1 - V), 0.0) / np.maximum(self.counts, 1))
        zpos = vc & (sev > 0)
        zv = np.abs(mean - V)[zpos] / sev[zpos]
        zero_dev = float(np.abs(mean - V)[vc & (sev == 0)].max(initial=0.0))
        t_cells = np.argwhere(vc)
        sample_cells = []
        for t, s in t_cells[np.linspace(0, len(t_cells) - 1, min(6, len(t_cells))).astype(int)]:
            sample_cells.append({"t": int(t), "s": int(s), "n": int(self.counts[t, s]), "V_dp": float(V[t, s]),
                                 "V_mc": float(mean[t, s])})
        r = {"episodes": N, "transitions": self.transitions, "J_dp": J, "success_mc": rate, "success_z": z,
             "expected_length_dp": self.ev["expected_length"], "mean_length_mc": self.transitions / N,
             "occupancy_cells": int(cells.sum()), "occupancy_max_abs_z": float(np.abs(zc).max()) if zc.size else 0.0,
             "occupancy_deterministic_cell_mismatches": int(live_out.sum()),
             "value_cells": int(zpos.sum()), "value_max_abs_z": float(zv.max()) if zv.size else 0.0,
             "value_zero_se_max_dev": zero_dev, "value_examples": sample_cells}
        r["pass_success"] = bool(abs(z) < z_success)
        r["pass_occupancy"] = bool(r["occupancy_max_abs_z"] < z_cell and r["occupancy_deterministic_cell_mismatches"] == 0)
        r["pass_value"] = bool(r["value_max_abs_z"] < z_cell and zero_dev <= 1e-12)
        return r


# ----------------------------------------------------------------------------
# Suite
# ----------------------------------------------------------------------------

SUITE_DEFAULTS = {
    "map_name": "4x4", "is_slippery": True, "horizon": 100, "gamma": 1.0, "cap": 2.0, "root_seed": 20261029,
    "seeds": list(range(10)), "kappas": [0.25, 0.5, 1.0, 2.0, 4.0], "init_scale": 0.1,
    "mid": {"frac": 0.5, "step": 0.25, "max_iter": 1000},
    "etas": [0.01, 0.1, 0.5], "fd_h": 1e-6,
    "support_gap": {"kappa": 1.0, "n_states": 4},
    "mc": {
        "budget": 1_500_000, "batch_size": 64, "group_size": 8, "loo_group_sizes": [2, 8, 32],
        "z_max": 4.5, "z_success": 4.0, "z_cell": 5.0,
        # Pools.  A pool is a plain policy ('uniform', 'mid_p' + seed), an explicit probe pair (family, seed,
        # kappa), or a probe pair chosen by the fixed rule in `select`: scan kappas (outer, in order) x probe seeds
        # (inner, ascending) and take the first pair whose predicted transitions (exact expected episode length x
        # episodes) fit max_transitions / the remaining budget and whose every visited live (s, a) has expected
        # sample count >= min_action_count (50; normal approximation of the z-tests; rare behavior actions make the
        # batch mean non-Gaussian).  Decided from the exact DP before any sampling; SC outcomes are not consulted.
        "min_action_count": 50.0, "budget_margin": 0.01,
        "pools": [
            {"name": "uniform", "policy": "uniform", "n_batches": 313},
            {"name": "production_init", "family": "init", "select": {"kappas": [2.0, 1.0],
                                                                     "max_transitions": 1_000_000},
             "n_batches": 2000, "production": True, "vtrace": True},
            {"name": "mid", "family": "mid", "select": {"kappas": [1.0, 2.0]}, "n_batches": 313,
             "production": True, "vtrace": True},
        ],
    },
    "figures": True,
}


def _merge(defaults: dict, cfg: dict | None) -> dict:
    out = json.loads(json.dumps(defaults))
    for k, v in (cfg or {}).items():
        out[k] = {**out[k], **v} if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def _probe_sweep(mdp, c, gate) -> dict:
    root, cap, etas = int(c["root_seed"]), float(c["cap"]), [float(e) for e in c["etas"]]
    policy = tabular_policy(mdp)
    rows, recs, comps, vt = [], [], [], []
    learners, mask_err = {}, 0.0
    for seed in c["seeds"]:
        l0 = init_logits(root, seed, float(c["init_scale"]), mdp.S, mdp.A)
        lm, mid_info = mid_logits(mdp, l0, gate, float(c["mid"]["step"]), int(c["mid"]["max_iter"]))
        Dir = behavior_direction(root, seed, mdp.S, mdp.A)
        learners[seed] = {"init": l0, "mid": lm, "direction": Dir, "mid_info": mid_info}
        for fam, lg in (("init", l0), ("mid", lm)):
            for kappa in c["kappas"]:
                q = softmax(lg + float(kappa) * Dir)
                raw = make_pair(mdp, policy, torch.as_tensor(lg.ravel()), q)
                pair = mask_pair(raw)
                mask_err = max(mask_err, g_star_mask_error(raw, pair))
                meta = {"family": fam, "seed": int(seed), "kappa": float(kappa)}
                row, r, cm, v = analyze_pair(pair, meta, cap, etas)
                if fam == "mid":
                    row["mid_iterations"] = mid_info["iterations"]
                rows.append(row)
                recs += r
                comps += cm
                vt += v
    return {"rows": rows, "records": recs, "comparisons": comps, "vtrace": vt, "learners": learners,
            "mask_g_star_max_abs": mask_err}


def _support_gap(mdp, c, learners) -> dict:
    cap, kappa = float(c["cap"]), float(c["support_gap"]["kappa"])
    out = []
    for seed, L in learners.items():
        for fam in ("init", "mid"):
            lg = L[fam]
            full = frozenlake_pair(mdp, lg, softmax(lg + kappa * L["direction"]))
            qg, sel = support_gap_behavior(full, int(c["support_gap"]["n_states"]))
            pair = frozenlake_pair(mdp, lg, qg)
            tg, tgf = targets(pair), targets(full)
            gs = tg["g_star"]
            gsn = float(np.linalg.norm(gs))
            T = tg["g_dq_Qq"]  # what exact IS recovers under full support for this q's visitation / returns
            Tn = float(np.linalg.norm(T))
            off = pair.q == 0
            missing = target_gradient(pair, pair.dq, np.where(off, pair.Qq, 0.0))
            r = {"family": fam, "seed": int(seed), "kappa": kappa, "gap_states": sel,
                 "action_gap_dq_per_traj": float((pair.dq * np.where(off, pair.p, 0.0).sum(-1)).sum()),
                 "missing_term_rel": _rel(float(np.linalg.norm(missing)), Tn),
                 "is_center_max_norm_live": float(np.linalg.norm(center(pair, "is", cap), axis=-1)[pair.dq > 0].max()),
                 "full_support_is_error": float(np.abs(expected_update(full, "is", baseline_table(full, "zero"), cap)
                                                       - tgf["g_dq_Qq"]).max())}
            for b in ("zero", "init_exact", "state_exact"):
                bt = baseline_table(pair, b)
                for e in ("is", "is_sc", "tis", "tis_sc"):
                    g = expected_update(pair, e, bt, cap)
                    r[f"{e}|{b}|gap_vs_full_support_target_rel"] = _rel(float(np.linalg.norm(g - T)), Tn)
                    r[f"{e}|{b}|cos_g_star"] = cosine(g, gs, TINY)
                    r[f"{e}|{b}|rel_bias_g_star"] = _rel(float(np.linalg.norm(g - gs)), gsn)
            out.append(r)
    gaps_is = [r[f"is|{b}|gap_vs_full_support_target_rel"] for r in out for b in ("zero", "init_exact", "state_exact")]
    gaps_sc = [r[f"is_sc|{b}|gap_vs_full_support_target_rel"] for r in out for b in ("zero", "init_exact",
                                                                                      "state_exact")]
    summ = {"n_cases": len(out), "min_is_gap_rel": float(np.min(gaps_is)), "median_is_gap_rel": float(np.median(gaps_is)),
            "min_is_sc_gap_rel": float(np.min(gaps_sc)), "median_is_sc_gap_rel": float(np.median(gaps_sc)),
            "frac_is_sc_gap_smaller_than_is": float(np.mean([s < i for s, i in zip(gaps_sc, gaps_is)])),
            "min_missing_term_rel": float(min(r["missing_term_rel"] for r in out)),
            "max_full_support_is_error": float(max(r["full_support_is_error"] for r in out)),
            "min_is_center_norm_with_gap": float(min(r["is_center_max_norm_live"] for r in out))}
    return {"cases": out, "summary": summ}


def _fd_checks(mdp, c, learners) -> list[dict]:
    policy = tabular_policy(mdp)
    seed0 = sorted(learners)[0]
    out = []
    for name, lg in (("uniform", np.zeros((mdp.S, mdp.A))), ("init_s0", learners[seed0]["init"]),
                     ("mid_s0", learners[seed0]["mid"])):
        th = torch.as_tensor(lg.ravel(), dtype=DTYPE)
        ag = autograd_policy_gradient(mdp, policy, th)
        fd = finite_difference_gradient(mdp, policy, th, None, float(c["fd_h"]))
        J_dp = float(dynamic_programming(mdp, policy.log_probs(th).exp()).J)
        out.append({"policy": name, "n_coords": int(fd.size), "max_abs_err": float(np.abs(fd - ag).max()),
                    "max_abs_grad": float(np.abs(ag).max()),
                    "success_probability_minus_dp": abs(success_probability(mdp, lg) - J_dp)})
    return out


def _run_mc(mdp, info, c, learners, t_budget_check=True) -> dict:
    m = c["mc"]
    root, cap, B = int(c["root_seed"]), float(c["cap"]), int(m["batch_size"])
    if B % int(m["group_size"]) or any(B % int(n) for n in m["loo_group_sizes"]):
        raise ValueError("batch size must be divisible by every group size")
    live = ~_terminal(mdp)
    cap_total = float(m["budget"]) * (1.0 - float(m.get("budget_margin", 0.0)))
    min_count = float(m.get("min_action_count", 0.0))

    def candidate(fam, seed, kappa, n_traj):
        L = learners[int(seed)]
        lg = L[fam]
        q = softmax(lg + float(kappa) * L["direction"])
        ev = exact_values(mdp, q)
        occ = ev["d_live"].sum(0)
        vis = live & (occ > 0)
        cnt = n_traj * occ[vis, None] * q[vis]
        return lg, q, ev["expected_length"], float(cnt.min()) if cnt.size else 0.0

    fixed, plan, selection = 0.0, [], {}
    for p in m["pools"]:  # plain policies and explicit pairs are charged first
        if "select" not in p:
            n_traj = int(p["n_batches"]) * B
            if "family" in p:
                probs = candidate(p["family"], p["seed"], p["kappa"], n_traj)[1]
            else:
                probs = (np.full((mdp.S, mdp.A), 1.0 / mdp.A) if p["policy"] == "uniform"
                         else softmax(learners[int(p["seed"])]["mid"]))
            fixed += n_traj * exact_values(mdp, probs)["expected_length"]
    used = fixed
    for p in m["pools"]:
        n_traj = int(p["n_batches"]) * B
        pair = None
        if "select" in p:
            sel, log = None, []
            limit = min(cap_total - used, float(p["select"].get("max_transitions", math.inf)))
            for kappa in p["select"]["kappas"]:
                for seed in c["seeds"]:
                    lg, q, L_exp, mc_min = candidate(p["family"], seed, kappa, n_traj)
                    ok = n_traj * L_exp <= limit and mc_min >= min_count
                    log.append({"seed": int(seed), "kappa": float(kappa), "expected_length": L_exp,
                                "predicted_transitions": n_traj * L_exp, "min_expected_action_count": mc_min,
                                "accepted": bool(ok)})
                    if ok:
                        sel = (seed, kappa, lg, q, L_exp)
                        break
                if sel is not None:
                    break
            selection[p["name"]] = {"rule": p["select"], "limit": limit, "min_action_count": min_count,
                                    "candidates": log}
            if sel is None:
                raise ValueError(f"no probe pair satisfies the MC pool rule for {p['name']}")
            seed, kappa, lg, q, L_exp = sel
            p = {**p, "seed": int(seed), "kappa": float(kappa)}
            pair, probs = frozenlake_pair(mdp, lg, q), q
            used += n_traj * L_exp
        elif "family" in p:
            lg, q, L_exp, _ = candidate(p["family"], p["seed"], p["kappa"], n_traj)
            pair, probs = frozenlake_pair(mdp, lg, q), q
        else:
            probs = (np.full((mdp.S, mdp.A), 1.0 / mdp.A) if p["policy"] == "uniform"
                     else softmax(learners[int(p["seed"])]["mid"]))
            L_exp = exact_values(mdp, probs)["expected_length"]
        plan.append((len(plan), p, pair, probs, n_traj, L_exp))
    predicted = sum(n * L for *_, n, L in plan)
    if predicted > cap_total:
        raise ValueError(f"predicted MC transitions {predicted:.0f} exceed the budget {m['budget']} (margin)")
    sampler = FrozenLakeSampler(info)
    pools = {}
    try:
        for pi_, p, pair, probs, n_traj, L_exp in plan:
            t0 = time.time()
            env_seeds = np.random.SeedSequence([root, zlib.crc32(p["name"].encode()), 1]).generate_state(
                n_traj, np.uint64)
            if np.unique(env_seeds).size != n_traj:
                raise RuntimeError("duplicate env reset seeds")
            ent = [root, zlib.crc32(p["name"].encode()), 0]
            ps = PoolStats(mdp, probs)
            pm = (PairMC(pair, cap, int(m["group_size"]), m["loo_group_sizes"], bool(p.get("production")),
                         bool(p.get("vtrace"))) if pair is not None else None)
            for b in range(int(p["n_batches"])):
                sl = env_seeds[b * B:(b + 1) * B]
                batch = sampler.sample(probs, ent + [b], sl)
                if sampler.transitions > float(m["budget"]):
                    raise RuntimeError("MC transition budget exceeded")
                ps.add_batch(batch)
                if pm is not None:
                    pm.add_batch(batch)
            res = {"spec": p, "predicted_transitions": n_traj * L_exp, "dp_vs_mc": ps.results(
                z_success=float(m["z_success"]), z_cell=float(m["z_cell"]))}
            if pm is not None:
                res["estimators"] = pm.results(float(m["z_max"]))
                res["pair"] = {"J_p": pair.Jp, "J_q": pair.Jq, "V_q_init": init_value(pair),
                               "kl_q_p_live_mean": live_mean(pair, kl_rows(pair.q, pair.p)),
                               "tail_mass_cap2_live_mean": live_mean(pair, tail_mass(pair, cap))}
            res["seconds"] = time.time() - t0
            pools[p["name"]] = res
    finally:
        sampler.close()
    return {"pools": pools, "transitions": sampler.transitions, "episodes": sampler.episodes,
            "predicted_transitions": predicted, "budget": int(m["budget"]), "pool_selection": selection}


def _median(xs):
    xs = [x for x in xs if x is not None and np.isfinite(x)]
    return float(np.median(xs)) if xs else math.nan


def _plot(out_dir: Path, recs: list[dict], vt: list[dict], kappas) -> list[str]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ink, ink2, grid, axis, surf = "#0b0b0b", "#52514e", "#e1e0d9", "#c3c2b7", "#fcfcfb"
    hue = {"none": "#2a78d6", "tis": "#eb6834", "is": "#1baf7a"}
    label = {"pg": "PG", "sc": "SC", "tis": "TIS", "tis_sc": "TIS SC", "is": "IS = IS SC"}
    files = []

    def style(ax):
        ax.set_facecolor(surf)
        ax.set_xscale("log", base=2)
        ax.set_xticks(kappas, [f"{k:g}" for k in kappas])
        ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
        ax.tick_params(labelsize=7, colors=ink2)
        ax.grid(True, color=grid, lw=0.6)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(axis)

    def band(ax, sel, key, color, ls, lab):
        med, lo, hi = [], [], []
        for k in kappas:
            v = [r[key] for r in sel if r["kappa"] == k and np.isfinite(r[key])]
            med.append(np.median(v) if v else np.nan)
            lo.append(np.quantile(v, 0.25) if v else np.nan)
            hi.append(np.quantile(v, 0.75) if v else np.nan)
        ax.fill_between(kappas, lo, hi, color=color, alpha=0.10, lw=0)
        ax.plot(kappas, med, color=color, ls=ls, lw=2, marker="o", ms=4, label=lab)

    cols = (("zero", "b = 0"), ("init_exact", "b = V^q(s0,0) (= E group LOO)"), ("state_exact", "b = V^q(s,t) (SC = uncentered: lines coincide)"))
    fams = ("init", "mid")
    fig, axes = plt.subplots(2 * len(fams), len(cols), figsize=(12, 11), sharex=True, squeeze=False)
    fig.patch.set_facecolor(surf)
    for i, fam in enumerate(fams):
        for j, (b, title) in enumerate(cols):
            for row_off, key, ylab in ((0, "cos_g_star", "cos(E, g*)"), (1, "dJ_0.1", "Delta J(eta=0.1)")):
                ax = axes[2 * i + row_off, j]
                style(ax)
                for e in ("pg", "sc", "tis", "tis_sc", "is"):
                    sel = [r for r in recs if r["family"] == fam and r["baseline"] == b and r["estimator"] == e]
                    band(ax, sel, key, hue[WEIGHT_OF[e]], "--" if e.endswith("sc") else "-", label[e])
                if i == 0 and row_off == 0:
                    ax.set_title(title, fontsize=9, color=ink)
                if j == 0:
                    ax.set_ylabel(f"{fam} learner\n{ylab}", fontsize=8, color=ink)
                if 2 * i + row_off == 2 * len(fams) - 1:
                    ax.set_xlabel("behavior perturbation kappa (q = softmax(theta + kappa D))", fontsize=7.5,
                                  color=ink2)
    h, lab = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, lab, loc="upper center", bbox_to_anchor=(0.5, 0.965), ncol=5, fontsize=8, frameon=False,
               labelcolor=ink)
    fig.suptitle("FrozenLake 4x4 slippery, H=100: exact expected per-trajectory update vs true gradient g*\n"
                 "median over 10 seeds, band = IQR; solid = uncentered, dashed = SC; exact DP (not training)",
                 fontsize=9.5, color=ink, y=0.995)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(out_dir / "frozenlake_probe.png", dpi=140, facecolor=surf)
    plt.close(fig)
    files.append("frozenlake_probe.png")

    hue_c = {"V_p": "#2a78d6", "V_q": "#eb6834", "V_pirho": "#1baf7a"}
    lab_c = {"V_p": "V = V^p", "V_q": "V = V^q", "V_pirho": "V = V^pi_rho"}
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), sharex=True, squeeze=False)
    fig.patch.set_facecolor(surf)
    for i, fam in enumerate(fams):
        for j, (key, ylab) in enumerate((("cos_g_star", "cos(E, g*)"), ("dJ_0.1", "Delta J(eta=0.1)"))):
            ax = axes[i, j]
            style(ax)
            for cr in CRITICS:
                for var, ls in (("native", "-"), ("sc", "--")):
                    sel = [r for r in vt if r["family"] == fam and r["critic"] == cr and r["variant"] == var]
                    band(ax, sel, key, hue_c[cr], ls, f"{lab_c[cr]}, {'native' if var == 'native' else 'actor SC'}")
            ax.set_ylabel(f"{fam} learner\n{ylab}", fontsize=8, color=ink)
            if i == 1:
                ax.set_xlabel("behavior perturbation kappa", fontsize=7.5, color=ink2)
    h, lab = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, lab, loc="upper center", bbox_to_anchor=(0.5, 0.945), ncol=3, fontsize=7.5, frameon=False,
               labelcolor=ink)
    fig.suptitle("FrozenLake V-trace actor (rho_bar = c_bar = lambda = 1, w = min(rho,1)): exact expected update\n"
                 "median over 10 seeds, band = IQR; solid = native, dashed = actor-only SC", fontsize=9.5, color=ink,
                 y=0.995)
    fig.tight_layout(rect=(0, 0, 1, 0.885))
    fig.savefig(out_dir / "frozenlake_vtrace.png", dpi=140, facecolor=surf)
    plt.close(fig)
    files.append("frozenlake_vtrace.png")
    return files


def oracle_suite(out_dir: Path, cfg: dict | None = None) -> dict:
    """Run sections 1-5 (exact sweep, identities, MC validation, V-trace) and write results into out_dir.

    Files: frozenlake_oracle.json (summary + checks + predictions + MC details), frozenlake_records.jsonl.gz
    (per pair x baseline x estimator), frozenlake_vtrace_records.jsonl.gz, frozenlake_pairs.json,
    frozenlake_probe.png, frozenlake_vtrace.png.  Returns the summary dict.
    """
    t_start = time.time()
    c = _merge(SUITE_DEFAULTS, cfg)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    timings = {}
    t0 = time.time()
    mdp, info = build_frozenlake_mdp(c["map_name"], c["is_slippery"], int(c["horizon"]), float(c["gamma"]))
    Js, J0 = optimal_success(mdp), uniform_success(mdp)
    gate = J0 + float(c["mid"]["frac"]) * (Js - J0)
    timings["build"] = time.time() - t0
    etas = [float(e) for e in c["etas"]]

    t0 = time.time()
    sw = _probe_sweep(mdp, c, gate)
    timings["probe_sweep"] = time.time() - t0
    rows, recs, comps, vt = sw["rows"], sw["records"], sw["comparisons"], sw["vtrace"]
    t0 = time.time()
    sg = _support_gap(mdp, c, sw["learners"])
    fd = _fd_checks(mdp, c, sw["learners"])
    timings["support_gap_and_fd"] = time.time() - t0
    t0 = time.time()
    mc = _run_mc(mdp, info, c, sw["learners"])
    timings["monte_carlo"] = time.time() - t0

    def worst(key):
        return float(max(r[key] for r in rows))

    # ---- hard checks ------------------------------------------------------
    checks, numbers = {}, {}
    numbers["mask_g_star_max_abs"] = sw["mask_g_star_max_abs"]
    checks["mask_preserves_g_star"] = sw["mask_g_star_max_abs"] <= IDENTITY_TOL
    numbers["autograd_vs_fd"] = fd
    checks["autograd_vs_fd"] = all(r["max_abs_err"] <= 1e-6 and r["n_coords"] == mdp.S * mdp.A for r in fd)
    checks["success_probability_equals_dp"] = all(r["success_probability_minus_dp"] <= 1e-12 for r in fd)
    for key, name in (("state_exact_uncentered_minus_sc", "P2_state_exact_sc_noop"),
                      ("is_center_max_norm_live", "P3_is_center_zero"),
                      ("is_sc_literal_minus_is", "P3_is_equals_is_sc_literal"),
                      ("is_minus_g_dq_Qq", "P3_is_recovers_g_dq_Qq"),
                      ("sc_literal_baseline_invariance", "sc_literal_baseline_invariance"),
                      ("drift_identity_err", "uncentered_minus_sc_equals_drift")):
        numbers[name] = worst(key)
        checks[name] = numbers[name] <= IDENTITY_TOL
    vt_n = [r for r in vt if r["variant"] == "native"]
    numbers["vtrace_fixed_point_D_max"] = float(max(r["fixed_point_D_max"] for r in vt_n if r["critic"] == "V_pirho"))
    numbers["vtrace_Aq_identity_err"] = float(max(r["Aq_identity_err"] for r in vt_n if r["critic"] == "V_pirho"))
    numbers["vtrace_drift_identity_err"] = float(max(r["drift_identity_err"] for r in vt_n))
    checks["vtrace_fixed_point_D_zero"] = numbers["vtrace_fixed_point_D_max"] <= IDENTITY_TOL
    checks["vtrace_Aq_equals_sum_q_minus_pirho_Q"] = numbers["vtrace_Aq_identity_err"] <= IDENTITY_TOL
    checks["vtrace_native_minus_sc_equals_drift"] = numbers["vtrace_drift_identity_err"] <= IDENTITY_TOL
    numbers["support_gap_full_support_is_error"] = sg["summary"]["max_full_support_is_error"]
    mc_checks = {}
    for pname, pr in mc["pools"].items():
        dv = pr["dp_vs_mc"]
        mc_checks[f"dp_vs_mc_success|{pname}"] = dv["pass_success"]
        mc_checks[f"dp_vs_mc_occupancy|{pname}"] = dv["pass_occupancy"]
        mc_checks[f"dp_vs_mc_value|{pname}"] = dv["pass_value"]
        if "estimators" in pr:
            for tname, t in pr["estimators"]["tests"].items():
                mc_checks[f"{tname}|{pname}"] = t["pass"]
            if "numpy_vs_production_autograd_max_abs" in pr["estimators"]:
                mc_checks[f"numpy_equals_production_autograd|{pname}"] = \
                    pr["estimators"]["numpy_vs_production_autograd_max_abs"] <= 1e-10
                mc_checks[f"production_is_center_grad_zero|{pname}"] = \
                    pr["estimators"]["production_is_center_grad_max_abs_per_step"] <= 1e-14
            if "vtrace_numpy_vs_autograd_max_abs" in pr["estimators"]:
                mc_checks[f"vtrace_numpy_equals_trainer_loss_autograd|{pname}"] = \
                    pr["estimators"]["vtrace_numpy_vs_autograd_max_abs"] <= 1e-10
    checks["mc_transitions_within_budget"] = mc["transitions"] <= mc["budget"]
    n_success_pools = sum(1 for pr in mc["pools"].values() if pr["dp_vs_mc"]["episodes"] >= 20000)
    checks["dp_vs_mc_at_least_3_policies_20000_episodes"] = n_success_pools >= 3
    checks["monte_carlo_all"] = all(mc_checks.values())
    checks = {k: bool(v) for k, v in checks.items()}
    mc_checks = {k: bool(v) for k, v in mc_checks.items()}

    # ---- summaries & predictions -------------------------------------------
    by_bw = summarize_comparisons(comps, etas, ("baseline", "weight"))
    by_fbw = summarize_comparisons(comps, etas, ("family", "baseline", "weight"))
    vt_sum = summarize_vtrace(vt, etas, ("critic",))
    vt_sum_f = summarize_vtrace(vt, etas, ("family", "critic"))
    kappas = [float(k) for k in c["kappas"]]

    ie = [r for r in recs if r["baseline"] == "init_exact" and r["estimator"] == "tis" and r["kappa"] > 0]
    p1_kappa = {}
    for k in kappas:
        sel = [r for r in ie if r["kappa"] == k]
        p1_kappa[f"{k:g}"] = {"n": len(sel), "frac_tis_drift_nonzero": float(np.mean([r["sc_drift_rel"] > CHANGE_TOL
                                                                                     for r in sel])),
                              "median_tis_drift_rel": _median(r["sc_drift_rel"] for r in sel),
                              "min_resid_rms": float(min(r["resid_rms"] for r in sel)),
                              "median_tail_mass": _median(rr["tail_mass_cap2_live_mean"] for rr in rows
                                                          if rr["kappa"] == k)}
    loo_tests = {f"{pn}|{tn}": t for pn, pr in mc["pools"].items() if "estimators" in pr
                 for tn, t in pr["estimators"]["tests"].items() if tn.startswith(("loo|", "loo_diff|", "loo_drift|"))}
    p1_pass = (all(r["resid_rms"] > CHANGE_TOL for r in ie) and all(r["sc_drift_rel"] > CHANGE_TOL for r in ie)
               and all(t["pass"] for t in loo_tests.values()))
    pred = {
        "P1": {"claim": "init_exact: residual E_q[A|s,t] = V^q(s,t) - V^q(s0,0) nonzero and TIS drift nonzero for "
                        "kappa > 0; group LOO expected update independent of group size (2, 8, 32)",
               "outcome": "pass" if p1_pass else "fail",
               "residual_nonzero_all": bool(all(r["resid_rms"] > CHANGE_TOL for r in ie)),
               "tis_drift_nonzero_all": bool(all(r["sc_drift_rel"] > CHANGE_TOL for r in ie)),
               "by_kappa": p1_kappa,
               "pg_drift_nonzero_all": bool(all(r["sc_drift_rel"] > CHANGE_TOL for r in recs
                                                if r["baseline"] == "init_exact" and r["estimator"] == "pg")),
               "loo_mc": {k: {kk: t[kk] for kk in ("max_abs_z", "mean_norm", "exact_norm", "pass")}
                          for k, t in loo_tests.items()}},
        "P2": {"claim": "state_exact: SC and non-SC expected updates identical for every weight",
               "outcome": "pass" if checks["P2_state_exact_sc_noop"] else "fail",
               "max_rel_dev": numbers["P2_state_exact_sc_noop"],
               "mc_tis_minus_tis_sc": {pn: pr["estimators"]["tests"]["production|state_exact|tis_minus_tis_sc"]
                                       ["max_abs_z"] for pn, pr in mc["pools"].items()
                                       if "estimators" in pr and "production|state_exact|tis_minus_tis_sc"
                                       in pr["estimators"]["tests"]}},
        "P3": {"claim": "exact IS: centre zero, is == is_sc, recovers g_dq_Qq only (state/return mismatch remain)",
               "outcome": "pass" if (checks["P3_is_center_zero"] and checks["P3_is_equals_is_sc_literal"]
                                     and checks["P3_is_recovers_g_dq_Qq"]) else "fail",
               "max_center_norm": numbers["P3_is_center_zero"], "max_is_minus_is_sc": numbers["P3_is_equals_is_sc_literal"],
               "max_is_minus_g_dq_Qq": numbers["P3_is_recovers_g_dq_Qq"],
               "g_dq_Qq_vs_g_star_rel": {"median": _median(r["g_dq_Qq_vs_g_star_rel"] for r in rows),
                                         "min": float(min(r["g_dq_Qq_vs_g_star_rel"] for r in rows)),
                                         "max": float(max(r["g_dq_Qq_vs_g_star_rel"] for r in rows))},
               "occupancy_mismatch_rel_median": _median(r["occupancy_mismatch_rel"] for r in rows),
               "return_mismatch_rel_median": _median(r["return_mismatch_rel"] for r in rows),
               "cos_is_g_star_median": _median(r["cos_g_star"] for r in recs if r["estimator"] == "is"
                                               and r["baseline"] == "zero")},
        "P4": {"claim": "support gap: exact IS no longer equals the full-support target and SC cannot repair it",
               "outcome": "pass" if (sg["summary"]["min_is_gap_rel"] > 1e-6
                                     and sg["summary"]["min_is_sc_gap_rel"] > 1e-6) else "fail",
               **sg["summary"]},
    }
    p5 = {}
    for s in by_bw:
        if s["weight"] == "is":
            continue
        k = f"{s['weight']}|{s['baseline']}"
        p5[k] = {"n": s["n"], "n_changed": s["n_changed"],
                 **{f"frac_sc_lower_dJ_{e:g}": s[f"frac_dJ_worsened_{e:g}"] for e in etas},
                 **{f"frac_sc_negative_dJ_{e:g}": s[f"frac_sc_dJ_negative_{e:g}"] for e in etas}}
    any_lower = any(v["frac_sc_lower_dJ_0.1"] > 0 or v["frac_sc_negative_dJ_0.1"] > 0 for v in p5.values())
    pred["P5"] = {"claim": "removing drift does not guarantee true ascent (some SC directions have lower or negative "
                           "Delta J than non-SC)",
                  "outcome": "pass" if any_lower else "fail", "by_weight_baseline": p5}
    vt_summary = {
        "fixed_point_D_max_V_pirho": numbers["vtrace_fixed_point_D_max"],
        "Aq_identity_err": numbers["vtrace_Aq_identity_err"],
        "Aq_rms_V_pirho_median": _median(r["Aq_rms"] for r in vt_n if r["critic"] == "V_pirho"),
        "Aq_rms_V_pirho_min": float(min(r["Aq_rms"] for r in vt_n if r["critic"] == "V_pirho")),
        "frac_Aq_nonzero_V_pirho": float(np.mean([r["Aq_rms"] > CHANGE_TOL for r in vt_n if r["critic"] == "V_pirho"])),
        "by_critic": vt_sum, "by_family_critic": vt_sum_f,
    }

    pools_brief = {}
    for pn, pr in mc["pools"].items():
        dv = pr["dp_vs_mc"]
        b = {"policy": pr["spec"].get("policy", pr["spec"].get("family")), "seed": pr["spec"].get("seed"),
             "kappa": pr["spec"].get("kappa")}
        b.update({k: dv[k] for k in ("episodes", "transitions", "J_dp", "success_mc", "success_z", "occupancy_cells",
                                "occupancy_max_abs_z", "value_cells", "value_max_abs_z", "expected_length_dp",
                                "mean_length_mc")})
        if "estimators" in pr:
            b["tests_max_abs_z"] = {k: t["max_abs_z"] for k, t in pr["estimators"]["tests"].items()}
            b["tests_vs_other_variant_max_abs_z"] = {k: t["max_abs_z_vs_other_variant"]
                                                     for k, t in pr["estimators"]["tests"].items()
                                                     if "max_abs_z_vs_other_variant" in t}
            b["pair"] = pr["pair"]
        pools_brief[pn] = b

    files = _plot(out_dir, recs, vt, kappas) if c.get("figures", True) else []
    wall = time.time() - t_start
    summary = {
        "note": ("Exact float64 DP on the real gymnasium FrozenLake-v1 table plus Monte Carlo on the real env; "
                 "mechanism evidence about frozen (p, q) pairs, NOT RL training results."),
        "env": {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in info.items()},
        "J_star": Js, "J0_uniform": J0, "gate_threshold": gate, "gate_rule": "J0 + 0.5 (J* - J0)",
        "mid_rule": (f"theta += {c['mid']['step']} * g/||g|| (exact grad J) from the seed's init logits until "
                     f"J >= gate; iterations per seed: "
                     + str({s: L["mid_info"]["iterations"] for s, L in sw["learners"].items()})),
        "checks": checks, "all_hard_checks_passed": bool(all(checks.values())),
        "mc_checks": mc_checks, "identity_numbers": numbers, "predictions": pred,
        "probe_summary_by_baseline_weight": by_bw, "probe_summary_by_family_baseline_weight": by_fbw,
        "vtrace_summary": vt_summary, "support_gap": sg["summary"], "mc_pools": pools_brief,
        "mc_transitions": mc["transitions"], "mc_episodes": mc["episodes"], "mc_budget": mc["budget"],
        "mc_predicted_transitions": mc["predicted_transitions"], "mc_pool_selection": mc["pool_selection"],
        "wall_seconds": wall, "timings": timings, "figures": files, "config": c,
        "files": ["frozenlake_oracle.json", "frozenlake_records.jsonl.gz", "frozenlake_vtrace_records.jsonl.gz",
                  "frozenlake_pairs.json", "frozenlake_mc.json"] + files,
    }
    write_json(out_dir / "frozenlake_oracle.json", summary)
    write_json(out_dir / "frozenlake_pairs.json", {"pairs": rows, "support_gap_cases": sg["cases"]})
    write_json(out_dir / "frozenlake_mc.json", mc)
    for name, rs in (("frozenlake_records.jsonl.gz", recs), ("frozenlake_vtrace_records.jsonl.gz", vt)):
        with gzip.open(out_dir / name, "wt") as f:
            for r in rs:
                f.write(json.dumps(to_jsonable(r)) + "\n")
    return to_jsonable(summary)
