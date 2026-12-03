"""Acceptance tests for rollouts, provenance and the matched MC trainer (PROPOSAL.md 6.3-6.5, 9, 10.2, 11).

Trainer tests are few-round CPU smoke runs under tmp_path; they never run a full budget.
"""

from __future__ import annotations

import copy
import math

import numpy as np
import pytest
import torch

from conftest import TIMING_KEYS, EarlyStopEnv, StepRecorder, flat_params, manual_round, start_manual
from sc_rl.estimators import categorical_kl, gaussian_kl
from sc_rl.harness import TRAIN_SEED_MAX, RunSpec, resolve_run_config, run_resource_totals
from sc_rl.policies import CategoricalActor, TanhGaussianActor, state_hash
from sc_rl.rollouts import (BehaviorPolicy, Distortion, Snapshot, SnapshotRing, calibrate_categorical_distortion,
                            collect_episodes, discounted_returns)
from sc_rl.train_mc import probe_states
from sc_rl.utils import STREAMS, make_streams, read_jsonl, rounds_for_budget

F64 = torch.float64


def snapshot_of(actor, version=0) -> Snapshot:
    return Snapshot(version, {k: v.detach().clone() for k, v in actor.state_dict().items()}, state_hash(actor))


def explicit_returns(reward, length, gamma):
    G = np.zeros_like(reward)
    for i, L in enumerate(length):
        for t in range(L):
            G[i, t] = sum(gamma ** (u - t) * reward[i, u] for u in range(t, L))
    return G


# ----------------------------------------------------------------------------
# time limits, termination, padding
# ----------------------------------------------------------------------------


def test_collect_episodes_time_limit_termination_and_padding():
    H = 7
    env = EarlyStopEnv(n=6, horizon=H)
    seeds = [1, 2, 3, 5, 8, 13]  # odd -> absorbing termination after seed % H + 1 steps (13 -> exactly at H)
    torch.manual_seed(0)
    actor = CategoricalActor(env.obs_dim, env.n_actions, [8])
    b = collect_episodes(env, BehaviorPolicy(actor, snapshot_of(actor, 3)), seeds, np.random.default_rng(0),
                         list(range(10, 16)))
    L = np.array([min(s % H + 1, H) if s % 2 else H for s in seeds])
    assert np.array_equal(b.length, L) and b.n_transitions == L.sum()
    for i, s in enumerate(seeds):
        last = L[i] - 1
        assert b.valid[i, :L[i]].all() and not b.valid[i, L[i]:].any()
        assert np.flatnonzero(b.objective_terminal[i]).tolist() == [last]
        assert np.flatnonzero(b.terminated[i]).tolist() == ([last] if s % 2 else [])
        assert np.flatnonzero(b.truncated[i]).tolist() == ([] if s % 2 else [H - 1])
        # padding is not valid and carries no actor action, reward or behavior distribution
        pad = ~b.valid[i]
        assert np.all(b.action[i, pad] == 0) and np.all(b.reward[i, pad] == 0) and np.all(b.behavior_logp[i, pad] == 0)
        assert np.all(np.isneginf(b.logq[i, pad])) and not b.behavior_mask[i, pad].any()
        # the env received exactly one action per valid step, the same ones the batch recorded
        assert env.applied[i] == b.action[i, :L[i]].tolist()
    assert b.behavior_mask[b.valid].all()  # full support recorded on every real step
    assert b.episode_id.tolist() == list(range(10, 16)) and b.episode_seed.tolist() == seeds
    assert b.policy_version == 3 and b.snapshot_hash == state_hash(actor)
    assert b.preprocess_version == env.preprocess_version
    for gamma in (1.0, 0.9):
        G = discounted_returns(b.reward, b.valid, gamma)
        assert np.allclose(G, explicit_returns(b.reward, L, gamma), atol=1e-12, rtol=0)
        assert np.allclose(G[np.arange(6), L - 1], b.reward[np.arange(6), L - 1], atol=0, rtol=0)  # no bootstrap


def test_discounted_returns_ignore_padding_and_never_bootstrap():
    rng = np.random.default_rng(5)
    B, H = 5, 9
    L = np.array([9, 1, 4, 9, 6])
    valid = np.arange(H)[None] < L[:, None]
    reward = rng.standard_normal((B, H))
    reward_garbage = np.where(valid, reward, 1e6)  # padding must not leak into any return
    for gamma in (1.0, 0.99, 0.5):
        G = discounted_returns(reward_garbage, valid, gamma)
        assert np.allclose(G, explicit_returns(reward, L, gamma), atol=1e-12, rtol=0)
        assert np.all(G[~valid] == 0)


class ScriptedBehavior:
    """Deterministic per-episode action scripts with a recorded one-hot behavior distribution."""

    kind, version, hash, distortion = "categorical", 0, "scripted", None

    def __init__(self, scripts, n_actions):
        self.scripts, self.n_actions, self.t = scripts, n_actions, 0

    def sample(self, obs, rng):
        a = np.array([s[self.t] if self.t < len(s) else 0 for s in self.scripts])
        logq = np.full((len(a), self.n_actions), -np.inf)
        logq[np.arange(len(a)), a] = 0.0
        self.t += 1
        return a, {"logq": logq, "behavior_logp": np.zeros(len(a))}


def test_minigrid_success_termination_semantics():
    from sc_rl.envs.minigrid_symbolic import MiniGridBatchEnv

    env = MiniGridBatchEnv("MiniGrid-Empty-5x5-v0", 2, 12)
    beh = ScriptedBehavior([[2, 2, 1, 2, 2], []], env.n_actions)  # ep 0 reaches the goal in 5 steps; ep 1 spins
    b = collect_episodes(env, beh, [0, 1], np.random.default_rng(0), [0, 1])
    assert b.length.tolist() == [5, 12]
    assert b.terminated[0, 4] and not b.truncated[0].any() and b.objective_terminal[0, 4]
    assert b.truncated[1, 11] and not b.terminated[1].any() and b.objective_terminal[1, 11]
    assert b.reward[0, 4] > 0 and np.all(b.reward[0, :4] == 0) and np.all(b.reward[1] == 0)
    G = discounted_returns(b.reward, b.valid, 0.99)
    assert G[0, 0] == pytest.approx(0.99**4 * b.reward[0, 4], abs=1e-15)  # absorbing: nothing after success
    assert not b.valid[0, 5:].any() and np.all(np.isneginf(b.logq[0, 5:]))


# ----------------------------------------------------------------------------
# lag and provenance
# ----------------------------------------------------------------------------


@pytest.mark.parametrize("lag", [0, 1, 3])
def test_snapshot_ring_serves_theta_max0_k_minus_L(lag):
    torch.manual_seed(0)
    actor = CategoricalActor(4, 3, [8])
    ring = SnapshotRing(lag)
    ring.push(0, actor)
    hashes = {0: state_hash(actor)}
    states = {0: copy.deepcopy(actor.state_dict())}
    for k in range(9):
        snap = ring.sampler_snapshot()
        v = max(0, k - lag)
        assert snap.version == v and snap.hash == hashes[v]
        assert all(torch.equal(snap.state[n], states[v][n]) for n in states[v])
        with torch.no_grad():
            for p in actor.parameters():
                p.add_(0.01 * torch.randn_like(p))
        ring.push(k + 1, actor)
        hashes[k + 1], states[k + 1] = state_hash(actor), copy.deepcopy(actor.state_dict())
    assert len(set(hashes.values())) == len(hashes)  # the hash changes whenever parameters change
    clone = copy.deepcopy(actor)
    assert state_hash(clone) == state_hash(actor)  # and is stable for equal parameters
    r2 = SnapshotRing(0)
    r2.load_state_dict(ring.state_dict())
    assert r2.lag == lag and [s.version for s in r2.ring] == [s.version for s in ring.ring]


def _versions_and_batches(make_trainer, plan, tmp_path, record_batches, task, method, lag, rounds):
    tr = make_trainer(plan, tmp_path, task, method, seed=1, lag=lag, rounds=rounds)
    start_manual(tr)
    states = {0: copy.deepcopy(tr.actor.state_dict())}
    metrics = []
    for k in range(rounds):
        metrics.append(manual_round(tr))
        states[k + 1] = copy.deepcopy(tr.actor.state_dict())
    return tr, states, metrics, list(record_batches)


def test_trainer_lag_and_recorded_categorical_behavior(make_trainer, plan, tmp_path, record_batches):
    L, rounds = 2, 5
    tr, states, metrics, batches = _versions_and_batches(make_trainer, plan, tmp_path, record_batches,
                                                         "queue_switch", "tis", L, rounds)
    ref = copy.deepcopy(tr.actor)
    for k, (m, b) in enumerate(zip(metrics, batches)):
        v = max(0, k - L)
        assert m["realized_lag"] == min(k, L) and m["behavior_version"] == v and b.policy_version == v
        ref.load_state_dict(states[v])
        assert b.snapshot_hash == m["snapshot_hash"] == state_hash(ref)
        obs = torch.as_tensor(b.obs[b.valid])
        with torch.no_grad():
            logq_ref = torch.log_softmax(ref.net(obs).double(), -1).numpy()
            ref.load_state_dict(states[k])
            logp_now = torch.log_softmax(ref.net(obs).double(), -1).numpy()
        assert np.allclose(b.logq[b.valid], logq_ref, atol=1e-5, rtol=0)
        if k >= 1:
            assert np.abs(b.logq[b.valid] - logp_now).max() > 1e-4  # really the stale snapshot, not the learner
            assert m["kl_q_p_mean"] > 0
        assert np.allclose(b.behavior_logp[b.valid], b.logq[b.valid][np.arange(b.n_transitions), b.action[b.valid]])
        assert b.preprocess_version == tr.env.preprocess_version
    assert metrics[0]["kl_q_p_mean"] < 1e-6  # true KL is 0 at round 0; float32 rounding floor, << the 1e-3 gate
    assert len({m["snapshot_hash"] for m in metrics}) == len({m["behavior_version"] for m in metrics})


def test_trainer_recorded_gaussian_behavior_matches_snapshot(make_trainer, plan, tmp_path, record_batches):
    tr, states, metrics, batches = _versions_and_batches(make_trainer, plan, tmp_path, record_batches,
                                                         "reacher", "tis_sc", 1, 3)
    ref = copy.deepcopy(tr.actor)
    for k, (m, b) in enumerate(zip(metrics, batches)):
        v = max(0, k - 1)
        assert m["realized_lag"] == min(k, 1) and b.policy_version == v
        ref.load_state_dict(states[v])
        with torch.no_grad():
            mu, ls = ref(torch.as_tensor(b.obs[b.valid]))
        assert np.allclose(b.mu_q[b.valid], mu.double().numpy(), atol=1e-5, rtol=0)
        assert np.allclose(b.log_std_q[b.valid], ls.double().numpy(), atol=1e-7, rtol=0)
        scale = ref.action_scale.double().numpy()
        assert np.allclose(b.action, scale * np.tanh(b.latent) + ref.action_bias.double().numpy(), atol=1e-12)
        eps = (b.latent - b.mu_q) / np.exp(b.log_std_q)
        lp = -0.5 * (eps**2 + 2 * b.log_std_q + math.log(2 * math.pi)).sum(-1)
        assert np.allclose(b.behavior_logp[b.valid], lp[b.valid], atol=1e-9)
        if k >= 1:
            assert m["kl_q_p_mean"] > 0


def test_categorical_distortion_calibration_hits_target_kl(base_plan):
    from sc_rl.envs import make_batch_env
    from sc_rl.harness import build_actor

    task = base_plan["tasks"]["queue_switch"]
    actor = build_actor(task, make_batch_env(task, 1), 0)
    with torch.no_grad():
        actor.net[-1].weight.mul_(100.0)  # non-uniform snapshot so the calibration is not trivial
    probe = probe_states(task)
    d = np.random.default_rng(0).standard_normal(5)
    d = (d - d.mean()) / np.linalg.norm(d - d.mean())
    state = {k: v.clone() for k, v in actor.state_dict().items()}
    with torch.no_grad():
        logits = actor.net(torch.as_tensor(probe)).double()
    for target in (0.01, 0.1):
        alpha = calibrate_categorical_distortion(actor, state, probe, d, target)
        beh = BehaviorPolicy(actor, Snapshot(0, state, "h"), Distortion(target, d, alpha))
        logq = torch.as_tensor(beh.dist(probe)["logq"])
        kl = categorical_kl(logq, torch.log_softmax(logits, -1))
        assert float(kl.mean()) == pytest.approx(target, rel=1e-6)
        assert float(kl.std()) > 0  # per-state KL varies; only the probe mean is calibrated


def test_gaussian_distortion_kl_equals_target_exactly():
    torch.manual_seed(0)
    actor = TanhGaussianActor(5, 3, [16], -0.5, (-5.0, 2.0), -np.ones(3), np.ones(3))
    with torch.no_grad():
        actor.log_std.copy_(torch.tensor([-1.0, 0.0, 0.4]))
    snap = snapshot_of(actor)
    obs = np.random.default_rng(0).standard_normal((200, 5)).astype(np.float32)
    plain = BehaviorPolicy(actor, snap).dist(obs)
    d = np.array([0.3, -1.0, 0.5])
    for target in (0.01, 0.1):
        beh = BehaviorPolicy(actor, snap, Distortion(target, d / np.linalg.norm(d), math.sqrt(2 * target)))
        dist = beh.dist(obs)
        kl = gaussian_kl(*(torch.as_tensor(x) for x in (dist["mu_q"], dist["log_std_q"], plain["mu_q"],
                                                        plain["log_std_q"])))
        assert (kl - target).abs().max() < 1e-12


def test_trainer_distortion_records_actual_sampler(make_trainer, plan, tmp_path, record_batches):
    tr = make_trainer(plan, tmp_path / "c", "queue_switch", "tis_sc", seed=2, lag=0, rounds=2, distortion_kl=0.1)
    start_manual(tr)
    snap_state = copy.deepcopy(tr.actor.state_dict())
    m = manual_round(tr)
    b = record_batches[-1]
    alpha, d = m["distortion_alpha"], tr.distortion.direction
    assert m["distortion_target_kl"] == 0.1 and alpha > 0 and b.distortion["alpha"] == alpha
    ref = copy.deepcopy(tr.actor)
    ref.load_state_dict(snap_state)
    with torch.no_grad():
        logits = ref.net(torch.as_tensor(b.obs[b.valid])).double()
        probe_logits = ref.net(torch.as_tensor(tr.probe)).double()
    assert np.allclose(b.logq[b.valid], torch.log_softmax(logits + alpha * torch.as_tensor(d), -1).numpy(), atol=1e-5)
    probe_kl = categorical_kl(torch.log_softmax(probe_logits + alpha * torch.as_tensor(d), -1),
                              torch.log_softmax(probe_logits, -1)).mean()
    assert float(probe_kl) == pytest.approx(0.1, rel=1e-6)
    assert m["kl_q_p_mean"] > 0.01 and m["realized_lag"] == 0  # online KL is re-measured, not assumed

    trg = make_trainer(plan, tmp_path / "g", "reacher", "tis", seed=2, lag=0, rounds=1, distortion_kl=0.01)
    start_manual(trg)
    ref_g = copy.deepcopy(trg.actor)  # snapshot 0 = initial parameters
    mg = manual_round(trg)
    bg = record_batches[-1]
    with torch.no_grad():
        mu, ls = ref_g(torch.as_tensor(bg.obs[bg.valid]))
    kl = gaussian_kl(torch.as_tensor(bg.mu_q[bg.valid]), torch.as_tensor(bg.log_std_q[bg.valid]), mu.double(),
                     ls.double())
    assert (kl - 0.01).abs().max() < 1e-6  # latent KL(q || p_snapshot) = target at every visited state
    assert mg["kl_q_p_mean"] == pytest.approx(0.01, rel=1e-3)


# ----------------------------------------------------------------------------
# independent RNG streams and auxiliary sampling
# ----------------------------------------------------------------------------


def test_rng_streams_are_independent():
    a, b = make_streams(5), make_streams(5)
    assert set(a) == set(STREAMS)
    a["aux"].standard_normal(100_000)  # heavy auxiliary consumption on one side only
    a["eval_action"].random(1000)
    for name in ("init", "env", "rollout", "critic", "distortion"):
        assert np.array_equal(a[name].random(64), b[name].random(64)), name
    firsts = {name: make_streams(5)[name].random(8).tobytes() for name in STREAMS}
    assert len(set(firsts.values())) == len(STREAMS)  # no two streams share a sequence
    assert not np.array_equal(make_streams(5)["rollout"].random(8), make_streams(6)["rollout"].random(8))


def test_aux_k_does_not_change_rollouts(make_trainer, plan, tmp_path, record_batches):
    """Lag >= rounds keeps the sampler at theta_0, so batches must be identical iff aux draws never
    touch the env / rollout streams; the learner still differs (aux_k matters off-policy)."""
    finals, batches = {}, {}
    for K in (4, 16):
        record_batches.clear()
        tr = make_trainer(plan, tmp_path / f"k{K}", "reacher", "tis_sc", seed=4, lag=5, rounds=3,
                          overrides={"aux_k": K})
        start_manual(tr)
        ms = [manual_round(tr) for _ in range(3)]
        assert all(m["aux_k"] == K for m in ms)
        finals[K], batches[K] = flat_params(tr.actor), list(record_batches)
    for b4, b16 in zip(batches[4], batches[16]):
        for name in ("obs", "action", "latent", "reward", "mu_q", "log_std_q", "behavior_logp", "episode_seed",
                     "valid"):
            assert np.array_equal(getattr(b4, name), getattr(b16, name)), name
    assert (finals[4] - finals[16]).abs().max() > 0


# ----------------------------------------------------------------------------
# matched-actor parity at lag 0 inside the real trainer
# ----------------------------------------------------------------------------


@pytest.mark.parametrize("task", ["queue_switch", "reacher"])
def test_four_matched_actors_identical_update_at_lag0(make_trainer, plan, tmp_path, record_batches, task):
    """Same seed, same data, one real MCTrainer round each.

    Tolerances are float32 ones: behavior log-probs are computed per time step from the same float32
    network (different batch shape) and stored as float64, so p and q agree only to ~1e-7 and the SC
    centre gradient sum_b (q_b - p_b) z_b is O(1e-7)|z| rather than exactly 0.  The first Adam step is
    ~lr * sign(g), so tiny gradient differences can move a parameter by at most a small fraction of lr.
    """
    out = {}
    for method in ("pg", "sc", "tis", "tis_sc"):
        record_batches.clear()
        tr = make_trainer(plan, tmp_path / method, task, method, seed=7, lag=0, rounds=1)
        start_manual(tr)
        rec = StepRecorder(tr)
        th0 = flat_params(tr.actor)
        m = manual_round(tr)
        assert len(rec.grads) == 1  # one actor step per batch
        out[method] = (flat_params(tr.actor) - th0, rec.grads[0], m, record_batches[0])
    d_pg, g_pg, m_pg, b_pg = out["pg"]
    lr = float(plan["defaults"]["actor_lr"])
    assert d_pg.abs().max() > 0.5 * lr
    for method in ("sc", "tis", "tis_sc"):
        d, g, m, b = out[method]
        assert np.array_equal(b.action, b_pg.action) and np.array_equal(b.reward, b_pg.reward)
        assert float((g - g_pg).norm()) <= 1e-5 * float(g_pg.norm())
        assert float((d - d_pg).abs().max()) <= 1e-2 * lr
        assert m["correction_grad_norm"] <= 1e-5 * m["main_grad_norm"]
        assert m["clip_fraction"] == 0.0 and abs(m["ratio_mean"] - 1.0) < 1e-5 and m["kl_q_p_mean"] < 1e-6


# ----------------------------------------------------------------------------
# the trainer's actor loss is exactly PROPOSAL 6.3 (independent float64 recomputation)
# ----------------------------------------------------------------------------


def _ref_logn(u, mu, ls):
    return (-0.5 * ((u - mu) / ls.exp()) ** 2 - ls - 0.5 * math.log(2 * math.pi)).sum(-1)


@pytest.mark.parametrize("task,method", [("queue_switch", "tis_sc"), ("queue_switch", "sc"),
                                         ("reacher", "tis_sc"), ("reacher", "sc")])
def test_trainer_actor_gradient_matches_proposal_formula(make_trainer, plan, tmp_path, record_batches, task, method):
    """Round 1 at lag 1 (sampler theta_0, learner theta_1):
    L = -(1/(B Z_H)) sum_i sum_t gamma^t sg(A_it) [sg(w_it) log p(a_it|s_it) - C_w(s_it)],
    A = G - V_pre with the critic *before* this batch's fitting, one clipped actor step."""
    tr = make_trainer(plan, tmp_path, task, method, seed=3, lag=1, rounds=2)
    start_manual(tr)
    manual_round(tr)
    assert {id(p) for p in tr.actor.parameters()}.isdisjoint({id(p) for p in tr.critic.parameters()})
    actor0, critic0 = copy.deepcopy(tr.actor).double(), copy.deepcopy(tr.critic).double()
    aux_state = copy.deepcopy(tr.streams["aux"].bit_generator.state)  # aux draws must come from this stream
    rec = StepRecorder(tr)
    critic_calls = []
    critic_fwd = tr.critic.forward

    def probe_forward(x):
        out = critic_fwd(x)
        critic_calls.append(out.requires_grad)
        return out

    tr.critic.forward = probe_forward
    m = manual_round(tr)
    del tr.critic.forward  # drop the instance-level probe again
    b = record_batches[-1]
    assert m["realized_lag"] == 1 and b.policy_version == 0 and len(rec.grads) == 1
    # first critic call is the cached baseline: produced without a graph, before any fitting call
    assert critic_calls[0] is False and any(critic_calls[1:])

    gamma, cfg = tr.gamma, tr.cfg
    B, H, cap = tr.B, tr.H, float(cfg["tis_cap"])
    Z_H = sum(gamma**t for t in range(H))
    v = b.valid
    obs = torch.as_tensor(b.obs[v], dtype=F64)
    G = torch.as_tensor(explicit_returns(b.reward, b.length, gamma)[v])
    tt = torch.as_tensor(b.t[v], dtype=F64)
    weight, sc = cfg["weight"], bool(cfg["sc"])

    def actor_grad(critic):
        with torch.no_grad():
            A = G - critic(obs)
        coef = gamma**tt * A / (B * Z_H)
        if actor0.kind == "categorical":
            logp = torch.log_softmax(actor0.net(obs), -1)
            logq = torch.as_tensor(b.logq[v])
            a = torch.as_tensor(b.action[v])
            lp_a = logp.gather(1, a[:, None]).squeeze(1)
            w_all = torch.exp(logp.detach() - logq)
            w_all = w_all.clamp(max=cap) if weight == "tis" else torch.ones_like(w_all)
            w_a = w_all.gather(1, a[:, None]).squeeze(1)
            center = (logq.exp() * w_all * logp).sum(-1) if sc else torch.zeros_like(lp_a)
        else:
            mu, ls = actor0(obs)
            mu_q, ls_q, u = (torch.as_tensor(x[v]) for x in (b.mu_q, b.log_std_q, b.latent))
            lp_a = _ref_logn(u, mu, ls)
            w_a = torch.exp(lp_a.detach() - _ref_logn(u, mu_q, ls_q))
            w_a = w_a.clamp(max=cap) if weight == "tis" else torch.ones_like(w_a)
            center = torch.zeros_like(lp_a)
            if sc:  # analytic C_1 (+ independent auxiliary residual for TIS)
                center = -0.5 * (math.log(2 * math.pi) + 2 * ls
                                 + ((2 * ls_q).exp() + (mu_q - mu) ** 2) / (2 * ls).exp()).sum(-1)
                if weight == "tis":
                    aux_gen = np.random.Generator(np.random.PCG64())
                    aux_gen.bit_generator.state = aux_state
                    eps = torch.as_tensor(aux_gen.standard_normal((obs.shape[0], int(cfg["aux_k"]), mu.shape[1])))
                    ua = mu_q[:, None] + ls_q.exp()[:, None] * eps
                    lpa = _ref_logn(ua, mu[:, None], ls[:, None])
                    wa = torch.exp(lpa.detach() - _ref_logn(ua, mu_q[:, None], ls_q[:, None])).clamp(max=cap)
                    center = center + ((wa - 1.0) * lpa).mean(-1)
        loss = -(coef * (w_a * lp_a - center)).sum()
        g = torch.cat([x.flatten() for x in torch.autograd.grad(loss, list(actor0.parameters()))])
        scale = min(1.0, float(cfg["actor_max_grad_norm"]) / (float(g.norm()) + 1e-6))
        return g * scale, A

    expected, A_pre = actor_grad(critic0)
    got = rec.grads[0].double()
    assert float((got - expected).norm()) <= 1e-4 * float(expected.norm())
    assert m["value_loss_pre"] == pytest.approx(float((A_pre**2).mean()), rel=1e-4)
    assert m["adv_mean"] == pytest.approx(float(A_pre.mean()), rel=1e-4, abs=1e-6)
    # non-vacuous: a baseline from the post-fitting critic would have produced a measurably different update
    post, _ = actor_grad(copy.deepcopy(tr.critic).double())
    assert float((post - expected).norm()) > 1e-3 * float(expected.norm())


# ----------------------------------------------------------------------------
# resume
# ----------------------------------------------------------------------------


def _strip(recs):
    return [{k: v for k, v in r.items() if k not in TIMING_KEYS} for r in recs]


def _tree_equal(a, b) -> bool:
    if torch.is_tensor(a):
        return torch.is_tensor(b) and a.shape == b.shape and torch.equal(a, b)
    if isinstance(a, dict):
        return isinstance(b, dict) and a.keys() == b.keys() and all(_tree_equal(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)):
        return len(a) == len(b) and all(_tree_equal(x, y) for x, y in zip(a, b))
    return a == b


def _assert_same_run(dir_a, dir_b, n_sessions_b):
    ra, rb = dir_a, dir_b
    assert _strip(read_jsonl(ra / "metrics.jsonl")) == _strip(read_jsonl(rb / "metrics.jsonl"))
    assert read_jsonl(ra / "eval.jsonl") == read_jsonl(rb / "eval.jsonl")
    fa = torch.load(ra / "checkpoints" / "final.pt", weights_only=False)
    fb = torch.load(rb / "checkpoints" / "final.pt", weights_only=False)
    for key in ("actor", "critic", "algo", "rng", "round", "env_steps", "eval_steps", "episodes", "next_eval_idx",
                "evals_done"):
        assert _tree_equal(fa[key], fb[key]), key
    assert run_resource_totals(rb)["sessions"] == n_sessions_b
    return fa


RESUME_TASKS = {"queue_switch": 5, "reacher": 4}


@pytest.mark.parametrize("task", list(RESUME_TASKS))
def test_resume_after_clean_interruption_is_identical(make_trainer, plan, tmp_path, task):
    rounds = RESUME_TASKS[task]
    plan["tasks"][task]["eval"] = {"interval_steps": 3000, "episodes": 2, "final_episodes": 3}
    kw = dict(task=task, method="tis_sc", seed=9, lag=2, rounds=rounds, run_id="resume")
    assert make_trainer(plan, tmp_path / "a", **kw).run() == "complete"
    assert make_trainer(plan, tmp_path / "b", **kw).run(stop_after_rounds=2) == "interrupted"
    assert make_trainer(plan, tmp_path / "b", **kw).run() == "complete"
    da, db = tmp_path / "a" / "runs" / "resume", tmp_path / "b" / "runs" / "resume"
    final = _assert_same_run(da, db, n_sessions_b=2)
    tot = run_resource_totals(db)
    assert tot["train_transitions"] == final["env_steps"] == rounds * tr_batch(plan, task)
    assert tot["eval_transitions"] == final["eval_steps"]
    assert final["episodes"] == rounds * plan["tasks"][task]["episodes_per_batch"]


def tr_batch(plan, task):
    t = plan["tasks"][task]
    return int(t["episodes_per_batch"]) * int(t["horizon"])


def test_resume_after_kill_redoes_uncheckpointed_rounds_identically(make_trainer, plan, tmp_path):
    """A hard stop mid-round (status stays 'running') resumes from the last periodic checkpoint; the
    redone round is bit-identical and its transitions are charged to the ledger twice (work done)."""
    plan["tasks"]["queue_switch"]["eval"] = {"interval_steps": 3000, "episodes": 2, "final_episodes": 3}
    kw = dict(task="queue_switch", method="tis_sc", seed=9, lag=2, rounds=5, run_id="kill",
              overrides={"checkpoint_every_rounds": 2})
    make_trainer(plan, tmp_path / "a", **kw).run()
    tr = make_trainer(plan, tmp_path / "b", **kw)
    orig = tr.train_round

    def dying_round():
        if tr.round == 3:
            raise KeyboardInterrupt  # not an Exception: models a kill, no terminal status is written
        return orig()

    tr.train_round = dying_round
    with pytest.raises(KeyboardInterrupt):
        tr.run()
    assert make_trainer(plan, tmp_path / "b", **kw).run() == "complete"
    final = _assert_same_run(tmp_path / "a" / "runs" / "kill", tmp_path / "b" / "runs" / "kill", n_sessions_b=2)
    redone = 3 - 2  # rounds completed after the last checkpoint (round 2) in the killed session
    assert run_resource_totals(tmp_path / "b" / "runs" / "kill")["train_transitions"] == \
        final["env_steps"] + redone * tr_batch(plan, "queue_switch")


def test_resume_after_kill_during_final_evaluation(make_trainer, plan, tmp_path):
    """Killed after the final_batch eval but before the final checkpoint (last round is a checkpoint
    round): the resumed run must not duplicate the final_batch evaluation record."""
    plan["tasks"]["queue_switch"]["eval"] = {"interval_steps": 3000, "episodes": 2, "final_episodes": 3}
    kw = dict(task="queue_switch", method="tis_sc", seed=3, lag=1, rounds=4, run_id="kill_final",
              overrides={"checkpoint_every_rounds": 2})
    make_trainer(plan, tmp_path / "a", **kw).run()
    tr = make_trainer(plan, tmp_path / "b", **kw)
    orig = tr.do_eval

    def dying_eval(tag, writer, final=False):
        if tag == "final_precision":
            raise KeyboardInterrupt
        return orig(tag, writer, final)

    tr.do_eval = dying_eval
    with pytest.raises(KeyboardInterrupt):
        tr.run()
    assert make_trainer(plan, tmp_path / "b", **kw).run() == "complete"
    _assert_same_run(tmp_path / "a" / "runs" / "kill_final", tmp_path / "b" / "runs" / "kill_final", n_sessions_b=2)
    tags = [e["tag"] for e in read_jsonl(tmp_path / "b" / "runs" / "kill_final" / "eval.jsonl")]
    assert tags.count("final_batch") == 1 and tags.count("final_precision") == 1


# ----------------------------------------------------------------------------
# evaluation schedule and budget floors
# ----------------------------------------------------------------------------


def expected_eval_steps(steps, thr):
    """First actual env-step count at or after each threshold k * thr (one eval per crossing round)."""
    out = []
    k = 1
    while k * thr <= steps[-1]:
        s = next(x for x in steps if x >= k * thr)
        if s not in out:
            out.append(s)
        k += 1
    # the last batch is evaluated once, as final_batch, even when it also crosses a threshold
    return [s for s in out if s != steps[-1]]


def test_nominal_budget_floors_to_complete_batches(base_plan):
    for task, rounds in (("queue_switch", 244), ("reacher", 250)):
        cfg = resolve_run_config(base_plan, RunSpec("x", "core", "b", task, "tis", 100, lag=0))
        t = base_plan["tasks"][task]
        assert cfg["rounds"] == rounds == rounds_for_budget(t["nominal_steps"], t["episodes_per_batch"], t["horizon"])
    qs = base_plan["tasks"]["queue_switch"]
    assert 244 * qs["episodes_per_batch"] * qs["horizon"] == 499_712
    rc = base_plan["tasks"]["reacher"]
    assert 250 * rc["episodes_per_batch"] * rc["horizon"] == 500_000


def test_eval_schedule_step0_thresholds_and_finals(plan, tmp_path, record_batches):
    from sc_rl.train_mc import MCTrainer

    task, B = "queue_switch", tr_batch(plan, "queue_switch")
    thr = 3000
    plan["tasks"][task]["eval"] = {"interval_steps": thr, "episodes": 2, "final_episodes": 3}
    for lag in (0, 1):
        nominal = 5 * B + 1500  # not a multiple of the batch: must floor to 5 complete batches
        spec = RunSpec(f"ev{lag}", "test", "unit", task, "tis_sc", 1, lag=lag, nominal_steps=nominal)
        assert MCTrainer(spec, plan, tmp_path).run() == "complete"
        run = tmp_path / "runs" / f"ev{lag}"
        metrics, evals = read_jsonl(run / "metrics.jsonl"), read_jsonl(run / "eval.jsonl")
        steps = [m["env_steps"] for m in metrics]
        assert steps == [B * (k + 1) for k in range(5)] and steps[-1] <= nominal
        assert [m["learner_round"] for m in metrics] == list(range(5))
        assert evals[0]["tag"] == "step0" and evals[0]["env_steps"] == 0 and evals[0]["learner_round"] == 0
        interval = [e["env_steps"] for e in evals if e["tag"] == "interval"]
        assert interval == expected_eval_steps(steps, thr) and all(s % B == 0 for s in interval)
        assert interval != [thr * k for k in range(1, len(interval) + 1)]  # actual steps, not nominal thresholds
        fb = [e for e in evals if e["tag"] == "final_batch"]
        fp = [e for e in evals if e["tag"] == "final_precision"]
        assert len(fb) == 1 and len(fp) == 1 and fb[0]["env_steps"] == fp[0]["env_steps"] == steps[-1]
        assert [e["tag"] for e in evals][-2:] == ["final_batch", "final_precision"]
        assert fp[0]["learner"]["episodes"] == 3 and evals[0]["learner"]["episodes"] == 2
        for e in evals:  # the actual sampler is evaluated too whenever it differs from the learner
            assert ("sampler" in e) == (lag > 0 and e["tag"] != "final_precision")
        assert sum(e["learner"]["transitions"] + e.get("sampler", {}).get("transitions", 0) for e in evals) == \
            evals[-1]["eval_steps"]
    for b in record_batches:
        assert np.all(b.episode_seed < TRAIN_SEED_MAX)  # training seeds disjoint from eval/gate seed ranges
    cfg = resolve_run_config(plan, RunSpec("x", "t", "b", task, "tis", 1))
    assert min(cfg["eval_env_seeds"] + cfg["final_eval_env_seeds"]) >= plan["seeds"]["eval_env_seed_base"]
    assert not set(cfg["eval_env_seeds"]) & set(cfg["final_eval_env_seeds"])
