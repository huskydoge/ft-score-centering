"""Common Monte Carlo trainer for the matched actors PG / SC / TIS / TIS-SC (+ IS oracle).

Per round k (PROPOSAL.md 6.3, 6.5):
  1. sampler = frozen snapshot theta_{max(0,k-L)} (+ optional distortion); B complete episodes.
  2. G = finite-horizon MC return-to-go (no bootstrap at H); b = V_pre(s, t) cached
     *before* critic fitting; A = G - b, detached.
  3. One actor step on
        L = -(1 / (B Z_H)) sum_i sum_t gamma^t A_it [w_it log p(a_it|s_it) - C_w(s_it)]
     with Adam, max-grad-norm clipping.  Identical for all variants except (w, C_w).
  4. Critic fits the batch MC returns (epochs x minibatch), separate parameters.
"""

from __future__ import annotations

import math
import time

import numpy as np
import torch

from .diagnostics import kl_summary, params_vector
from .estimators import (categorical_actor_terms, categorical_entropy, categorical_kl, ess, gaussian_actor_terms,
                         gaussian_entropy, gaussian_kl, quantiles)
from .harness import BaseTrainer
from .rollouts import (BehaviorPolicy, Distortion, SnapshotRing, calibrate_categorical_distortion, collect_episodes,
                       discounted_returns)
from .utils import discount_sum


def probe_states(task: dict, n: int = 256, seed: int = 4242) -> np.ndarray:
    """Fixed task-level probe states (uniform-random behaviour on fixed seeds) for distortion calibration."""
    from .envs import make_batch_env

    env = make_batch_env(task, 8)
    rng = np.random.default_rng(seed)
    states, ep = [], 0
    while sum(len(x) for x in states) < 4 * n:
        obs = env.reset([seed + 8 * ep + i for i in range(8)])
        ep += 1
        while env.active.any():
            states.append(obs[env.active])
            if env.action_kind == "discrete":
                a = rng.integers(0, env.n_actions, size=8)
            else:
                a = rng.uniform(env.action_low, env.action_high, size=(8, env.act_dim))
            obs, *_ = env.step(a)
    S = np.concatenate(states, 0)
    return S[np.linspace(0, len(S) - 1, n).astype(int)]


class MCTrainer(BaseTrainer):
    trainer_name = "mc_matched"

    def setup_algo(self) -> None:
        c = self.cfg
        self.weight_kind = c["weight"]
        self.use_sc = bool(c["sc"])
        self.cap = float(c["tis_cap"])
        self.aux_k = int(c["aux_k"])
        self.ent_coef = float(c.get("entropy_coef", 0.0))
        self.return_scale = float(c.get("return_scale", 1.0))
        self.max_grad_norm = c.get("actor_max_grad_norm")
        self.Z_H = discount_sum(self.gamma, self.H)
        self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=float(c["actor_lr"]))
        self.critic_opt = torch.optim.Adam(self.critic.parameters(), lr=float(c["critic_lr"]))
        self.ring = SnapshotRing(self.spec.lag)
        self.ring.push(0, self.actor)
        self.distortion = None
        self.probe = None
        if self.spec.distortion_kl:
            g = self.streams["distortion"]
            if self.actor.kind == "categorical":
                d = g.standard_normal(self.env.n_actions)
                d -= d.mean()
                self.distortion = Distortion(float(self.spec.distortion_kl), d / np.linalg.norm(d))
                self.probe = probe_states(self.task)
            else:
                d = g.standard_normal(self.env.act_dim)
                alpha = math.sqrt(2.0 * float(self.spec.distortion_kl))
                self.distortion = Distortion(float(self.spec.distortion_kl), d / np.linalg.norm(d), alpha)
        save_rounds = {0, int(self.cfg["rounds"]) // 2, int(self.cfg["rounds"]) - 1}
        self.save_rollout_rounds = save_rounds if not self.task.get("variable_length") else {0}

    # -- behaviour -----------------------------------------------------------
    def make_behavior(self) -> BehaviorPolicy:
        snap = self.ring.sampler_snapshot()
        if self.distortion is not None and self.actor.kind == "categorical":
            self.distortion.alpha = calibrate_categorical_distortion(
                self.actor, snap.state, self.probe, self.distortion.direction, self.distortion.target_kl)
        return BehaviorPolicy(self.actor, snap, self.distortion)

    def sampler_for_eval(self):
        if self.spec.lag == 0 and self.distortion is None:
            return None
        return self.make_behavior()

    # -- one round -----------------------------------------------------------
    def train_round(self) -> dict:
        dev = self.device
        t0 = time.time()
        behavior = self.make_behavior()
        seeds, ids = self.next_episode_seeds(self.B)
        batch = collect_episodes(self.env, behavior, seeds, self.streams["rollout"], ids)
        n_tr = batch.n_transitions
        self.env_steps += n_tr
        self.res.train_transitions += n_tr
        if self.round in self.save_rollout_rounds:
            (self.run_dir / "rollouts").mkdir(exist_ok=True)
            batch.save_npz(self.run_dir / "rollouts" / f"round_{self.round:05d}.npz")
        t_collect = time.time() - t0

        v = batch.valid
        G_np = discounted_returns(batch.reward / self.return_scale, v, self.gamma)
        obs = torch.as_tensor(batch.obs[v], device=dev)
        G = torch.as_tensor(G_np[v], dtype=torch.float32, device=dev)
        tt = torch.as_tensor(batch.t[v], dtype=torch.float32, device=dev)
        with torch.no_grad():
            if self.round == 0 and self.cfg.get("critic_bias_init") == "first_batch_mean":
                # ablation option (default off): shift the critic output so its mean prediction on the first batch
                # equals that batch's mean MC return-to-go, removing the initial baseline residual
                self.critic.net[-1].bias += G.mean() - self.critic(obs).mean()
            b = self.critic(obs)  # baseline cached before this batch's critic fitting
        A = (G - b).detach()
        coef = (self.gamma ** tt) * A / (self.B * self.Z_H)

        params = [p for p in self.actor.parameters()]
        old_vec = params_vector(self.actor)
        t1 = time.time()
        if self.actor.kind == "categorical":
            logp = self.actor(obs)
            logq = torch.as_tensor(batch.logq[v], dtype=torch.float32, device=dev)
            acts = torch.as_tensor(batch.action[v], device=dev)
            terms = categorical_actor_terms(logp, logq, acts, self.weight_kind, self.use_sc, self.cap)
            entropy = categorical_entropy(logp)
            with torch.no_grad():
                # diagnostics in float64 from the stored float64 behaviour log-probs (float32 can go negative)
                logq64 = torch.as_tensor(batch.logq[v], dtype=torch.float64, device=dev)
                logp64 = torch.log_softmax(self.actor.net(obs).detach().double(), -1)
                kl_qp = categorical_kl(logq64, logp64)
                kl_pq = categorical_kl(logp64, logq64)
        else:
            mu, ls = self.actor(obs)
            mu_q = torch.as_tensor(batch.mu_q[v], dtype=torch.float32, device=dev)
            ls_q = torch.as_tensor(batch.log_std_q[v], dtype=torch.float32, device=dev)
            u = torch.as_tensor(batch.latent[v], dtype=torch.float32, device=dev)
            aux = None
            if self.use_sc and self.weight_kind == "tis":
                ta = time.time()
                eps = self.streams["aux"].standard_normal((obs.shape[0], self.aux_k, self.env.act_dim))
                aux = torch.as_tensor(eps, dtype=torch.float32, device=dev)
                aux_draw_s = time.time() - ta
            terms = gaussian_actor_terms(mu, ls, mu_q, ls_q, u, self.weight_kind, self.use_sc, self.cap, aux)
            entropy = gaussian_entropy(ls)
            with torch.no_grad():
                mq64 = torch.as_tensor(batch.mu_q[v], dtype=torch.float64, device=dev)
                lq64 = torch.as_tensor(batch.log_std_q[v], dtype=torch.float64, device=dev)
                kl_qp = gaussian_kl(mq64, lq64, mu.detach().double(), ls.detach().double())
                kl_pq = gaussian_kl(mu.detach().double(), ls.detach().double(), mq64, lq64)

        main_loss = -(coef * terms.main).sum()
        corr_loss = (coef * terms.correction).sum()
        ent_loss = -self.ent_coef * entropy.mean()
        g_main = torch.autograd.grad(main_loss, params, retain_graph=True, allow_unused=True)
        g_main = [torch.zeros_like(p) if g is None else g for g, p in zip(g_main, params)]
        t_corr = time.time()
        if self.use_sc and terms.correction.requires_grad:
            g_corr = torch.autograd.grad(corr_loss, params, retain_graph=True, allow_unused=True)
            g_corr = [torch.zeros_like(p) if g is None else g for g, p in zip(g_corr, params)]
        else:
            g_corr = [torch.zeros_like(p) for p in params]
        corr_grad_s = time.time() - t_corr
        if self.ent_coef != 0.0:
            g_ent = torch.autograd.grad(ent_loss, params, allow_unused=True)
            g_ent = [torch.zeros_like(p) if g is None else g for g, p in zip(g_ent, params)]
        else:
            g_ent = [torch.zeros_like(p) for p in params]
        total = [a + b_ + c for a, b_, c in zip(g_main, g_corr, g_ent)]
        flat_main = torch.cat([g.flatten() for g in g_main])
        flat_corr = torch.cat([g.flatten() for g in g_corr])
        flat_tot = torch.cat([g.flatten() for g in total])
        raw_norm = float(flat_tot.norm())
        scale = 1.0
        if self.max_grad_norm is not None:
            scale = min(1.0, float(self.max_grad_norm) / (raw_norm + 1e-6))
        for p, g in zip(params, total):
            p.grad = g * scale
        self.actor_opt.step()
        self.actor_opt.zero_grad(set_to_none=True)
        actor_seconds = time.time() - t1
        step_norm = float((params_vector(self.actor) - old_vec).norm())

        # step KL on batch states (old learner -> new learner)
        with torch.no_grad():
            if self.actor.kind == "categorical":
                step_kl = categorical_kl(logp.detach(), self.actor(obs)).mean()
            else:
                mu2, ls2 = self.actor(obs)
                step_kl = gaussian_kl(mu.detach(), ls.detach(), mu2, ls2).mean()

        # critic fitting on MC returns (after the actor used the cached baseline)
        t2 = time.time()
        value_pre = float(((b - G) ** 2).mean())
        var_G = float(G.var()) if G.numel() > 1 else float("nan")
        N = obs.shape[0]
        mb = int(self.cfg["critic_minibatch"])
        for _ in range(int(self.cfg["critic_epochs"])):
            perm = torch.as_tensor(self.streams["critic"].permutation(N), device=dev)
            for s in range(0, N, mb):
                idx = perm[s:s + mb]
                loss = ((self.critic(obs[idx]) - G[idx]) ** 2).mean()
                self.critic_opt.zero_grad(set_to_none=True)
                loss.backward()
                if self.cfg.get("critic_max_grad_norm"):
                    torch.nn.utils.clip_grad_norm_(self.critic.parameters(), float(self.cfg["critic_max_grad_norm"]))
                self.critic_opt.step()
        with torch.no_grad():
            value_post = float(((self.critic(obs) - G) ** 2).mean())
        critic_seconds = time.time() - t2

        self.ring.push(self.round + 1, self.actor)

        ratio = terms.ratio
        clip_mass = float((ratio > self.cap).double().mean())
        ep_ret = (batch.reward * v).sum(1)
        disc0 = G_np[:, 0] * self.return_scale
        m = {
            "trainer": self.trainer_name, "method": self.spec.method, "weight": self.weight_kind, "sc": self.use_sc,
            "realized_lag": self.round - behavior.version, "behavior_version": behavior.version,
            "snapshot_hash": behavior.hash, "batch_transitions": n_tr,
            **kl_summary("kl_q_p", kl_qp), **kl_summary("kl_p_q", kl_pq),
            "ratio_quantiles": quantiles(ratio), "ratio_mean": float(ratio.double().mean()),
            "ess_raw": ess(ratio), "ess_weight": ess(terms.weight), "ess_n": int(ratio.numel()),
            "clip_fraction": clip_mass,
            "actor_grad_norm": raw_norm, "main_grad_norm": float(flat_main.norm()),
            "correction_grad_norm": float(flat_corr.norm()),
            "main_corr_cos": _cos(flat_main, flat_corr), "grad_clip_scale": scale,
            "actor_step_norm": step_norm, "step_kl": float(step_kl),
            "value_loss": value_post, "value_loss_pre": value_pre,
            "explained_var_pre": (1.0 - value_pre / var_G) if var_G and var_G > 0 else float("nan"),
            "adv_mean": float(A.mean()), "adv_std": float(A.std()) if A.numel() > 1 else 0.0,
            "entropy": float(entropy.detach().mean()),
            "support_gap_mean": float(terms.support_gap.double().mean()),
            "support_gap_max": float(terms.support_gap.double().max()),
            "batch_undisc_return": float(ep_ret.mean()), "batch_disc_return": float(disc0.mean()),
            "collect_seconds": t_collect, "actor_seconds": actor_seconds, "critic_seconds": critic_seconds,
        }
        if self.actor.kind == "gaussian":
            m["log_std_mean"] = float(self.actor.log_std.detach().mean())
            m["log_std_at_bound"] = self.actor.log_std_at_bound()
            if self.use_sc and self.weight_kind == "tis":
                m["aux_draw_seconds"] = aux_draw_s
                m["aux_k"] = self.aux_k
                m["aux_tensor_bytes"] = int(obs.shape[0] * self.aux_k * self.env.act_dim * 4)
        if self.use_sc:
            m["correction_grad_seconds"] = corr_grad_s  # backward through the centre (incl. aux densities)
        if self.distortion is not None:
            m["distortion_alpha"] = self.distortion.alpha
            m["distortion_target_kl"] = self.distortion.target_kl
        return m

    # -- state ---------------------------------------------------------------
    def algo_state(self) -> dict:
        return {"actor_opt": self.actor_opt.state_dict(), "critic_opt": self.critic_opt.state_dict(),
                "ring": self.ring.state_dict(),
                "distortion": None if self.distortion is None else self.distortion.to_dict()}

    def load_algo_state(self, d: dict) -> None:
        self.actor_opt.load_state_dict(d["actor_opt"])
        self.critic_opt.load_state_dict(d["critic_opt"])
        self.ring.load_state_dict(d["ring"])
        if d["distortion"] is not None:
            self.distortion.alpha = d["distortion"]["alpha"]


def _cos(a: torch.Tensor, b: torch.Tensor) -> float:
    na, nb = float(a.norm()), float(b.norm())
    if na == 0.0 or nb == 0.0:
        return float("nan")
    return float((a @ b) / (na * nb))
