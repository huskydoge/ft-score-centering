"""Native PPO reference (Schulman et al. 2017) on the shared harness.

Follows the CleanRL ``ppo.py`` / ``ppo_continuous_action.py`` update (implementation details
of the CleanRL PPO guide), with the project's environments, actor/critic architectures and
finite-horizon convention:

* fresh on-policy only: every batch is B complete episodes from the current learner snapshot
  (SnapshotRing with lag 0); a lag or sampler distortion raises.  No PPO+SC: the clipped
  surrogate gates gradients by the sign of A and has no derived SC counterpart (PROPOSAL 7).
* GAE(gamma, lambda) on complete episodes with no bootstrap at objective terminals
  (end of H or true termination); returns = advantages + values (CleanRL).
* surrogate  -min(ratio A, clip(ratio, 1-eps, 1+eps) A)  with per-minibatch advantage
  normalisation if norm_adv; value clipping if clip_vloss; entropy bonus ent_coef.
  The old log-probs are the *recorded* behavior log-probs (latent density for tanh-Gaussian,
  so the tanh Jacobian cancels in the ratio); entropy is that of the latent Gaussian.
* one Adam(lr, eps=1e-5) over actor + critic parameters (separate networks), loss
  pg_loss - ent_coef * entropy + vf_coef * v_loss, global grad-norm clipping max_grad_norm,
  linear lr annealing over the run's rounds if anneal_lr (step-based for variable-length tasks),
  update_epochs x num_minibatches shuffled with the 'critic' RNG stream, optional target_kl.

Deviations from CleanRL, kept so the reference shares the comparable env/policy components:
episode batches are complete episodes (not fixed num_steps with truncation), minibatches are
np.array_split of the permutation (exactly `minibatches` per epoch even when N is not
divisible), rewards are divided by the shared fixed return_scale (1.0 by default), and the
continuous recipe's NormalizeObservation / NormalizeReward / action clipping wrappers are not
used (actions are tanh-squashed, observation preprocessing is shared with the matched trainer).
"""

from __future__ import annotations

import math
import time

import numpy as np
import torch

from .config import ConfigError
from .diagnostics import kl_summary, params_vector
from .estimators import (SupportError, categorical_entropy, categorical_kl, ess, gaussian_entropy, gaussian_kl,
                         gaussian_logprob, quantiles)
from .harness import BaseTrainer
from .rollouts import BehaviorPolicy, SnapshotRing, collect_episodes, discounted_returns
from .train_vtrace import check_episode_layout

PPO_KEYS = ("lr", "anneal_lr", "gae_lambda", "epochs", "minibatches", "clip", "clip_vloss", "ent_coef", "vf_coef",
            "max_grad_norm", "norm_adv")


# ----------------------------------------------------------------------------
# Pure pieces
# ----------------------------------------------------------------------------


def gae_advantages(reward: np.ndarray, value: np.ndarray, valid: np.ndarray, objective_terminal: np.ndarray,
                   gamma: float, lam: float) -> tuple[np.ndarray, np.ndarray]:
    """Batch-major [B, H] GAE on complete episodes; (advantages, returns), zero on padding.

    delta_t = r_t + gamma (1 - term_t) V(s_{t+1}) - V(s_t),  A_t = delta_t + gamma lam (1 - term_t) A_{t+1},
    term_t = objective terminal (no bootstrap); returns = A + V.
    """
    check_episode_layout(valid, objective_terminal)
    valid = np.asarray(valid, dtype=bool)
    reward = np.where(valid, np.asarray(reward, dtype=np.float64), 0.0)
    value = np.where(valid, np.asarray(value, dtype=np.float64), 0.0)
    nonterm = (valid & ~np.asarray(objective_terminal, dtype=bool)).astype(np.float64)
    next_value = np.zeros_like(value)
    next_value[:, :-1] = value[:, 1:]
    B, H = reward.shape
    adv = np.zeros((B, H))
    last = np.zeros(B)
    for t in range(H - 1, -1, -1):
        delta = reward[:, t] + gamma * nonterm[:, t] * next_value[:, t] - value[:, t]
        last = np.where(valid[:, t], delta + gamma * lam * nonterm[:, t] * last, 0.0)
        adv[:, t] = last
    return adv, np.where(valid, adv + value, 0.0)


def clipped_surrogate_loss(new_logp: torch.Tensor, old_logp: torch.Tensor, adv: torch.Tensor,
                           clip: float) -> torch.Tensor:
    """Per-sample PPO policy loss max(-A ratio, -A clip(ratio, 1-eps, 1+eps)); A and old_logp detached."""
    ratio = (new_logp - old_logp.detach()).exp()
    adv = adv.detach()
    return torch.max(-adv * ratio, -adv * torch.clamp(ratio, 1.0 - clip, 1.0 + clip))


def ppo_value_loss(new_v: torch.Tensor, old_v: torch.Tensor, returns: torch.Tensor, clip: float,
                   clip_vloss: bool) -> torch.Tensor:
    """CleanRL value loss: 0.5 * mean of (clipped) squared error to the GAE returns."""
    unclipped = (new_v - returns) ** 2
    if not clip_vloss:
        return 0.5 * unclipped.mean()
    v_clipped = old_v + torch.clamp(new_v - old_v, -clip, clip)
    return 0.5 * torch.max(unclipped, (v_clipped - returns) ** 2).mean()


def explained_variance(y_pred: np.ndarray, y_true: np.ndarray) -> float:
    var_y = float(np.var(y_true))
    return float("nan") if var_y == 0 else 1.0 - float(np.var(y_true - y_pred)) / var_y


# ----------------------------------------------------------------------------
# Trainer
# ----------------------------------------------------------------------------


class PPOTrainer(BaseTrainer):
    trainer_name = "ppo_native"

    def setup_algo(self) -> None:
        c = self.cfg
        if self.spec.lag != 0:
            raise ValueError(f"PPO reference is fresh on-policy; lag must be 0 (got {self.spec.lag})")
        if self.spec.distortion_kl:
            raise ValueError("PPO reference is fresh on-policy; sampler distortion is not allowed")
        if c.get("sc"):
            raise ValueError("PPO+SC is not implemented: there is no derived SC form of the clipped surrogate")
        missing = [k for k in PPO_KEYS if k not in c]
        if missing:
            raise ConfigError(f"methods.ppo.{self.spec.task} is missing {missing}")
        self.lr = float(c["lr"])
        self.clip = float(c["clip"])
        self.n_mb = int(c["minibatches"])
        self.epochs = int(c["epochs"])
        self.target_kl = c.get("target_kl")
        self.return_scale = float(c.get("return_scale", 1.0))
        self.params = list(self.actor.parameters()) + list(self.critic.parameters())
        self.opt = torch.optim.Adam(self.params, lr=self.lr, eps=1e-5)
        self.ring = SnapshotRing(0)
        self.ring.push(0, self.actor)
        rounds = int(c["rounds"])
        self.save_rollout_rounds = {0, rounds // 2, rounds - 1} if not self.task.get("variable_length") else {0}

    def lr_now(self) -> float:
        """CleanRL linear annealing: frac = 1 - (iteration - 1) / num_iterations with iteration = round + 1."""
        if not self.cfg["anneal_lr"]:
            return self.lr
        if self.task.get("variable_length"):
            frac = 1.0 - self.env_steps / float(self.cfg["nominal_steps"])
        else:
            frac = 1.0 - self.round / float(self.cfg["rounds"])
        return frac * self.lr

    def _policy(self, obs, acts=None, u=None):
        """(log-prob of the taken (latent) action, entropy, distribution params) under the current actor."""
        if self.actor.kind == "categorical":
            logp_all = self.actor(obs)
            return logp_all.gather(-1, acts[:, None]).squeeze(-1), categorical_entropy(logp_all), (logp_all,)
        mu, ls = self.actor(obs)
        return gaussian_logprob(u, mu, ls), gaussian_entropy(ls), (mu, ls)

    def _kl(self, d_from, d_to) -> torch.Tensor:
        if self.actor.kind == "categorical":
            return categorical_kl(d_from[0], d_to[0])
        return gaussian_kl(d_from[0], d_from[1], d_to[0], d_to[1])

    # -- one round -----------------------------------------------------------
    def train_round(self) -> dict:
        dev = self.device
        t0 = time.time()
        lr = self.lr_now()
        for g in self.opt.param_groups:
            g["lr"] = lr
        behavior = BehaviorPolicy(self.actor, self.ring.sampler_snapshot())
        if behavior.version != self.round:
            raise RuntimeError("PPO sampler is not the current learner snapshot")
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
        obs = torch.as_tensor(batch.obs[v], device=dev)
        N = obs.shape[0]
        if self.cfg["norm_adv"] and N < 2 * self.n_mb:
            raise ValueError(f"batch of {N} transitions too small for {self.n_mb} normalised minibatches")
        acts = u = None
        if self.actor.kind == "categorical":
            acts = torch.as_tensor(batch.action[v], device=dev)
            beh = (torch.as_tensor(batch.logq[v], dtype=torch.float32, device=dev),)
        else:
            u = torch.as_tensor(batch.latent[v], dtype=torch.float32, device=dev)
            beh = (torch.as_tensor(batch.mu_q[v], dtype=torch.float32, device=dev),
                   torch.as_tensor(batch.log_std_q[v], dtype=torch.float32, device=dev))
        old_logp = torch.as_tensor(batch.behavior_logp[v], dtype=torch.float32, device=dev)

        with torch.no_grad():
            V = self.critic(obs)
            logp0, ent0, d0 = self._policy(obs, acts, u)
            kl_qp, kl_pq = self._kl(beh, d0), self._kl(d0, beh)
        if not bool(torch.isfinite(logp0).all()):
            raise SupportError("learner assigns zero probability to a sampled behavior action")
        ratio0 = (logp0 - old_logp).exp()
        values = np.zeros(v.shape)
        values[v] = V.double().cpu().numpy()
        rew = batch.reward / self.return_scale
        adv_np, ret_np = gae_advantages(rew, values, v, batch.objective_terminal, self.gamma,
                                        float(self.cfg["gae_lambda"]))
        adv = torch.as_tensor(adv_np[v], dtype=torch.float32, device=dev)
        ret = torch.as_tensor(ret_np[v], dtype=torch.float32, device=dev)

        t1 = time.time()
        old_vec = params_vector(self.actor)
        actor_params = list(self.actor.parameters())
        clipfracs, approx_kls, old_approx_kls, pg_losses, v_losses, ents = [], [], [], [], [], []
        actor_gns, critic_gns, total_gns = [], [], []
        n_updates, epochs_done = 0, 0
        approx_kl = 0.0
        for epoch in range(self.epochs):
            perm = self.streams["critic"].permutation(N)
            for mb in np.array_split(perm, self.n_mb):
                idx = torch.as_tensor(mb, device=dev)
                new_logp, entropy, _ = self._policy(obs[idx], None if acts is None else acts[idx],
                                                    None if u is None else u[idx])
                logratio = new_logp - old_logp[idx]
                ratio = logratio.exp()
                with torch.no_grad():
                    old_approx_kls.append(float((-logratio).mean()))
                    approx_kl = float(((ratio - 1.0) - logratio).mean())
                    approx_kls.append(approx_kl)
                    clipfracs.append(float(((ratio - 1.0).abs() > self.clip).float().mean()))
                mb_adv = adv[idx]
                if self.cfg["norm_adv"]:
                    mb_adv = (mb_adv - mb_adv.mean()) / (mb_adv.std() + 1e-8)
                pg_loss = clipped_surrogate_loss(new_logp, old_logp[idx], mb_adv, self.clip).mean()
                v_loss = ppo_value_loss(self.critic(obs[idx]), V[idx], ret[idx], self.clip, bool(self.cfg["clip_vloss"]))
                ent = entropy.mean()
                loss = pg_loss - float(self.cfg["ent_coef"]) * ent + float(self.cfg["vf_coef"]) * v_loss
                if not bool(torch.isfinite(loss)):
                    raise FloatingPointError(f"non-finite PPO loss at round {self.round} epoch {epoch}")
                self.opt.zero_grad(set_to_none=True)
                loss.backward()
                actor_gns.append(float(torch.cat([p.grad.flatten() for p in actor_params if p.grad is not None]).norm()))
                critic_gns.append(float(torch.cat([p.grad.flatten() for p in self.critic.parameters()
                                                   if p.grad is not None]).norm()))
                gn = float(torch.nn.utils.clip_grad_norm_(self.params, float(self.cfg["max_grad_norm"])))
                if not math.isfinite(gn):
                    raise FloatingPointError(f"non-finite PPO gradient at round {self.round} epoch {epoch}")
                total_gns.append(gn)
                self.opt.step()
                n_updates += 1
                pg_losses.append(float(pg_loss.detach()))
                v_losses.append(float(v_loss.detach()))
                ents.append(float(ent.detach()))
            epochs_done += 1
            if self.target_kl is not None and approx_kl > float(self.target_kl):
                break
        self.opt.zero_grad(set_to_none=True)
        update_seconds = time.time() - t1
        step_norm = float((params_vector(self.actor) - old_vec).norm())

        with torch.no_grad():
            logp1, _, d1 = self._policy(obs, acts, u)
            step_kl = self._kl(d0, d1).mean()
            ratio1 = (logp1 - old_logp).exp()
            value_post = float(((self.critic(obs) - ret) ** 2).mean())
        value_pre = float(((V - ret) ** 2).mean())
        self.ring.push(self.round + 1, self.actor)

        G = discounted_returns(batch.reward, v, self.gamma)
        ep_ret = (batch.reward * v).sum(1)
        mean = lambda x: float(np.mean(x))  # noqa: E731
        m = {
            "trainer": self.trainer_name, "method": self.spec.method, "native": True,
            "realized_lag": self.round - behavior.version, "behavior_version": behavior.version,
            "snapshot_hash": behavior.hash, "batch_transitions": n_tr, "lr": lr,
            **kl_summary("kl_q_p", kl_qp), **kl_summary("kl_p_q", kl_pq),
            # pre-update learner / behavior (on-policy: ~1 up to float32 rounding)
            "ratio_quantiles": quantiles(ratio0), "ess_raw": ess(ratio0), "ess_n": int(N),
            "pre_ratio_max_abs_dev": float((ratio0 - 1.0).abs().max()),
            # post-update learner / behavior
            "post_ratio_quantiles": quantiles(ratio1), "post_ess_raw": ess(ratio1),
            "clipfrac": mean(clipfracs), "clip_fraction": mean(clipfracs),
            "approx_kl": approx_kl, "approx_kl_mean": mean(approx_kls), "old_approx_kl": old_approx_kls[-1],
            "actor_grad_norm": mean(actor_gns), "critic_grad_norm": mean(critic_gns), "grad_norm": mean(total_gns),
            "grad_clip_scale": mean([min(1.0, float(self.cfg["max_grad_norm"]) / (g + 1e-6)) for g in total_gns]),
            "grad_clip_fraction": mean([g > float(self.cfg["max_grad_norm"]) for g in total_gns]),
            "n_updates": n_updates, "epochs_done": epochs_done,
            "actor_step_norm": step_norm, "step_kl": float(step_kl),
            "pg_loss": mean(pg_losses), "v_loss": mean(v_losses),
            "value_loss": value_post, "value_loss_pre": value_pre,
            "explained_variance": explained_variance(values[v], ret_np[v]),
            "adv_mean": float(adv.mean()), "adv_std": float(adv.std()) if N > 1 else 0.0,
            "entropy": float(ent0.mean()), "entropy_mb_mean": mean(ents),
            "batch_undisc_return": float(ep_ret.mean()), "batch_disc_return": float(G[:, 0].mean()),
            "collect_seconds": t_collect, "update_seconds": update_seconds,
        }
        if self.actor.kind == "gaussian":
            m["log_std_mean"] = float(self.actor.log_std.detach().mean())
            m["log_std_at_bound"] = self.actor.log_std_at_bound()
        return m

    # -- state ---------------------------------------------------------------
    def algo_state(self) -> dict:
        return {"opt": self.opt.state_dict(), "ring": self.ring.state_dict()}

    def load_algo_state(self, d: dict) -> None:
        self.opt.load_state_dict(d["opt"])
        self.ring.load_state_dict(d["ring"])
