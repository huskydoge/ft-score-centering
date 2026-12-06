"""V-trace reference trainer (Espeholt et al. 2018, IMPALA) on the shared harness.

Targets follow deepmind/scalable_agent ``vtrace.from_importance_weights``
(time-major), extended with the paper's trace coefficient c_t = lambda * min(c_bar, rho_t):

    rho_t        = pi(a_t|x_t) / mu(a_t|x_t)      learner vs the *recorded* behavior probability
    rho_bar_t    = min(rho_bar, rho_t),   c_t = lambda * min(c_bar, rho_t)
    delta_t      = rho_bar_t (r_t + gamma_t V(x_{t+1}) - V(x_t))
    v_s - V(x_s) = delta_s + gamma_s c_s (v_{s+1} - V(x_{s+1}))           (backward recursion)
    pg_adv_s     = min(pg_rho_bar, rho_s) (r_s + gamma_s v_{s+1} - V(x_s))

gamma_t = gamma, except 0 at objective terminals (end of horizon H or true termination),
and the value after an episode end is 0: the finite-horizon convention of the matched
trainer (PROPOSAL.md 6.4), not the continuing-task truncation bootstrap.  pg_rho_bar
defaults to rho_bar.  V is the current critic *before* this batch's fitting; every target
is detached.  For the tanh-Gaussian actor rho is computed on the latent u (the shared
tanh Jacobian cancels).

Per round k: sampler theta_{max(0,k-L)} from the SnapshotRing exactly as train_mc, B complete
episodes, then one actor Adam step (actor_lr, actor_max_grad_norm) on the native loss

    L_actor = -mean_valid[pg_adv_s log pi(a_s|x_s)] - entropy_coef * mean_valid[entropy]

i.e. a plain mean over valid transitions with **no gamma^t weighting and no 1/Z_H**
(unlike the matched MC trainer).  The critic, with its own parameters, regresses v_s with
the shared recipe (critic_epochs x critic_minibatch, critic_lr, MSE).

Exploratory V-trace SC (cfg ``sc: true``, default false; not part of the native reference).
Only the actor term changes; critic targets are identical.  Since pg_adv_s already contains
the clipped ratio, the SC actor uses the *unweighted* detached advantage

    A_s = r_s + gamma_s v_{s+1} - V(x_s) = pg_adv_s / min(pg_rho_bar, rho_s)

(returned directly as ``q_minus_v``, so nothing is divided) inside the estimators'
weighted SC surrogate with weight 'tis' and cap pg_rho_bar:

    L_actor = -mean_valid[ A_s (w_s log pi(a_s|x_s) - C_w(x_s)) ],   w_s = min(rho_s, pg_rho_bar),

so the ratio enters exactly once (through w) and the update is A (w z - m_w); dropping C_w
gives back the native gradient pg_adv z.  Without a cap (pg_rho_bar None/inf) w = rho,
m_rho = 0 and SC is a no-op.  This is a diagnostic variant, not a derived V-trace extension.

Metric notes: clip_fraction = P(rho > rho_bar), c_clip_fraction = P(rho > c_bar);
ratio_quantiles / ess_raw use the raw rho of the update; vs_mc_abs_diff_mean = mean |v_s - G_s|.
"""

from __future__ import annotations

import math
import time
from typing import NamedTuple

import numpy as np
import torch

from .config import inf_float
from .diagnostics import kl_summary, params_vector
from .estimators import (SupportError, categorical_actor_terms, categorical_entropy, categorical_kl, ess,
                         gaussian_actor_terms, gaussian_entropy, gaussian_kl, gaussian_logprob, quantiles)
from .harness import BaseTrainer
from .rollouts import BehaviorPolicy, SnapshotRing, collect_episodes, discounted_returns

# ----------------------------------------------------------------------------
# Pure V-trace targets
# ----------------------------------------------------------------------------


class VTraceReturns(NamedTuple):
    vs: np.ndarray               # v_s value targets
    pg_advantages: np.ndarray    # min(pg_rho_bar, rho_s) * q_minus_v
    q_minus_v: np.ndarray        # r_s + gamma_s v_{s+1} - V(x_s) (before the pg ratio weight)
    clipped_rhos: np.ndarray     # min(rho_bar, rho)
    clipped_pg_rhos: np.ndarray  # min(pg_rho_bar, rho)
    cs: np.ndarray               # lambda * min(c_bar, rho)


def _clip(rhos: np.ndarray, threshold: float | None) -> np.ndarray:
    return rhos if threshold is None else np.minimum(float(threshold), rhos)


def vtrace_targets(log_rhos, discounts, rewards, values, bootstrap_value, rho_bar: float | None = 1.0,
                   c_bar: float | None = 1.0, lam: float = 1.0, pg_rho_bar: float | None = 1.0) -> VTraceReturns:
    """V-trace from log importance weights; time-major [T, ...] float64 (scalable_agent semantics).

    discounts[t] multiplies the value of step t+1 (0 at an episode end); bootstrap_value [...]
    is V(x_T) after the last step.  A threshold of None disables that clipping.  With c_bar=1,
    lam=1 this is exactly from_importance_weights(clip_rho_threshold=rho_bar,
    clip_pg_rho_threshold=pg_rho_bar).  log_rho = -inf (learner prob 0) is allowed (weight 0);
    NaN or +inf (behavior prob 0 for a taken action) raises SupportError.
    """
    log_rhos = np.asarray(log_rhos, dtype=np.float64)
    discounts = np.asarray(discounts, dtype=np.float64)
    rewards = np.asarray(rewards, dtype=np.float64)
    values = np.asarray(values, dtype=np.float64)
    bootstrap_value = np.asarray(bootstrap_value, dtype=np.float64)
    if not (log_rhos.shape == discounts.shape == rewards.shape == values.shape) or log_rhos.ndim < 1:
        raise ValueError("log_rhos, discounts, rewards, values must share a time-major shape [T, ...]")
    if bootstrap_value.shape != values.shape[1:]:
        raise ValueError("bootstrap_value must have shape values.shape[1:]")
    if np.isnan(log_rhos).any() or np.isposinf(log_rhos).any():
        raise SupportError("non-finite log importance weight (NaN or behavior probability 0)")
    rhos = np.exp(log_rhos)
    clipped_rhos = _clip(rhos, rho_bar)
    cs = float(lam) * _clip(rhos, c_bar)
    values_tp1 = np.concatenate([values[1:], bootstrap_value[None]], axis=0)
    deltas = clipped_rhos * (rewards + discounts * values_tp1 - values)
    vs_minus_v = np.empty_like(values)
    acc = np.zeros_like(bootstrap_value)
    for t in range(values.shape[0] - 1, -1, -1):
        acc = deltas[t] + discounts[t] * cs[t] * acc
        vs_minus_v[t] = acc
    vs = vs_minus_v + values
    vs_tp1 = np.concatenate([vs[1:], bootstrap_value[None]], axis=0)
    q_minus_v = rewards + discounts * vs_tp1 - values
    clipped_pg_rhos = _clip(rhos, pg_rho_bar)
    return VTraceReturns(vs, clipped_pg_rhos * q_minus_v, q_minus_v, clipped_rhos, clipped_pg_rhos, cs)


def check_episode_layout(valid: np.ndarray, objective_terminal: np.ndarray) -> None:
    """Batch-major [B, H]: each row is one episode occupying a prefix, ending in exactly one objective terminal."""
    valid = np.asarray(valid, dtype=bool)
    obj = np.asarray(objective_terminal, dtype=bool)
    if (obj & ~valid).any():
        raise ValueError("objective terminal on a padding step")
    if (valid[:, 1:] & ~valid[:, :-1]).any():
        raise ValueError("valid steps must form a prefix of each row (one complete episode per row)")
    last = valid.sum(1) - 1
    expect = np.zeros_like(obj)
    rows = np.nonzero(last >= 0)[0]
    expect[rows, last[rows]] = True
    if not np.array_equal(obj, expect):
        raise ValueError("objective_terminal must mark exactly the last valid step of each episode")


def batch_vtrace_targets(reward: np.ndarray, valid: np.ndarray, objective_terminal: np.ndarray,
                         values: np.ndarray, log_rhos: np.ndarray, gamma: float, rho_bar: float | None = 1.0,
                         c_bar: float | None = 1.0, lam: float = 1.0,
                         pg_rho_bar: float | None = 1.0) -> VTraceReturns:
    """Batch-major [B, H] adapter: gamma_t = gamma * (1 - objective_terminal_t), zero bootstrap, zero padding.

    Padding entries get r = V = log_rho = discount = 0, so they never reach valid steps (the
    discount at each episode's last step is 0).  Outputs are batch-major, zero on padding.
    """
    check_episode_layout(valid, objective_terminal)
    v = np.asarray(valid, dtype=bool)
    disc = np.where(v & ~np.asarray(objective_terminal, dtype=bool), float(gamma), 0.0)
    zero = lambda x: np.where(v, np.asarray(x, dtype=np.float64), 0.0)  # noqa: E731
    out = vtrace_targets(zero(log_rhos).T, disc.T, zero(reward).T, zero(values).T, np.zeros(v.shape[0]),
                         rho_bar, c_bar, lam, pg_rho_bar)
    return VTraceReturns(*(np.where(v, x.T, 0.0) for x in out))


# ----------------------------------------------------------------------------
# Trainer
# ----------------------------------------------------------------------------


def _threshold(x) -> float | None:
    """Config clip threshold: None / inf disable clipping."""
    if x is None:
        return None
    x = inf_float(x)
    return None if math.isinf(x) else x


def _grads(loss: torch.Tensor, params: list, retain: bool) -> list[torch.Tensor]:
    gs = torch.autograd.grad(loss, params, retain_graph=retain, allow_unused=True)
    return [torch.zeros_like(p) if g is None else g for g, p in zip(gs, params)]


class VTraceTrainer(BaseTrainer):
    trainer_name = "vtrace_native"

    def setup_algo(self) -> None:
        c = self.cfg
        if self.spec.distortion_kl:
            raise ValueError("the V-trace reference does not support sampler distortion")
        self.rho_bar = _threshold(c.get("rho_bar", 1.0))
        self.c_bar = _threshold(c.get("c_bar", 1.0))
        self.pg_rho_bar = _threshold(c.get("pg_rho_bar", c.get("rho_bar", 1.0)))
        self.lam = float(c.get("lambda", 1.0))
        self.use_sc = bool(c.get("sc", False))
        self.weight_kind = "is" if self.pg_rho_bar is None else "tis"
        self.aux_k = int(c.get("aux_k", 16))
        self.ent_coef = float(c.get("entropy_coef", 0.0))
        self.return_scale = float(c.get("return_scale", 1.0))
        self.max_grad_norm = c.get("actor_max_grad_norm")
        if self.use_sc:
            self.trainer_name = "vtrace_sc_exploratory"
        self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=float(c["actor_lr"]))
        self.critic_opt = torch.optim.Adam(self.critic.parameters(), lr=float(c["critic_lr"]))
        self.ring = SnapshotRing(self.spec.lag)
        self.ring.push(0, self.actor)
        rounds = int(c["rounds"])
        self.save_rollout_rounds = {0, rounds // 2, rounds - 1} if not self.task.get("variable_length") else {0}

    def sampler_for_eval(self):
        if self.spec.lag == 0:
            return None
        return BehaviorPolicy(self.actor, self.ring.sampler_snapshot())

    # -- one round -----------------------------------------------------------
    def train_round(self) -> dict:
        dev = self.device
        t0 = time.time()
        behavior = BehaviorPolicy(self.actor, self.ring.sampler_snapshot())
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
        with torch.no_grad():
            V = self.critic(obs)  # values before this batch's critic fitting
        disc_kind = self.actor.kind == "categorical"
        t1 = time.time()
        if disc_kind:
            logp_all = self.actor(obs)
            acts = torch.as_tensor(batch.action[v], device=dev)
            logp_a = logp_all.gather(-1, acts[:, None]).squeeze(-1)
            logq = torch.as_tensor(batch.logq[v], dtype=torch.float32, device=dev)
            entropy = categorical_entropy(logp_all)
            with torch.no_grad():
                logq64 = torch.as_tensor(batch.logq[v], dtype=torch.float64, device=dev)
                logp64 = torch.log_softmax(self.actor.net(obs).detach().double(), -1)
                kl_qp = categorical_kl(logq64, logp64)
                kl_pq = categorical_kl(logp64, logq64)
        else:
            mu, ls = self.actor(obs)
            u = torch.as_tensor(batch.latent[v], dtype=torch.float32, device=dev)
            mu_q = torch.as_tensor(batch.mu_q[v], dtype=torch.float32, device=dev)
            ls_q = torch.as_tensor(batch.log_std_q[v], dtype=torch.float32, device=dev)
            logp_a = gaussian_logprob(u, mu, ls)  # latent density: tanh Jacobian cancels in rho
            entropy = gaussian_entropy(ls)
            with torch.no_grad():
                mq64 = torch.as_tensor(batch.mu_q[v], dtype=torch.float64, device=dev)
                lq64 = torch.as_tensor(batch.log_std_q[v], dtype=torch.float64, device=dev)
                kl_qp = gaussian_kl(mq64, lq64, mu.detach().double(), ls.detach().double())
                kl_pq = gaussian_kl(mu.detach().double(), ls.detach().double(), mq64, lq64)
        if not bool(torch.isfinite(logp_a.detach()).all()):
            raise SupportError("learner assigns zero probability to a sampled behavior action")

        # V-trace targets (float64, detached)
        log_rho = np.zeros(v.shape)
        log_rho[v] = logp_a.detach().double().cpu().numpy() - batch.behavior_logp[v]
        values = np.zeros(v.shape)
        values[v] = V.double().cpu().numpy()
        rew = batch.reward / self.return_scale
        vt = batch_vtrace_targets(rew, v, batch.objective_terminal, values, log_rho, self.gamma,
                                  self.rho_bar, self.c_bar, self.lam, self.pg_rho_bar)
        if not (np.isfinite(vt.vs[v]).all() and np.isfinite(vt.pg_advantages[v]).all()):
            raise FloatingPointError("non-finite V-trace targets")
        vs = torch.as_tensor(vt.vs[v], dtype=torch.float32, device=dev)
        pg_adv = torch.as_tensor(vt.pg_advantages[v], dtype=torch.float32, device=dev)

        # actor: one step on the native (or exploratory SC) loss
        params = list(self.actor.parameters())
        old_vec = params_vector(self.actor)
        support_gap = None
        aux_draw_s = None
        if not self.use_sc:
            main_loss = -(pg_adv * logp_a).mean()
            corr_loss = None
        else:
            adv_u = torch.as_tensor(vt.q_minus_v[v], dtype=torch.float32, device=dev)
            cap = self.pg_rho_bar if self.pg_rho_bar is not None else math.inf
            if disc_kind:
                terms = categorical_actor_terms(logp_all, logq, acts, self.weight_kind, True, cap)
                support_gap = terms.support_gap
            else:
                aux = None
                if self.weight_kind == "tis":
                    ta = time.time()
                    eps = self.streams["aux"].standard_normal((obs.shape[0], self.aux_k, self.env.act_dim))
                    aux = torch.as_tensor(eps, dtype=torch.float32, device=dev)
                    aux_draw_s = time.time() - ta
                terms = gaussian_actor_terms(mu, ls, mu_q, ls_q, u, self.weight_kind, True, cap, aux)
            main_loss = -(adv_u * terms.main).mean()
            corr_loss = (adv_u * terms.correction).mean()
        g_main = _grads(main_loss, params, retain=True)
        if corr_loss is not None and corr_loss.requires_grad:
            g_corr = _grads(corr_loss, params, retain=True)
        else:
            g_corr = [torch.zeros_like(p) for p in params]
        if self.ent_coef != 0.0:
            g_ent = _grads(-self.ent_coef * entropy.mean(), params, retain=False)
        else:
            g_ent = [torch.zeros_like(p) for p in params]
        total = [a + b + e for a, b, e in zip(g_main, g_corr, g_ent)]
        flat_main = torch.cat([g.flatten() for g in g_main])
        flat_corr = torch.cat([g.flatten() for g in g_corr])
        raw_norm = float(torch.cat([g.flatten() for g in total]).norm())
        if not math.isfinite(raw_norm):
            raise FloatingPointError(f"non-finite V-trace actor gradient at round {self.round}")
        scale = 1.0
        if self.max_grad_norm is not None:
            scale = min(1.0, float(self.max_grad_norm) / (raw_norm + 1e-6))
        for p, g in zip(params, total):
            p.grad = g * scale
        self.actor_opt.step()
        self.actor_opt.zero_grad(set_to_none=True)
        actor_seconds = time.time() - t1
        step_norm = float((params_vector(self.actor) - old_vec).norm())
        with torch.no_grad():
            if disc_kind:
                step_kl = categorical_kl(logp_all.detach(), self.actor(obs)).mean()
            else:
                mu2, ls2 = self.actor(obs)
                step_kl = gaussian_kl(mu.detach(), ls.detach(), mu2, ls2).mean()

        # critic: regress the V-trace targets
        t2 = time.time()
        value_pre = float(((V - vs) ** 2).mean())
        var_vs = float(vs.var()) if vs.numel() > 1 else float("nan")
        N = obs.shape[0]
        mb = int(self.cfg["critic_minibatch"])
        for _ in range(int(self.cfg["critic_epochs"])):
            perm = torch.as_tensor(self.streams["critic"].permutation(N), device=dev)
            for s in range(0, N, mb):
                idx = perm[s:s + mb]
                loss = ((self.critic(obs[idx]) - vs[idx]) ** 2).mean()
                if not bool(torch.isfinite(loss)):
                    raise FloatingPointError(f"non-finite V-trace critic loss at round {self.round}")
                self.critic_opt.zero_grad(set_to_none=True)
                loss.backward()
                if self.cfg.get("critic_max_grad_norm"):
                    torch.nn.utils.clip_grad_norm_(self.critic.parameters(), float(self.cfg["critic_max_grad_norm"]))
                self.critic_opt.step()
        with torch.no_grad():
            value_post = float(((self.critic(obs) - vs) ** 2).mean())
        critic_seconds = time.time() - t2

        self.ring.push(self.round + 1, self.actor)

        rho = torch.as_tensor(np.exp(log_rho[v]))
        G_mc = discounted_returns(rew, v, self.gamma)
        ep_ret = (batch.reward * v).sum(1)
        m = {
            "trainer": self.trainer_name, "method": self.spec.method, "sc": self.use_sc,
            "rho_bar": self.rho_bar, "c_bar": self.c_bar, "pg_rho_bar": self.pg_rho_bar, "lambda": self.lam,
            "realized_lag": self.round - behavior.version, "behavior_version": behavior.version,
            "snapshot_hash": behavior.hash, "batch_transitions": n_tr,
            **kl_summary("kl_q_p", kl_qp), **kl_summary("kl_p_q", kl_pq),
            "ratio_quantiles": quantiles(rho), "ratio_mean": float(rho.mean()),
            "ess_raw": ess(rho), "ess_clipped": ess(torch.as_tensor(vt.clipped_pg_rhos[v])),
            "ess_n": int(rho.numel()),
            # truncation diagnostics: a relative tolerance keeps float32 rounding of rho ~ 1 from counting as clipped
            "clip_fraction": _clip_frac(rho, self.rho_bar), "c_clip_fraction": _clip_frac(rho, self.c_bar),
            "pg_clip_fraction": _clip_frac(rho, self.pg_rho_bar), "clipped_mass": _clip_mass(rho, self.rho_bar),
            "actor_grad_norm": raw_norm, "main_grad_norm": float(flat_main.norm()),
            "correction_grad_norm": float(flat_corr.norm()), "grad_clip_scale": scale,
            "actor_step_norm": step_norm, "step_kl": float(step_kl),
            "value_loss": value_post, "value_loss_pre": value_pre,
            "explained_var_pre": (1.0 - value_pre / var_vs) if var_vs and var_vs > 0 else float("nan"),
            "vs_mean": float(vs.mean()), "pg_adv_mean": float(pg_adv.mean()),
            "pg_adv_std": float(pg_adv.std()) if pg_adv.numel() > 1 else 0.0,
            "vs_mc_abs_diff_mean": float(np.abs(vt.vs[v] - G_mc[v]).mean()),
            "entropy": float(entropy.detach().mean()),
            "batch_undisc_return": float(ep_ret.mean()),
            "batch_disc_return": float(G_mc[:, 0].mean() * self.return_scale),
            "collect_seconds": t_collect, "actor_seconds": actor_seconds, "critic_seconds": critic_seconds,
        }
        if self.use_sc:
            m["main_corr_cos"] = _cos(flat_main, flat_corr)
            if support_gap is not None:
                m["support_gap_mean"] = float(support_gap.double().mean())
                m["support_gap_max"] = float(support_gap.double().max())
        if not disc_kind:
            m["log_std_mean"] = float(self.actor.log_std.detach().mean())
            m["log_std_at_bound"] = self.actor.log_std_at_bound()
            if aux_draw_s is not None:
                m["aux_draw_seconds"] = aux_draw_s
                m["aux_k"] = self.aux_k
        return m

    # -- state ---------------------------------------------------------------
    def algo_state(self) -> dict:
        return {"actor_opt": self.actor_opt.state_dict(), "critic_opt": self.critic_opt.state_dict(),
                "ring": self.ring.state_dict()}

    def load_algo_state(self, d: dict) -> None:
        self.actor_opt.load_state_dict(d["actor_opt"])
        self.critic_opt.load_state_dict(d["critic_opt"])
        self.ring.load_state_dict(d["ring"])


def _cos(a: torch.Tensor, b: torch.Tensor) -> float:
    na, nb = float(a.norm()), float(b.norm())
    if na == 0.0 or nb == 0.0:
        return float("nan")
    return float((a @ b) / (na * nb))


def _clip_frac(rho: torch.Tensor, bar: float | None, rel_tol: float = 1e-5) -> float:
    if bar is None:
        return 0.0
    return float((rho.double() > bar * (1.0 + rel_tol)).double().mean())


def _clip_mass(rho: torch.Tensor, bar: float | None) -> float:
    """Truncated share of the importance weight: mean((rho - bar)_+) / mean(rho)."""
    if bar is None:
        return 0.0
    r = rho.double()
    return float((r - bar).clamp(min=0).mean() / r.mean())
