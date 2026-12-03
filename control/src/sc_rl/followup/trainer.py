"""Follow-up actor-critic trainers on one shared harness (FOLLOWUP_PROPOSAL.md sections 4-6, 8-9).

algo tis_gae  (sc false / true): one actor step per batch on
        L = -mean_valid[ A_used (w log p(a|s) - [sc] C_w(s)) ] - ent_coef * mean_valid[H(p(.|s))]
    A_raw = GAE(gamma, lambda) with the critic values cached BEFORE this batch's critic fit, no bootstrap at
    objective terminals (true termination or H); A_used = (A_raw - mean) / (std + eps) over the batch.
    w = min(rho, 2) detached; C_w is the weighted-score centre of estimators.py, so the SC update is
    A_used (w z - m_w(s)) with m_w(s) = E_q[w z | s]: full action sum (categorical) or analytic m1 plus K
    independent auxiliary latent actions for the (w - 1) z residual (Gaussian).  Critic target: lambda-return
    A_raw + V_pre.  The drift SC removes is E_q[A_used | s] m_w(s) -- the conditional mean of the advantage
    the actor actually uses, not V^q - V.
algo vtrace   (sc false / true): standard V-trace targets (rho_bar = c_bar = 1, lambda = 1).  The actor
    coefficient is the UNWEIGHTED A_VT = r + gamma v_{s+1} - V(s) (vtrace q_minus_v); the ratio enters once,
    through w = min(rho, 1).  No global advantage normalisation.  SC changes only the actor (critic targets
    are identical); it is a new estimator without V-trace's guarantees.  Drift factor E_q[A_VT | s].
algo ppo      CleanRL-style clipped surrogate, fresh data only, joint Adam over actor + critic with global
    clipping; value loss in the critic's normalised coordinates (replaces CleanRL's reward normalisation).

Option `baseline` (next phase; default "critic", also when the key is absent, so every earlier run is unchanged):
    "constant" (tis_gae only) replaces the critic values in GAE and in the logged value metrics (value_*_vs_mc,
    stage G_minus_V) by V(s) := mu0, the calibrated global MC-return mean.  With gae_lambda = 1 this gives
    A_raw = G_t - mu0 (MC discounted return-to-go, no bootstrap at objective terminals) and, after the batch
    normalisation, A_used = (G_t - mean_B G) / (std_B G + eps): REINFORCE with a batch baseline, the critic-free
    regime.  There E_q[A_used | s_t] ~ (V^q(s_t) - mean_B G) / std_B G keeps the whole state dependence of the
    behaviour value, i.e. the baseline residual that makes the SC drift E_q[A_used | s] m_w(s) non-zero under
    active truncation.  Calibration (same env-step budget) and the critic fit on the lambda-return targets
    A_raw + V (= G_t at lambda = 1) still run, so budget, RNG streams and critic logs stay comparable with the
    critic arms; the fitted critic never reaches the actor.

Every algorithm: actor 2x64 tanh, critic independent 2x128 tanh V = mu0 + sigma0 v_norm; the first
`calibration.transitions` env steps run the frozen initial actor only to calibrate (mu0, sigma0 = MC return
mean / std) and fit the critic (<= 20 epochs, 20% episode-level validation split, best epoch kept); these
steps count toward the budget and the AUC x-axis.  Observation normalisation is versioned inside behaviour
snapshots and frozen during collection and the actor loss.  All advantages, behaviour parameters, ratios,
centre weights and auxiliary actions are detached; only the current log-probabilities carry gradient.
"""

from __future__ import annotations

import copy
import math
import os
import time
import traceback
from pathlib import Path

import numpy as np
import torch

from ..diagnostics import kl_summary, params_vector
from ..estimators import (SupportError, categorical_actor_terms, categorical_entropy, categorical_kl, ess,
                          gaussian_actor_terms, gaussian_entropy, gaussian_kl, gaussian_logprob, quantiles)
from ..harness import Resources, check_finite, run_resource_totals  # noqa: F401  (re-exported for scripts)
from ..rollouts import discounted_returns
from ..train_ppo import clipped_surrogate_loss, gae_advantages, ppo_value_loss
from ..train_vtrace import batch_vtrace_targets
from ..utils import JsonlWriter, make_streams, read_json, rng_state, set_rng_state, sha256_obj, version_info, write_json
from .config import FURunSpec, followup_code_hash, resolve_config
from .core import (BehaviorPolicy, ObsNormalizer, SlotEnvs, SnapshotRing, build_actor, build_critic, collect_batch,
                   evaluate, features, make_snapshot, module_hash)

TERMINAL_STATES = ("complete", "numerical_failure", "error", "budget_censored")
DTYPE = torch.float64


def _grads(loss: torch.Tensor, params: list, retain: bool) -> list[torch.Tensor]:
    if not loss.requires_grad:
        return [torch.zeros_like(p) for p in params]
    gs = torch.autograd.grad(loss, params, retain_graph=retain, allow_unused=True)
    return [torch.zeros_like(p) if g is None else g for g, p in zip(gs, params)]


def _flat(gs) -> torch.Tensor:
    return torch.cat([g.flatten() for g in gs])


def _cos(a: torch.Tensor, b: torch.Tensor) -> float:
    na, nb = float(a.norm()), float(b.norm())
    return float("nan") if na == 0.0 or nb == 0.0 else float((a @ b) / (na * nb))


def stage_bins(t: np.ndarray, H: int, n_bins: int = 10) -> np.ndarray:
    return np.minimum((t * n_bins) // H, n_bins - 1)


def binned(values: dict[str, np.ndarray], bins: np.ndarray, n_bins: int = 10) -> dict:
    out = {"count": np.bincount(bins, minlength=n_bins).tolist()}
    for k, x in values.items():
        s = np.bincount(bins, weights=x, minlength=n_bins)
        c = np.maximum(np.bincount(bins, minlength=n_bins), 1)
        out[k] = (s / c).tolist()
    return out


class FollowupTrainer:
    trainer_name = "followup_ac"

    def __init__(self, spec: FURunSpec, matrix: dict, results_dir: str | Path, resolutions: dict | None = None,
                 extra_manifest: dict | None = None):
        self.spec, self.matrix = spec, matrix
        self.cfg = resolve_config(matrix, spec, resolutions)
        c = self.cfg
        self.algo, self.use_sc = c["algo"], bool(c.get("sc", False))
        self.baseline = str(c.get("baseline", "critic"))
        if self.baseline not in ("critic", "constant"):
            raise ValueError(f"{spec.run_id}: baseline must be 'critic' or 'constant', got {self.baseline!r}")
        if self.baseline == "constant" and self.algo != "tis_gae":
            raise ValueError(f"{spec.run_id}: baseline 'constant' is defined for algo tis_gae only, not {self.algo}")
        self.gamma, self.H, self.N = float(c["gamma"]), int(c["horizon"]), int(c["nominal_steps"])
        self.run_dir = Path(results_dir) / "runs" / spec.run_id
        (self.run_dir / "checkpoints").mkdir(parents=True, exist_ok=True)
        self.extra_manifest = extra_manifest or {}
        self.res = Resources(self.run_dir, spec.device)
        self.res.code_hash = followup_code_hash()
        torch.set_num_threads(int(matrix["resources"].get("omp_num_threads", 1)))
        self.device = torch.device(spec.device)
        self.streams = make_streams(spec.seed)
        init_seed = int(self.streams["init"].integers(0, 2**62))
        critic_seed = int(self.streams["init"].integers(0, 2**62))
        self.env = SlotEnvs(c["env_id"], c["env_slots"], self.H)
        self.eval_env = SlotEnvs(c["env_id"], c["eval_slots"], self.H)
        self.disc = self.env.action_kind == "discrete"
        self.actor = build_actor(self.env, c, c["actor_hidden"], init_seed).to(self.device)
        self.critic = build_critic(self.env, c["critic_hidden"], critic_seed).to(self.device)
        on = c["obs_norm"]
        self.norm = ObsNormalizer(self.env.raw_dim, on["clip"], on["eps"])
        self.ring = SnapshotRing(spec.lag)
        self.cap = float(c["tis_cap"]) if self.algo == "tis_gae" else float(c.get("pg_rho_bar", 1.0))
        self.aux_k = int(c["aux_k"])
        self.ent_coef = float(c.get("entropy_coef", 0.0)) if self.algo != "ppo" else float(c["ent_coef"])
        self.critic_opt = torch.optim.Adam(self.critic.parameters(), lr=float(c["critic_lr"]))
        if self.algo == "ppo":
            self.ppo_params = list(self.actor.parameters()) + list(self.critic.parameters())
            self.opt = torch.optim.Adam(self.ppo_params, lr=float(c["lr"]), eps=1e-5)
        else:
            self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=float(c["actor_lr"]))
        # counters / schedule state
        self.round = 0
        self.env_steps = 0
        self.eval_steps = 0
        self.episodes = 0
        self.calibrated = False
        self.calib_steps = 0
        self.next_eval_k = 1                     # next 10% threshold index
        self.diag_done: list[float] = []
        self.calibration_info: dict = {}

    # -- seeds -----------------------------------------------------------------
    def seed_source(self):
        s = int(self.streams["env"].integers(0, 600_000_000))
        eid = self.episodes
        self.episodes += 1
        return s, eid

    def eval_rng(self, idx: int) -> np.random.Generator:
        """Per-evaluation-point action RNG: paired methods share it at the same evaluation index."""
        return np.random.Generator(np.random.PCG64(np.random.SeedSequence([int(self.spec.seed), 0xE7A1, int(idx)])))

    # -- features ----------------------------------------------------------------
    def X(self, raw: np.ndarray, ttg: np.ndarray, norm_state: dict | None = None) -> torch.Tensor:
        ns = self.norm.state() if norm_state is None else norm_state
        return torch.as_tensor(features(ns, raw, ttg), dtype=DTYPE, device=self.device)

    def learner_policy(self) -> BehaviorPolicy:
        return BehaviorPolicy(self.actor, make_snapshot(self.round, self.actor, self.norm))

    # -- manifest / status ----------------------------------------------------------
    def manifest(self) -> dict:
        n = lambda m: sum(p.numel() for p in m.parameters())  # noqa: E731
        m = {"run": self.spec.to_dict(), "trainer": f"{self.trainer_name}:{self.algo}", "config": self.cfg,
             "config_hash": sha256_obj(self.cfg), "actor_params": n(self.actor), "critic_params": n(self.critic),
             "obs_dim": self.env.obs_dim, "preprocess_version": self.env.preprocess_version,
             "versions": version_info(), "code_hash": self.res.code_hash,
             "rng_streams": "numpy SeedSequence([seed, 0x5C0DE]).spawn(8); eval actions SeedSequence([seed, 0xE7A1, k])"}
        m.update(self.extra_manifest)
        return m

    def manifest_core(self) -> dict:
        return {"run": {k: v for k, v in self.spec.to_dict().items() if k != "device"},
                "config_hash": sha256_obj(self.cfg)}

    def set_status(self, state: str, **kw) -> None:
        write_json(self.run_dir / "status.json", {"state": state, "round": self.round, "env_steps": self.env_steps,
                                                   "eval_steps": self.eval_steps, "updated_unix": time.time(), **kw})

    # -- checkpointing ----------------------------------------------------------------
    def state_dict(self) -> dict:
        st = {"round": self.round, "env_steps": self.env_steps, "eval_steps": self.eval_steps,
              "episodes": self.episodes, "calibrated": self.calibrated, "calib_steps": self.calib_steps,
              "next_eval_k": self.next_eval_k, "diag_done": list(self.diag_done),
              "calibration_info": self.calibration_info,
              "actor": self.actor.state_dict(), "critic": self.critic.state_dict(),
              "critic_opt": self.critic_opt.state_dict(), "norm": self.norm.state(), "ring": self.ring.state_dict(),
              "rng": rng_state(self.streams), "torch_rng": torch.get_rng_state(),
              "manifest_hash": sha256_obj(self.manifest_core()), "code_hash": self.res.code_hash}
        if self.algo == "ppo":
            st["opt"] = self.opt.state_dict()
        else:
            st["actor_opt"] = self.actor_opt.state_dict()
        return st

    def checkpoint(self, name: str) -> None:
        path = self.run_dir / "checkpoints" / f"{name}.pt"
        tmp = path.with_suffix(".pt.tmp")
        torch.save(self.state_dict(), tmp)
        os.replace(tmp, path)

    def try_resume(self) -> bool:
        path = self.run_dir / "checkpoints" / "latest.pt"
        if not path.exists():
            return False
        st = torch.load(path, map_location=self.device, weights_only=False)
        if st["manifest_hash"] != sha256_obj(self.manifest_core()):
            raise RuntimeError(f"{self.spec.run_id}: checkpoint config differs from current config; refusing resume")
        if st["code_hash"] != self.res.code_hash:
            raise RuntimeError(f"{self.spec.run_id}: follow-up code changed since the checkpoint "
                               f"({st['code_hash']} -> {self.res.code_hash}); archive and restart the run")
        for k in ("round", "env_steps", "eval_steps", "episodes", "calibrated", "calib_steps", "next_eval_k",
                  "calibration_info"):
            setattr(self, k, st[k])
        self.diag_done = list(st["diag_done"])
        self.actor.load_state_dict(st["actor"])
        self.critic.load_state_dict(st["critic"])
        self.critic_opt.load_state_dict(st["critic_opt"])
        self.norm.load(st["norm"])
        self.ring.load_state_dict(st["ring"])
        set_rng_state(self.streams, st["rng"])
        torch.set_rng_state(st["torch_rng"])
        if self.algo == "ppo":
            self.opt.load_state_dict(st["opt"])
        else:
            self.actor_opt.load_state_dict(st["actor_opt"])
        return True

    # -- evaluation ----------------------------------------------------------------------
    def do_eval(self, tag: str, writer: JsonlWriter, idx: int, final: bool = False) -> None:
        t0 = time.time()
        pol = self.learner_policy()
        ev = self.cfg
        seeds = ev["final_eval_env_seeds"] if final else ev["eval_env_seeds"]
        rec = {"run_id": self.spec.run_id, "tag": tag, "eval_index": idx, "learner_round": self.round,
               "env_steps": self.env_steps, "policy_hash": pol.hash}
        rec["learner"] = evaluate(self.eval_env, pol, seeds, self.eval_rng(idx), self.gamma)
        n_tr = rec["learner"]["transitions"]
        if final:
            rec["deterministic"] = evaluate(self.eval_env, pol, ev["det_eval_env_seeds"], self.eval_rng(idx + 1000),
                                            self.gamma, deterministic=True)
            n_tr += rec["deterministic"]["transitions"]
        self.eval_steps += n_tr
        self.res.eval_transitions += n_tr
        self.res.eval_seconds += time.time() - t0
        rec["eval_steps"] = self.eval_steps
        writer.write(rec)

    # -- calibration ---------------------------------------------------------------------
    def calibrate(self) -> dict:
        c = self.cfg["calibration"]
        t0 = time.time()
        snap = make_snapshot(0, self.actor, self.norm)
        batch = collect_batch(self.env, BehaviorPolicy(self.actor, snap), int(c["transitions"]), self.seed_source,
                              self.streams["rollout"])
        n_tr = batch.n_transitions
        self.env_steps += n_tr
        self.res.train_transitions += n_tr
        self.calib_steps = n_tr
        v = batch.valid
        self.norm.update(batch.raw_obs[v])
        G = discounted_returns(batch.reward, v, self.gamma)
        mu0 = float(G[v].mean())
        sigma0 = max(float(G[v].std()), float(c["sigma_floor"]))
        self.critic.mu0.fill_(mu0)
        self.critic.sigma0.fill_(sigma0)
        E = v.shape[0]
        perm = self.streams["critic"].permutation(E)
        n_val = max(1, int(round(float(c["val_frac"]) * E)))
        val_rows = np.zeros(E, dtype=bool)
        val_rows[perm[:n_val]] = True
        rows = np.broadcast_to(np.arange(E)[:, None], v.shape)
        Xall = self.X(batch.raw_obs[v], batch.ttg[v])
        Tn = torch.as_tensor((G[v] - mu0) / sigma0, dtype=DTYPE, device=self.device)
        is_val = torch.as_tensor(val_rows[rows[v]], device=self.device)
        Xtr, Ttr, Xva, Tva = Xall[~is_val], Tn[~is_val], Xall[is_val], Tn[is_val]
        mb, clipn = int(self.cfg["critic_minibatch"]), float(self.cfg["critic_max_grad_norm"])

        def val_mse():
            with torch.no_grad():
                return float(((self.critic.forward_norm(Xva) - Tva) ** 2).mean())

        curve = [val_mse()]
        best, best_state = 0, copy.deepcopy(self.critic.state_dict())
        best_opt = copy.deepcopy(self.critic_opt.state_dict())
        for ep in range(1, int(c["max_epochs"]) + 1):
            p = torch.as_tensor(self.streams["critic"].permutation(Xtr.shape[0]), device=self.device)
            for s in range(0, Xtr.shape[0], mb):
                idx = p[s:s + mb]
                loss = ((self.critic.forward_norm(Xtr[idx]) - Ttr[idx]) ** 2).mean()
                self.critic_opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.critic.parameters(), clipn)
                self.critic_opt.step()
            curve.append(val_mse())
            if curve[-1] < curve[best]:
                best, best_state = ep, copy.deepcopy(self.critic.state_dict())
                best_opt = copy.deepcopy(self.critic_opt.state_dict())
        self.critic.load_state_dict(best_state)
        self.critic_opt.load_state_dict(best_opt)      # Adam moments of the kept epoch, not of the last epoch
        with torch.no_grad():
            pred = self.critic(Xall).cpu().numpy()
        g = G[v]
        resid = g - pred
        vr = val_rows[rows[v]]
        info = {"transitions": n_tr, "episodes": int(E), "val_episodes": int(n_val), "mu0": mu0, "sigma0": sigma0,
                "G_std_raw": float(G[v].std()), "val_mse_norm_by_epoch": curve, "best_epoch": best,
                "val_explained_variance": float(1.0 - resid[vr].var() / g[vr].var()) if g[vr].var() > 0 else None,
                "train_explained_variance": float(1.0 - resid[~vr].var() / g[~vr].var()) if g[~vr].var() > 0 else None,
                "val_bias": float(-resid[vr].mean()), "val_rmse": float(np.sqrt((resid[vr] ** 2).mean())),
                "critic_hash": module_hash(self.critic), "actor_hash": module_hash(self.actor),
                "norm_hash": ObsNormalizer.hash_state(self.norm.state()),
                "batch_undisc_return": float((batch.reward * v).sum(1).mean()), "seconds": time.time() - t0}
        info["stage_residual"] = binned({"G_minus_V": resid}, stage_bins(np.nonzero(v)[1], self.H))
        self.ring.push(make_snapshot(0, self.actor, self.norm))
        self.calibrated = True
        self.calibration_info = info
        write_json(self.run_dir / "calibration.json", info)
        return info

    # -- shared actor pieces --------------------------------------------------------------
    def actor_terms(self, X: torch.Tensor, batch, v: np.ndarray, cap: float):
        """(terms with the centre always computed, entropy, kl_qp, kl_pq, extras)."""
        ext = {}
        if self.disc:
            logp = self.actor(X)
            logq = torch.as_tensor(batch.logq[v], dtype=DTYPE, device=self.device)
            acts = torch.as_tensor(batch.action[v], device=self.device)
            terms = categorical_actor_terms(logp, logq, acts, "tis", True, cap)
            ent = categorical_entropy(logp)
            with torch.no_grad():
                lp = logp.detach()
                kl_qp, kl_pq = categorical_kl(logq, lp), categorical_kl(lp, logq)
                q = logq.exp()
                ext["tail_mass"] = (lp.exp() - cap * q).clamp(min=0).sum(-1)       # E_q[(rho - cap)_+], exact
            ext["logp_all"] = logp
            ext["logq"] = logq
            ext["acts"] = acts
            chosen_logp = logp.gather(-1, acts[:, None]).squeeze(-1)
        else:
            mu, ls = self.actor(X)
            mu_q = torch.as_tensor(batch.mu_q[v], dtype=DTYPE, device=self.device)
            ls_q = torch.as_tensor(batch.log_std_q[v], dtype=DTYPE, device=self.device)
            u = torch.as_tensor(batch.latent[v], dtype=DTYPE, device=self.device)
            ta = time.time()
            eps = self.streams["aux"].standard_normal((X.shape[0], self.aux_k, self.env.act_dim))
            aux = torch.as_tensor(eps, dtype=DTYPE, device=self.device)
            ext["aux_draw_seconds"] = time.time() - ta
            terms = gaussian_actor_terms(mu, ls, mu_q, ls_q, u, "tis", True, cap, aux)
            ent = gaussian_entropy(ls)
            with torch.no_grad():
                kl_qp = gaussian_kl(mu_q, ls_q, mu.detach(), ls.detach())
                kl_pq = gaussian_kl(mu.detach(), ls.detach(), mu_q, ls_q)
                au = mu_q[:, None, :] + ls_q.exp()[:, None, :] * aux
                lr_aux = gaussian_logprob(au, mu.detach()[:, None, :], ls.detach()[:, None, :]) \
                    - gaussian_logprob(au, mu_q[:, None, :], ls_q[:, None, :])
                ext["tail_mass"] = (lr_aux.exp() - cap).clamp(min=0).mean(-1)   # K-sample estimate
            ext.update({"mu": mu, "ls": ls, "mu_q": mu_q, "ls_q": ls_q, "u": u, "aux": aux})
            chosen_logp = gaussian_logprob(u, mu, ls)
        ext["chosen_logp"] = chosen_logp
        return terms, ent, kl_qp, kl_pq, ext

    def actor_step(self, coef: torch.Tensor, terms, ent: torch.Tensor, ext: dict | None = None) -> dict:
        """One clipped Adam step on -mean[coef (w log p - [sc] C_w)] - ent_coef mean[H]; centre logged always.

        Gaussian centres are K-sample estimates, so ||g_corr|| is biased upward by Monte Carlo noise.  The two
        halves of the auxiliary sample give independent unbiased estimates g_A, g_B of the same batch-level
        correction, and <g_A, g_B> is an unbiased estimate of its squared norm (reported signed; negative values
        mean noise dominates).  Categorical centres are exact, so the unbiased value equals the plain norm.
        """
        params = list(self.actor.parameters())
        main_loss = -(coef * terms.main).mean()
        corr_loss = (coef * terms.correction).mean()
        g_main = _grads(main_loss, params, retain=True)
        g_corr = _grads(corr_loss, params, retain=True)           # = mean(coef * m_w): applied only if sc
        g_cent = _grads(terms.correction.mean(), params, retain=True)  # ||mean_t m_w(s_t)|| (no advantage)
        fm0, fc0 = _flat(g_main), _flat(g_corr)
        if self.disc or ext is None or self.aux_k < 2:
            sq = float(fc0 @ fc0)
        else:
            h = self.aux_k // 2
            halves = []
            for sl in (slice(0, h), slice(h, 2 * h)):
                th = gaussian_actor_terms(ext["mu"], ext["ls"], ext["mu_q"], ext["ls_q"], ext["u"], "tis", True,
                                          self.cap, ext["aux"][:, sl])
                halves.append(_flat(_grads((coef * th.correction).mean(), params, retain=True)))
            sq = float(halves[0] @ halves[1])
        unb = math.copysign(math.sqrt(abs(sq)), sq)
        rel_unb = unb / float(fm0.norm()) if float(fm0.norm()) > 0 else float("nan")
        g_ent = _grads(-self.ent_coef * ent.mean(), params, retain=False) if self.ent_coef else \
            [torch.zeros_like(p) for p in params]
        total = [a + (b if self.use_sc else 0.0) + e for a, b, e in zip(g_main, g_corr, g_ent)]
        fm, fc, ft = _flat(g_main), _flat(g_corr), _flat(total)
        raw = float(ft.norm())
        if not math.isfinite(raw):
            raise FloatingPointError(f"non-finite actor gradient at round {self.round}")
        scale = min(1.0, float(self.cfg["actor_max_grad_norm"]) / (raw + 1e-12))
        old = params_vector(self.actor)
        for p, g in zip(params, total):
            p.grad = g * scale
        self.actor_opt.step()
        self.actor_opt.zero_grad(set_to_none=True)
        return {"actor_grad_norm_raw": raw, "actor_grad_norm_used": raw * scale, "grad_clip_scale": scale,
                "main_grad_norm": float(fm.norm()), "center_grad_norm": float(fc.norm()),
                "center_applied": self.use_sc, "rel_center_grad": float(fc.norm() / fm.norm()) if fm.norm() > 0
                else float("nan"), "center_grad_norm_unbiased": unb, "rel_center_grad_unbiased": rel_unb,
                "main_center_cos": _cos(fm, fc), "center_mean_norm": float(_flat(g_cent).norm()),
                "entropy_grad_norm": float(_flat(g_ent).norm()),
                "actor_step_norm": float((params_vector(self.actor) - old).norm())}

    def step_kl(self, X: torch.Tensor, ext: dict) -> float:
        with torch.no_grad():
            if self.disc:
                return float(categorical_kl(ext["logp_all"].detach(), self.actor(X)).mean())
            mu2, ls2 = self.actor(X)
            return float(gaussian_kl(ext["mu"].detach(), ext["ls"].detach(), mu2, ls2).mean())

    def per_sample_center(self, X, coef, ext, n: int) -> dict:
        """mean_t ||coef_t m_w(s_t)|| vs ||mean_t coef_t m_w(s_t)|| on a fixed-size subsample (diagnostic)."""
        from torch.func import functional_call, grad, vmap

        N = X.shape[0]
        idx = torch.as_tensor(np.random.default_rng(self.round).choice(N, size=min(n, N), replace=False))
        names = [k for k, _ in self.actor.named_parameters()]
        params = {k: p.detach() for k, p in self.actor.named_parameters()}
        buffers = {k: b for k, b in self.actor.named_buffers()}
        cap = self.cap
        if self.disc:
            with torch.no_grad():
                lp, lq = ext["logp_all"].detach()[idx], ext["logq"][idx]
                qw = torch.where(lq.exp() > 0, torch.minimum(lp.exp(), cap * lq.exp()), torch.zeros_like(lp))

            def C(prm, x, w_):
                lp_ = functional_call(self.actor, (prm, buffers), (x[None],))[0]
                return (w_ * lp_).sum()

            gs = vmap(grad(C), in_dims=(None, 0, 0))(params, X[idx], qw)
        else:
            from ..estimators import gaussian_cross_entropy_center

            with torch.no_grad():
                mu_q, ls_q, aux = ext["mu_q"][idx], ext["ls_q"][idx], ext["aux"][idx]
                au = mu_q[:, None, :] + ls_q.exp()[:, None, :] * aux
                mu, ls = ext["mu"].detach()[idx], ext["ls"].detach()[idx]
                lr_aux = gaussian_logprob(au, mu[:, None, :], ls[:, None, :]) \
                    - gaussian_logprob(au, mu_q[:, None, :], ls_q[:, None, :])
                wm1 = lr_aux.exp().clamp(max=cap) - 1.0

            def C(prm, x, mq, lsq, au_, wm1_):
                m_, l_ = functional_call(self.actor, (prm, buffers), (x[None],))
                c1 = gaussian_cross_entropy_center(m_, l_, mq[None], lsq[None])[0]
                return c1 + (wm1_ * gaussian_logprob(au_, m_, l_)).mean()

            def per_state(sl):
                g_ = vmap(grad(C), in_dims=(None, 0, 0, 0, 0, 0))(params, X[idx], mu_q, ls_q, au[:, sl], wm1[:, sl])
                return torch.cat([g_[k].reshape(len(idx), -1) for k in names], 1)

            h = au.shape[1] // 2
            fa, fb = per_state(slice(0, h)), per_state(slice(h, 2 * h))
            flat = 0.5 * (fa + fb)                                                # the K-sample centre actually used
            c = coef.detach()[idx][:, None]
            ip = ((c * fa) * (c * fb)).sum(1)                                     # unbiased ||A_t m_t||^2 per state
            gm = float((c * fa).mean(0) @ (c * fb).mean(0))                       # unbiased ||mean_t A_t m_t||^2
            a = c * flat
            return {"ps_n": int(len(idx)), "ps_mean_norm_of_A_m": float(a.norm(dim=1).mean()),
                    "ps_norm_of_mean_A_m": float(a.mean(0).norm()), "ps_mean_norm_m": float(flat.norm(dim=1).mean()),
                    "ps_mean_norm_of_A_m_unbiased": float(ip.clamp(min=0).sqrt().mean()),
                    "ps_mean_sq_of_A_m_unbiased": float(ip.mean()),
                    "ps_norm_of_mean_A_m_unbiased": math.copysign(math.sqrt(abs(gm)), gm),
                    "ps_estimator": f"K={au.shape[1]} sample centre; *_unbiased from independent halves"}
        flat = torch.cat([gs[k].reshape(len(idx), -1) for k in names], 1)     # [n, P] = m_w(s_i) (exact)
        a = coef.detach()[idx][:, None] * flat
        return {"ps_n": int(len(idx)), "ps_mean_norm_of_A_m": float(a.norm(dim=1).mean()),
                "ps_norm_of_mean_A_m": float(a.mean(0).norm()), "ps_mean_norm_m": float(flat.norm(dim=1).mean()),
                "ps_mean_norm_of_A_m_unbiased": float(a.norm(dim=1).mean()),
                "ps_norm_of_mean_A_m_unbiased": float(a.mean(0).norm()), "ps_estimator": "exact action sum"}

    def fit_critic(self, X: torch.Tensor, target_phys: torch.Tensor) -> dict:
        T = self.critic.to_norm(target_phys)
        with torch.no_grad():
            pre = float(((self.critic.forward_norm(X) - T) ** 2).mean())
        N, mb = X.shape[0], int(self.cfg["critic_minibatch"])
        for _ in range(int(self.cfg["critic_epochs"])):
            perm = torch.as_tensor(self.streams["critic"].permutation(N), device=self.device)
            for s in range(0, N, mb):
                idx = perm[s:s + mb]
                loss = ((self.critic.forward_norm(X[idx]) - T[idx]) ** 2).mean()
                if not bool(torch.isfinite(loss)):
                    raise FloatingPointError(f"non-finite critic loss at round {self.round}")
                self.critic_opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.critic.parameters(), float(self.cfg["critic_max_grad_norm"]))
                self.critic_opt.step()
        with torch.no_grad():
            post = float(((self.critic.forward_norm(X) - T) ** 2).mean())
        return {"critic_loss_norm_pre": pre, "critic_loss_norm_post": post}

    def baseline_values(self, X: torch.Tensor) -> torch.Tensor:
        """Per-state V used by GAE and the value metrics: the critic, or the calibrated constant mu0 for every state
        (baseline 'constant'; consumes no RNG, so collection and the critic fit see the same streams)."""
        with torch.no_grad():
            if self.baseline == "constant":
                return self.critic.mu0.expand(X.shape[0]).clone()
            return self.critic(X)

    # -- one round ------------------------------------------------------------------------
    def collect(self):
        snap = self.ring.sampler()
        beh = BehaviorPolicy(self.actor, snap)
        t0 = time.time()
        batch = collect_batch(self.env, beh, int(self.cfg["batch_target_transitions"]), self.seed_source,
                              self.streams["rollout"])
        n_tr = batch.n_transitions
        self.env_steps += n_tr
        self.res.train_transitions += n_tr
        name = getattr(self, "_diag_name", None)
        if name:
            (self.run_dir / "diag").mkdir(exist_ok=True)
            np.savez_compressed(self.run_dir / "diag" / f"{name}_batch.npz", **batch.flat(),
                                outcomes=np.array(repr(batch.outcomes)), policy_version=batch.policy_version,
                                snapshot_hash=np.array(batch.snapshot_hash))
            self._diag_name = None
        return snap, batch, time.time() - t0

    def common_metrics(self, snap, batch, kl_qp, kl_pq, terms, ext, V, G, valid) -> dict:
        r, weight = terms.ratio.detach(), terms.weight.detach()
        tail = ext["tail_mass"]
        m = {"realized_lag": self.round - snap.version, "behavior_version": snap.version,
             "snapshot_hash": snap.hash, "batch_transitions": batch.n_transitions, "batch_episodes": int(len(batch.length)),
             "batch_mean_length": float(batch.length.mean()), **kl_summary("kl_q_p", kl_qp),
             **kl_summary("kl_p_q", kl_pq), "ratio_quantiles": quantiles(r), "ratio_mean": float(r.mean()),
             "pre_ratio_max_abs_dev": float((r - 1).abs().max()), "ess_raw_frac": ess(r) / r.numel(),
             "ess_weight_frac": ess(weight) / r.numel(), "clip_fraction": float((r > self.cap * (1 + 1e-9)).double().mean()),
             "taken_tail_mass": float((r - self.cap).clamp(min=0).mean()), "tail_mass": float(tail.mean()),
             "tail_mass_median": float(tail.median()), "batch_undisc_return": float((batch.reward * batch.valid).sum(1).mean()),
             "norm_version": int(snap.norm_state["version"])}
        g, vv = G[valid], V[valid]
        resid = g - vv
        m.update({"value_bias_vs_mc": float(-resid.mean()), "value_rmse_vs_mc": float(np.sqrt((resid**2).mean())),
                  "value_ev_vs_mc": float(1 - resid.var() / g.var()) if g.var() > 0 else float("nan")})
        if self.disc:
            m["entropy"] = float(categorical_entropy(ext["logp_all"].detach()).mean())
            m["support_gap_max"] = float(terms.support_gap.max())
        else:
            m["log_std_mean"] = float(self.actor.log_std.detach().mean())
            m["log_std_at_bound"] = self.actor.log_std_at_bound()
            m["aux_k"] = self.aux_k
            m["aux_draw_seconds"] = ext["aux_draw_seconds"]
        outs = batch.outcomes
        for key in ("landed", "crashed", "timeout", "survived_full_horizon", "success"):
            if outs and key in outs[0]:
                m[f"batch_{key}_rate"] = float(np.mean([o[key] for o in outs]))
        return m

    def train_round(self) -> dict:
        if self.algo == "ppo":
            return self.train_round_ppo()
        snap, batch, t_collect = self.collect()
        t1 = time.time()
        v = batch.valid
        X = self.X(batch.raw_obs[v], batch.ttg[v])                 # learner normaliser, frozen for this round
        Vv = self.baseline_values(X)                                # cached before this batch's critic fit
        V = np.zeros(v.shape)
        V[v] = Vv.cpu().numpy()
        G = discounted_returns(batch.reward, v, self.gamma)
        terms, ent, kl_qp, kl_pq, ext = self.actor_terms(X, batch, v, self.cap)
        tt = np.nonzero(v)[1]
        bins = stage_bins(tt, self.H)
        if self.algo == "tis_gae":
            A_raw_t, G_lam = gae_advantages(batch.reward, V, v, batch.objective_terminal, self.gamma,
                                            float(self.cfg["gae_lambda"]))
            A_raw = A_raw_t[v]
            mu_a, sd_a = float(A_raw.mean()), float(A_raw.std())
            A_used = (A_raw - mu_a) / (sd_a + float(self.cfg["adv_norm_eps"]))
            target = G_lam[v]
            extra = {"adv_raw_mean": mu_a, "adv_raw_std": sd_a, "adv_used_mean": float(A_used.mean()),
                     "adv_used_std": float(A_used.std())}
        else:
            log_rho = np.zeros(v.shape)
            log_rho[v] = (ext["chosen_logp"].detach().cpu().numpy() - batch.behavior_logp[v])
            c = self.cfg
            vt = batch_vtrace_targets(batch.reward, v, batch.objective_terminal, V, log_rho, self.gamma,
                                      float(c["rho_bar"]), float(c["c_bar"]), float(c["lambda"]), float(c["pg_rho_bar"]))
            if not (np.isfinite(vt.vs[v]).all() and np.isfinite(vt.q_minus_v[v]).all()):
                raise FloatingPointError("non-finite V-trace targets")
            A_used = vt.q_minus_v[v]                                # unweighted: rho enters once, through w
            target = vt.vs[v]
            w_np = terms.weight.detach().cpu().numpy()
            dup = float(np.abs(vt.pg_advantages[v] - w_np * A_used).max())
            if dup > 1e-6 * (1.0 + np.abs(vt.pg_advantages[v]).max()):
                raise RuntimeError(f"V-trace actor coefficient mismatch {dup}: rho would be applied twice")
            A_raw = A_used
            extra = {"adv_raw_mean": float(A_used.mean()), "adv_raw_std": float(A_used.std()),
                     "adv_used_mean": float(A_used.mean()), "adv_used_std": float(A_used.std()),
                     "pg_adv_mean": float(vt.pg_advantages[v].mean()), "vs_mean": float(vt.vs[v].mean()),
                     "vs_mc_abs_diff_mean": float(np.abs(vt.vs[v] - G[v]).mean()),
                     "c_clip_fraction": float((np.exp(log_rho[v]) > float(c["c_bar"]) * (1 + 1e-9)).mean())}
        coef = torch.as_tensor(A_used, dtype=DTYPE, device=self.device)
        ps = {}
        if self.round % int(self.cfg["per_sample_every_rounds"]) == 0:  # pre-update parameters (same p as the loss)
            ps = self.per_sample_center(X, coef, ext, int(self.cfg["per_sample_n"]))
        step = self.actor_step(coef, terms, ent, ext)
        sk = self.step_kl(X, ext)
        crit = self.fit_critic(X, torch.as_tensor(target, dtype=DTYPE, device=self.device))
        t_update = time.time() - t1
        m = self.common_metrics(snap, batch, kl_qp, kl_pq, terms, ext, V, G, v)
        m.update(extra)
        m.update(step)
        m.update(ps)
        m.update(crit)
        m["step_kl"] = sk
        m["stage"] = binned({"A_raw": A_raw, "A_used": A_used, "G_minus_V": G[v] - V[v]}, bins)
        m["collect_seconds"], m["update_seconds"] = t_collect, t_update
        self._end_round(batch)
        return m

    def train_round_ppo(self) -> dict:
        c = self.cfg
        if self.spec.lag != 0:
            raise ValueError("PPO is fresh only")
        frac = max(0.0, 1.0 - self.env_steps / float(self.N)) if c["anneal_lr"] else 1.0
        lr = frac * float(c["lr"])
        for g in self.opt.param_groups:
            g["lr"] = lr
        snap, batch, t_collect = self.collect()
        if snap.version != self.round:
            raise RuntimeError("PPO sampler is not the current learner snapshot")
        t1 = time.time()
        v = batch.valid
        X = self.X(batch.raw_obs[v], batch.ttg[v])
        with torch.no_grad():
            Vv = self.critic(X)
        V = np.zeros(v.shape)
        V[v] = Vv.cpu().numpy()
        G = discounted_returns(batch.reward, v, self.gamma)
        adv_t, ret_t = gae_advantages(batch.reward, V, v, batch.objective_terminal, self.gamma, float(c["gae_lambda"]))
        adv = torch.as_tensor(adv_t[v], dtype=DTYPE, device=self.device)
        ret_n = self.critic.to_norm(torch.as_tensor(ret_t[v], dtype=DTYPE, device=self.device))
        old_vn = self.critic.to_norm(Vv)
        old_logp = torch.as_tensor(batch.behavior_logp[v], dtype=DTYPE, device=self.device)
        with torch.no_grad():
            terms0, _, kl_qp, kl_pq, ext0 = self.actor_terms(X, batch, v, 2.0)
        if self.disc:
            acts = torch.as_tensor(batch.action[v], device=self.device)
        else:
            u = torch.as_tensor(batch.latent[v], dtype=DTYPE, device=self.device)
        N = X.shape[0]
        n_mb = max(1, N // int(c["minibatch_size"]))
        old_vec = params_vector(self.actor)
        clipf, akl, gns, pgl, vl = [], [], [], [], []
        for _ in range(int(c["epochs"])):
            perm = self.streams["critic"].permutation(N)
            for mb in np.array_split(perm, n_mb):
                idx = torch.as_tensor(mb, device=self.device)
                if self.disc:
                    lp_all = self.actor(X[idx])
                    new_logp = lp_all.gather(-1, acts[idx][:, None]).squeeze(-1)
                    entropy = categorical_entropy(lp_all)
                else:
                    mu, ls = self.actor(X[idx])
                    new_logp = gaussian_logprob(u[idx], mu, ls)
                    entropy = gaussian_entropy(ls)
                logratio = new_logp - old_logp[idx]
                ratio = logratio.exp()
                with torch.no_grad():
                    akl.append(float(((ratio - 1) - logratio).mean()))
                    clipf.append(float(((ratio - 1).abs() > float(c["clip"])).double().mean()))
                a = adv[idx]
                if c["norm_adv"]:
                    a = (a - a.mean()) / (a.std() + 1e-8)
                pg = clipped_surrogate_loss(new_logp, old_logp[idx], a, float(c["clip"])).mean()
                vloss = ppo_value_loss(self.critic.forward_norm(X[idx]), old_vn[idx], ret_n[idx], float(c["clip"]),
                                       bool(c["clip_vloss"]))
                loss = pg - float(c["ent_coef"]) * entropy.mean() + float(c["vf_coef"]) * vloss
                if not bool(torch.isfinite(loss)):
                    raise FloatingPointError(f"non-finite PPO loss at round {self.round}")
                self.opt.zero_grad(set_to_none=True)
                loss.backward()
                gn = float(torch.nn.utils.clip_grad_norm_(self.ppo_params, float(c["max_grad_norm"])))
                if not math.isfinite(gn):
                    raise FloatingPointError(f"non-finite PPO gradient at round {self.round}")
                self.opt.step()
                gns.append(gn)
                pgl.append(float(pg.detach()))
                vl.append(float(vloss.detach()))
        self.opt.zero_grad(set_to_none=True)
        sk = self.step_kl(X, ext0)
        t_update = time.time() - t1
        m = self.common_metrics(snap, batch, kl_qp, kl_pq, terms0, ext0, V, G, v)
        m.update({"lr": lr, "clipfrac": float(np.mean(clipf)), "approx_kl_last": akl[-1],
                  "approx_kl_mean": float(np.mean(akl)), "grad_norm_mean": float(np.mean(gns)),
                  "grad_clip_fraction": float(np.mean([g > float(c["max_grad_norm"]) for g in gns])),
                  "pg_loss": float(np.mean(pgl)), "v_loss_norm": float(np.mean(vl)), "n_minibatch_updates": len(gns),
                  "actor_step_norm": float((params_vector(self.actor) - old_vec).norm()), "step_kl": sk,
                  "adv_raw_mean": float(adv.mean()), "adv_raw_std": float(adv.std()),
                  "collect_seconds": t_collect, "update_seconds": t_update})
        m["stage"] = binned({"A_raw": adv_t[v], "G_minus_V": G[v] - V[v]}, stage_bins(np.nonzero(v)[1], self.H))
        self._end_round(batch)
        return m

    def _end_round(self, batch) -> None:
        """New observation statistics enter only now (next policy version); push the snapshot."""
        self.norm.update(batch.raw_obs[batch.valid])
        self.ring.push(make_snapshot(self.round + 1, self.actor, self.norm))

    # -- diagnostics dump ------------------------------------------------------------------
    def maybe_diag(self):
        """Before a training round: save learner/critic/optimiser/normaliser + sampler snapshot (pre-update)."""
        fr = [f for f in self.cfg["diag_fractions"] if f not in self.diag_done and self.env_steps >= f * self.N]
        if not fr:
            return None
        f = min(fr)            # one checkpoint per fraction; a fraction crossed together with an earlier one is
        self.diag_done.append(f)  # taken at the next round (its own state and batch), never merged
        name = f"diag_{int(round(100 * f)):03d}"
        st = self.state_dict()
        st["sampler_snapshot"] = self.ring.sampler()
        torch.save(st, self.run_dir / "checkpoints" / f"{name}.pt")
        self._diag_name = name  # the batch collected next is this point's frozen buffer
        return name

    # -- main loop ---------------------------------------------------------------------------
    def run(self, stop_after_rounds: int | None = None) -> str:
        sp = self.run_dir / "status.json"
        if sp.exists() and read_json(sp)["state"] in TERMINAL_STATES:
            return read_json(sp)["state"]
        try:
            resumed = self.try_resume()
        except Exception as e:  # noqa: BLE001
            self.set_status("error", message=repr(e), traceback=traceback.format_exc())
            raise
        mp, ep = self.run_dir / "metrics.jsonl", self.run_dir / "eval.jsonl"
        if resumed:
            JsonlWriter.truncate_where(mp, lambda r: r["learner_round"] < self.round)
            JsonlWriter.truncate_where(ep, lambda r: r["env_steps"] <= self.env_steps and r["tag"] != "final")
        else:
            for p in (mp, ep):
                if p.exists():
                    p.unlink()
            write_json(self.run_dir / "manifest.json", self.manifest())
        mw, ew = JsonlWriter(mp), JsonlWriter(ep)
        self.set_status("running", resumed=resumed, session=self.res.session)
        done_now = 0
        try:
            if not resumed:
                self.do_eval("step0", ew, 0)
                self.checkpoint("latest")
            if not self.calibrated:
                self.calibrate()
                self.do_eval("calibration_end", ew, 1)
                self.checkpoint("calibrated")
                self.checkpoint("latest")
            while self.env_steps < self.N:
                diag = self.maybe_diag()
                t_round = time.time()
                m = self.train_round()
                self.round += 1
                m.update({"run_id": self.spec.run_id, "seed": self.spec.seed, "learner_round": self.round - 1,
                          "env_steps": self.env_steps, "eval_steps": self.eval_steps, "requested_lag": self.spec.lag,
                          "round_seconds": time.time() - t_round, "wall_seconds": self.res.snapshot()["wall_seconds"],
                          "diag_checkpoint": diag})
                mw.write(m)
                check_finite(self.actor, self.critic)
                if self.next_eval_k <= 9 and self.env_steps >= self.next_eval_k * self.N / 10:
                    if self.env_steps < self.N:  # the batch crossing N is evaluated by the final evaluation
                        self.do_eval("interval", ew, 1 + self.next_eval_k)
                    while self.next_eval_k <= 9 and self.env_steps >= self.next_eval_k * self.N / 10:
                        self.next_eval_k += 1
                if self.round % int(self.cfg["checkpoint_every_rounds"]) == 0:
                    self.checkpoint("latest")
                self.res.flush()
                done_now += 1
                if stop_after_rounds is not None and done_now >= stop_after_rounds and self.env_steps < self.N:
                    self.checkpoint("latest")
                    self.res.flush()
                    self.set_status("interrupted")
                    return "interrupted"
            self.do_eval("final", ew, 11, final=True)
            self.checkpoint("final")
            self.res.flush()
            self.set_status("complete")
            return "complete"
        except (FloatingPointError, SupportError) as e:
            self.res.flush()
            self.set_status("numerical_failure", message=repr(e), traceback=traceback.format_exc())
            return "numerical_failure"
        except Exception as e:  # noqa: BLE001
            self.res.flush()
            self.set_status("error", message=repr(e), traceback=traceback.format_exc())
            raise
        finally:
            mw.close()
            ew.close()

