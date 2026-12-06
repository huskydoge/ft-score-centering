"""FrozenLake-v1 (4x4, slippery) tabular TIS / TIS+SC trainer (FOLLOWUP_PROPOSAL.md section 3.1).

Actor: position logits theta[16, 4] (64 parameters, stationary; zero init = uniform policy, so J0 is the uniform
policy's success probability).  Each round: one frozen snapshot q = softmax(theta_{max(0, k-L)}) generates
8 groups x 8 complete trajectories on the REAL gymnasium env (H = 100, gamma = 1, own reset seed per trajectory,
independent action RNG); one Adam step (lr .01, clip 1) on

    L = -(1/64) sum_i sum_t A_it [w_it log p(a_it|s_it) - [sc] sum_b sg(q_b w_b) log p(b|s_it)]
        - entropy_coef * mean_transitions H(p(.|s))

w = min(rho, 2) detached, full action sum in the centre.  A_it = G_it - b_it with G the undiscounted return-to-go:
  group_loo:    b_i = mean of the other 7 trajectories' returns in its group (never includes trajectory i);
  oracle_state: b_it = V_q(s_it, t), exact finite-horizon DP of the behaviour snapshot.
Evaluation: exact DP success probability J(p) (no sampling error) at step 0, every 10% of N and after the last
batch, plus a small sampled check on the real env.  Every round also logs the EXACT expected reward update of the
estimator under (p, q) (cosine to grad J, drift norm) from the DP -- mechanism evidence, not a training result.
"""

from __future__ import annotations

import math
import os
import time
import traceback
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch

from ..estimators import categorical_actor_terms, categorical_entropy, categorical_kl
from ..harness import Resources
from ..oracles_mdp import SoftmaxPolicy, baseline_drift, expected_gradient, make_estimator, make_pair, targets
from ..utils import JsonlWriter, make_streams, read_json, rng_state, set_rng_state, sha256_obj, version_info, write_json
from . import frozenlake as fl
from .config import FURunSpec, followup_code_hash

TERMINAL_STATES = ("complete", "numerical_failure", "error", "budget_censored")
DTYPE = torch.float64


def resolve_fl_config(matrix: dict, spec: FURunSpec) -> dict:
    c = dict(matrix["frozenlake"])
    c.update(spec.overrides)
    c.update({"task": "frozenlake", "method": spec.method, "seed": spec.seed, "lag": spec.lag,
              "baseline": spec.overrides.get("baseline", c.get("baseline")),
              "nominal_steps": int(spec.nominal_steps or c["nominal_steps"]), "sc": spec.method == "tis_sc"})
    if c["baseline"] not in ("group_loo", "oracle_state"):
        raise ValueError(f"unknown FrozenLake baseline {c['baseline']!r}")
    return c


class FrozenLakeTrainer:
    trainer_name = "frozenlake_tabular"

    def __init__(self, spec: FURunSpec, matrix: dict, results_dir: str | Path, resolutions=None, extra_manifest=None):
        self.spec, self.cfg = spec, resolve_fl_config(matrix, spec)
        c = self.cfg
        self.run_dir = Path(results_dir) / "runs" / spec.run_id
        (self.run_dir / "checkpoints").mkdir(parents=True, exist_ok=True)
        self.extra_manifest = extra_manifest or {}
        self.res = Resources(self.run_dir, "cpu")
        self.res.code_hash = followup_code_hash()
        torch.set_num_threads(1)
        self.streams = make_streams(spec.seed)
        self.mdp, self.info = fl.build_frozenlake_mdp(c["map_name"], c["is_slippery"], int(c["horizon"]), float(c["gamma"]))
        self.S, self.A, self.H = self.mdp.S, self.mdp.A, self.mdp.H
        self.policy = SoftmaxPolicy("tabular", self.S, self.A, self.H)
        self.theta = torch.zeros(self.S, self.A, dtype=DTYPE, requires_grad=True)
        self.opt = torch.optim.Adam([self.theta], lr=float(c["actor_lr"]))
        self.ring: list[tuple[int, np.ndarray]] = [(0, self.theta.detach().numpy().copy())]
        self.envs = [gym.make(c["env_id"], map_name=c["map_name"], is_slippery=c["is_slippery"],
                              max_episode_steps=int(c["horizon"])) for _ in range(int(c["groups"]) * int(c["group_size"]))]
        self.eval_env = gym.make(c["env_id"], map_name=c["map_name"], is_slippery=c["is_slippery"],
                                 max_episode_steps=int(c["horizon"]))
        self.sc = bool(c["sc"])
        self.cap = float(c["tis_cap"])
        self.est = make_estimator("tis_sc" if self.sc else "tis", self.cap)
        self.round = self.env_steps = self.eval_steps = self.episodes = 0
        self.next_eval_k = 1
        self.J_star = fl.optimal_success(self.mdp)
        self.J0 = fl.uniform_success(self.mdp)

    # -- helpers ---------------------------------------------------------------------
    def J(self, logits: np.ndarray) -> float:
        return float(fl.success_probability(self.mdp, logits))

    def push(self) -> None:
        self.ring.append((self.round + 1, self.theta.detach().numpy().copy()))
        if len(self.ring) > int(self.spec.lag) + 1:
            self.ring.pop(0)

    def manifest(self) -> dict:
        m = {"run": self.spec.to_dict(), "trainer": self.trainer_name, "config": self.cfg,
             "config_hash": sha256_obj(self.cfg), "actor_params": int(self.theta.numel()), "critic_params": 0,
             "J_star": self.J_star, "J0": self.J0, "versions": version_info(), "code_hash": self.res.code_hash,
             "env_info": {k: v for k, v in self.info.items() if isinstance(v, (int, float, str, list))}}
        m.update(self.extra_manifest)
        return m

    def manifest_core(self) -> dict:
        return {"run": {k: v for k, v in self.spec.to_dict().items() if k != "device"},
                "config_hash": sha256_obj(self.cfg)}

    def set_status(self, state: str, **kw) -> None:
        write_json(self.run_dir / "status.json", {"state": state, "round": self.round, "env_steps": self.env_steps,
                                                   "eval_steps": self.eval_steps, "updated_unix": time.time(), **kw})

    def checkpoint(self, name: str) -> None:
        st = {"round": self.round, "env_steps": self.env_steps, "eval_steps": self.eval_steps,
              "episodes": self.episodes, "next_eval_k": self.next_eval_k, "theta": self.theta.detach().clone(),
              "opt": self.opt.state_dict(), "ring": [(v, x.copy()) for v, x in self.ring],
              "rng": rng_state(self.streams), "manifest_hash": sha256_obj(self.manifest_core()),
              "code_hash": self.res.code_hash}
        path = self.run_dir / "checkpoints" / f"{name}.pt"
        torch.save(st, path.with_suffix(".pt.tmp"))
        os.replace(path.with_suffix(".pt.tmp"), path)

    def try_resume(self) -> bool:
        path = self.run_dir / "checkpoints" / "latest.pt"
        if not path.exists():
            return False
        st = torch.load(path, weights_only=False)
        if st["manifest_hash"] != sha256_obj(self.manifest_core()) or st["code_hash"] != self.res.code_hash:
            raise RuntimeError(f"{self.spec.run_id}: config or code changed since the checkpoint; refusing resume")
        for k in ("round", "env_steps", "eval_steps", "episodes", "next_eval_k"):
            setattr(self, k, st[k])
        with torch.no_grad():
            self.theta.copy_(st["theta"])
        self.opt.load_state_dict(st["opt"])
        self.ring = [(v, x.copy()) for v, x in st["ring"]]
        set_rng_state(self.streams, st["rng"])
        return True

    # -- rollouts --------------------------------------------------------------------
    def rollout(self, logits_q: np.ndarray, n: int, rng: np.random.Generator, envs, seeds) -> list[dict]:
        lq = logits_q - logits_q.max(-1, keepdims=True)
        logq = lq - np.log(np.exp(lq).sum(-1, keepdims=True))
        out = []
        for k in range(n):
            env = envs[k % len(envs)]
            s, _ = env.reset(seed=int(seeds[k]))
            S, Acts, R = [], [], []
            while True:
                q = np.exp(logq[s])
                a = int(min(np.searchsorted(np.cumsum(q), rng.random() * q.sum(), side="right"), self.A - 1))
                s2, r, te, tr, _ = env.step(a)
                S.append(int(s))
                Acts.append(a)
                R.append(float(r))
                s = s2
                if te or tr:
                    break
            out.append({"s": np.array(S), "a": np.array(Acts), "r": np.array(R), "logq": logq, "seed": int(seeds[k])})
        return out

    # -- one round -------------------------------------------------------------------------
    def train_round(self) -> dict:
        c = self.cfg
        t0 = time.time()
        version, logits_q = self.ring[0]
        n = int(c["groups"]) * int(c["group_size"])
        seeds = self.streams["env"].integers(0, 600_000_000, size=n)
        trajs = self.rollout(logits_q, n, self.streams["rollout"], self.envs, seeds)
        self.episodes += n
        n_tr = int(sum(len(t["s"]) for t in trajs))
        self.env_steps += n_tr
        self.res.train_transitions += n_tr
        G0 = np.array([t["r"].sum() for t in trajs])
        gs = int(c["group_size"])
        lq_tab = trajs[0]["logq"]
        if c["baseline"] == "oracle_state":
            Vq = fl.exact_values(self.mdp, np.exp(lq_tab))["V"]          # [H+1, S]
        states, acts, coefs, ts = [], [], [], []
        for i, t in enumerate(trajs):
            T = len(t["s"])
            Gt = np.cumsum(t["r"][::-1])[::-1]                            # undiscounted return-to-go
            if c["baseline"] == "group_loo":
                g = i // gs
                others = [j for j in range(g * gs, (g + 1) * gs) if j != i]
                b = np.full(T, G0[others].mean())
            else:
                b = Vq[np.arange(T), t["s"]]
            states.append(t["s"])
            acts.append(t["a"])
            coefs.append((Gt - b) / n)
            ts.append(np.arange(T))
        s_all, a_all = np.concatenate(states), np.concatenate(acts)
        coef = torch.as_tensor(np.concatenate(coefs), dtype=DTYPE)
        logp_all = torch.log_softmax(self.theta, -1)
        logp = logp_all[torch.as_tensor(s_all)]
        logq = torch.as_tensor(lq_tab[s_all], dtype=DTYPE)
        terms = categorical_actor_terms(logp, logq, torch.as_tensor(a_all), "tis", True, self.cap)
        ent = categorical_entropy(logp)
        main_loss = -(coef * terms.main).sum()
        corr_loss = (coef * terms.correction).sum()
        g_main = torch.autograd.grad(main_loss, self.theta, retain_graph=True)[0]
        g_corr = torch.autograd.grad(corr_loss, self.theta, retain_graph=True)[0]
        g_ent = torch.autograd.grad(-float(c["entropy_coef"]) * ent.mean(), self.theta)[0]
        total = g_main + (g_corr if self.sc else 0.0) + g_ent
        raw = float(total.norm())
        if not math.isfinite(raw):
            raise FloatingPointError("non-finite FrozenLake gradient")
        scale = min(1.0, float(c["actor_max_grad_norm"]) / (raw + 1e-12))
        old = self.theta.detach().clone()
        self.theta.grad = total * scale
        self.opt.step()
        self.opt.zero_grad(set_to_none=True)
        # exact mechanism quantities for this round's (p, q), reward part only (no entropy, no optimiser)
        p_old = old.numpy()
        exact = self.exact_round(p_old, lq_tab)
        with torch.no_grad():
            lp_old = torch.log_softmax(old, -1)[torch.as_tensor(s_all)]
            kl_qp = categorical_kl(logq, lp_old)
            p_ = lp_old.exp()
            q_ = logq.exp()
            tail = (p_ - self.cap * q_).clamp(min=0).sum(-1)
            step_kl = categorical_kl(lp_old, torch.log_softmax(self.theta, -1)[torch.as_tensor(s_all)])
        r = terms.ratio
        self.push()
        A_np = coef.numpy() * n
        t_all = np.concatenate(ts)
        return {"realized_lag": self.round - version, "behavior_version": version, "batch_transitions": n_tr,
                "batch_success": float(G0.mean()), "kl_q_p_mean": float(kl_qp.mean()), "tail_mass": float(tail.mean()),
                "clip_fraction": float((r > self.cap * (1 + 1e-9)).double().mean()),
                "adv_mean": float(A_np.mean()), "adv_mean_t0": float(A_np[t_all == 0].mean()),
                "adv_mean_t_gt0": float(A_np[t_all > 0].mean()) if (t_all > 0).any() else float("nan"),
                "actor_grad_norm_raw": raw, "grad_clip_scale": scale, "main_grad_norm": float(g_main.norm()),
                "center_grad_norm": float(g_corr.norm()), "center_applied": self.sc,
                "entropy": float(ent.detach().mean()), "step_kl": float(step_kl.mean()),
                "actor_step_norm": float((self.theta.detach() - old).norm()),
                "J_learner_pre": exact["J_p"], "J_behavior": exact["J_q"], **exact["metrics"],
                "round_seconds_collect_update": time.time() - t0}

    def exact_round(self, logits_p: np.ndarray, logq_tab: np.ndarray) -> dict:
        """Exact expected reward update E of this round's estimator vs g* = grad J(p) (DP, float64)."""
        pair = fl.mask_pair(make_pair(self.mdp, self.policy, torch.as_tensor(logits_p.ravel()), np.exp(logq_tab)))
        g_star = targets(pair)["g_star"]
        H, S = self.H, self.S
        if self.cfg["baseline"] == "oracle_state":
            b = pair.Vq[:-1].copy()
        else:  # E[group LOO baseline] = V_q(s0, 0): independent of the trajectory it is applied to
            b = np.full((H, S), float(pair.Jq))
        E = expected_gradient(pair, self.est, b)
        E_other = expected_gradient(pair, make_estimator("tis" if self.sc else "tis_sc", self.cap), b)
        drift = baseline_drift(pair, "tis", b, self.cap)
        nrm = float(np.linalg.norm(g_star))
        cos = lambda x, y: float(x @ y / (np.linalg.norm(x) * np.linalg.norm(y))) if np.linalg.norm(x) > 1e-14 \
            and np.linalg.norm(y) > 1e-14 else float("nan")  # noqa: E731
        return {"J_p": float(pair.Jp), "J_q": float(pair.Jq),
                "metrics": {"exact_g_star_norm": nrm, "exact_cos_E_gstar": cos(E, g_star),
                            "exact_cos_other_gstar": cos(E_other, g_star),
                            "exact_rel_bias": float(np.linalg.norm(E - g_star) / nrm) if nrm > 1e-14 else float("nan"),
                            "exact_drift_norm": float(np.linalg.norm(drift)),
                            "exact_rel_drift": float(np.linalg.norm(drift) / nrm) if nrm > 1e-14 else float("nan")}}

    # -- evaluation ------------------------------------------------------------------------
    def do_eval(self, tag: str, writer: JsonlWriter, idx: int) -> None:
        logits = self.theta.detach().numpy().copy()
        J = self.J(logits)
        n = int(self.cfg["eval"]["sampled_episodes"])
        rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([int(self.spec.seed), 0xE7A1, idx])))
        seeds = [700_000_000 + 3_000_000 + 1000 * idx + k for k in range(n)]
        tr = self.rollout(logits, n, rng, [self.eval_env], seeds)
        U = np.array([t["r"].sum() for t in tr])
        n_tr = int(sum(len(t["s"]) for t in tr))
        self.eval_steps += n_tr
        self.res.eval_transitions += n_tr
        writer.write({"run_id": self.spec.run_id, "tag": tag, "eval_index": idx, "learner_round": self.round,
                      "env_steps": self.env_steps, "eval_steps": self.eval_steps,
                      "learner": {"undisc_return": J, "disc_return": J, "exact_success": J, "exact": True,
                                  "sampled_success": float(U.mean()), "sampled_episodes": n, "transitions": n_tr},
                      "J_star": self.J_star, "J0": self.J0})

    def run(self, stop_after_rounds: int | None = None) -> str:
        sp = self.run_dir / "status.json"
        if sp.exists() and read_json(sp)["state"] in TERMINAL_STATES:
            return read_json(sp)["state"]
        try:
            resumed = self.try_resume()
        except Exception as e:  # noqa: BLE001
            self.set_status("error", message=repr(e))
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
        self.set_status("running", resumed=resumed)
        N = int(self.cfg["nominal_steps"])
        done = 0
        try:
            if not resumed:
                self.do_eval("step0", ew, 0)
                self.checkpoint("initial")
                self.checkpoint("latest")
            while self.env_steps < N:
                t_r = time.time()
                m = self.train_round()
                self.round += 1
                m.update({"run_id": self.spec.run_id, "seed": self.spec.seed, "learner_round": self.round - 1,
                          "env_steps": self.env_steps, "requested_lag": self.spec.lag,
                          "round_seconds": time.time() - t_r})
                mw.write(m)
                if self.next_eval_k <= 9 and self.env_steps >= self.next_eval_k * N / 10:
                    if self.env_steps < N:
                        self.do_eval("interval", ew, 1 + self.next_eval_k)
                    while self.next_eval_k <= 9 and self.env_steps >= self.next_eval_k * N / 10:
                        self.next_eval_k += 1
                if self.round % 10 == 0:
                    self.checkpoint("latest")
                self.res.flush()
                done += 1
                if stop_after_rounds is not None and done >= stop_after_rounds and self.env_steps < N:
                    self.checkpoint("latest")
                    self.set_status("interrupted")
                    return "interrupted"
            self.do_eval("final", ew, 11)
            self.checkpoint("final")
            self.res.flush()
            self.set_status("complete", final_exact_success=self.J(self.theta.detach().numpy()))
            return "complete"
        except FloatingPointError as e:
            self.res.flush()
            self.set_status("numerical_failure", message=repr(e))
            return "numerical_failure"
        except Exception as e:  # noqa: BLE001
            self.res.flush()
            self.set_status("error", message=repr(e), traceback=traceback.format_exc())
            raise
        finally:
            mw.close()
            ew.close()
