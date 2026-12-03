"""Stage 2 direction diagnostic D (configs/next_phase/DESIGN.md section 6; SC_NEXT_PHASE_DECISION.md section 3).

Question: at a training state, does the change SC makes to the actor update point uphill or downhill on the true
objective?  And does SC make the update better or worse aligned with the true gradient?

A state is a pre-update diagnostic checkpoint `<run>/checkpoints/diag_XXX.pt` of a TIS+GAE run (learner, critic,
Adam state of the actor, learner normaliser `norm`, behaviour snapshot `sampler_snapshot` of that round), loaded
with sc_rl.followup.diagnose.load_diag.  Everything uses the run's own config: gamma, gae_lambda, tis_cap, aux_k,
entropy_coef, actor_max_grad_norm, actor_lr, batch_target_transitions, env_slots, horizon and baseline.  Nothing
here trains, and no training or frozen-analysis file is touched.

BEHAVIOUR side (q = the round's behaviour snapshot).  `beh_batches` fresh complete-episode batches are collected
with sc_rl.followup.core.collect_batch (SlotEnvs(env_id, env_slots, H), BehaviorPolicy(actor, sampler_snapshot),
target = batch_target_transitions).  On each batch, behaviour_vectors repeats the trainer's tis_gae train_round
step by step:
* X uses the learner normaliser;
* V comes from the run's baseline (the critic, or critic.mu0 for 'constant');
* GAE uses objective terminals, and A_used is batch-normalised;
* the actor terms come from the estimator calls of FollowupTrainer.actor_terms (categorical: exact action sum;
  Gaussian: K auxiliary draws from a dedicated deterministic RNG);
* the three gradients are those of FollowupTrainer.actor_step:
  g_main = grad(-mean(A terms.main)), g_corr = grad(mean(A terms.correction)), g_ent = grad(-ent_coef mean H).
Both arms are computed on every batch, whichever arm the run was.  The descent totals are off = g_main + g_ent and
sc = g_main + g_corr + g_ent.  Each total is clipped to actor_max_grad_norm as actor_step does.  Then one Adam step
is taken from a fresh deep copy of the saved actor optimiser state.  Kept per batch, in ASCENT convention:
    a_off = -(g_main + g_ent),  c = -g_corr (what SC adds to the ascent direction),  a_sc = a_off + c,
    step_off / step_sc = theta_new - theta_old (the actual parameter change of each arm),
and with include_is also the untruncated-IS direction: a_is = -(g_main_IS + g_ent), with main = rho log p from the
estimator's weight kind "is", and its clipped Adam step step_is.  With w = rho, m_rho = E_q[rho z] = E_p[z] = 0,
so SC is the identity under untruncated IS: a_is is both arms.

ON-POLICY side (p = the learner: actor + learner normaliser, i.e. the policy evaluation uses).  `onp_batches`
complete-episode batches, collected the same way.  Two ascent estimates per batch:
* gJ estimates the gradient of the evaluation objective J = E_p[sum_{t<T} r_t] (undiscounted, finite horizon H,
  complete episodes):
      gJ_b = (1 / Ebar) sum_{episodes e in b} sum_t grad log p(a_t | x_t) (R_t - b(x_t)),
  where R_t is the undiscounted reward-to-go to the episode's end and b(x_t) = critic(X_t) is in physical units.
  The critic is used even for baseline-'constant' runs; the saved critic is fitted.  Why this is unbiased:
  - x_t = (normalised obs, time-to-go) is the policy's whole input, and episodes run to termination or H.  So J
    is the expectation of the full-episode return, and the score-function identity gives
    grad J = E[sum_t grad log p(a_t | x_t) R_t] (causality drops rewards before t).
  - Any b that depends only on what is known before a_t is drawn has E[grad log p(a_t|x_t) b(x_t) | x_t] =
    b(x_t) E_{a~p(.|x_t)}[grad log p(a|x_t)] = 0.  This holds for the critic of (obs, time-to-go) even though it
    was fitted to discounted lambda-returns.  A baseline that fits poorly costs variance only.
  - Normaliser.  collect_batch keeps starting episodes while fewer than `target` transitions have been
    collected, so the episode count per batch is random.  The decision to start an episode never depends on
    that episode's own outcome, so by Wald's identity the per-batch episode SUM gJ_sum_b has
    E[gJ_sum_b] = E[n_b] grad J exactly.  Dividing each batch by its own realised count n_b would give a
    per-batch ratio estimator, which is biased at O(1/n_b) in direction whenever episode length correlates with
    the episode's gradient (about 9 episodes per Lunar batch here).  Instead every batch is divided by one common
    positive scalar Ebar = the mean episode count over all on-policy batches of the checkpoint.  Consequences:
    * every scale-free statistic of gJ (cos.*.gJ, dcos.*.gJ, proj.*.gJ, gainn.*.gJ, cos.gS.gJ) is EXACTLY the
      same with or without the division, because a common positive factor cancels in the U-statistic ratios
      (and in each leave-one-out value);
    * the raw-scale gJ quantities (gain.*.gJ, dot.*.gJ, sqnorm.gJ, norm.gJ, noise.gJ, noise_b.gJ) are ratio
      estimators, since Ebar is computed from the same batches: their relative bias is O(1/(B Ebar)).  Their
      jackknife SE includes the variability of Ebar, which is recomputed from the kept groups in every
      leave-one-out value (noise_b.gJ has no SE).
  - Option gj_baseline="fit".  The critic was fitted to DISCOUNTED targets (gamma 0.99), so it is a poor
    baseline for an undiscounted reward-to-go over up to 1000 steps.  On Hopper diag_050 this inflates
    tr Var(gJ_batch) about 30x; on Lunar it changes little.  "fit" first collects fit_batches extra on-policy
    batches from their own seed range.  On them it fits a least-squares map from baseline_features (the critic's
    last hidden layer, a ttg polynomial and the critic value) to R_t.  Those batches enter nothing else, so the
    fitted baseline is a fixed function of (obs, time-to-go) and the argument above still applies: unbiased,
    and the groups stay independent.
* gS is the lag-0 version of the trainer's own surrogate: gS_b = (1/N_b) sum_t grad log p(a_t|x_t) A_used,t.
  A_used is the batch-normalised GAE of this on-policy batch, computed exactly as the trainer would (run
  baseline, run lambda, w = 1, no entropy term).  E[gS] is what the trainer's actor gradient would point to
  without staleness.

ESTIMATORS (analyze_groups).  The batches of each side are split into G contiguous groups of equal size (beh and
onp batch counts must be multiples of G), and only the G group means are used: they are i.i.d. within a side, and
the two sides are independent.
* Behaviour vector x, on-policy target y (independent sides): <E x, E y> = xbar . ybar (unbiased).
* Same side: ||E x||^2 = sum_{g != h} <x_g, x_h> / (G (G - 1)) (U-statistic, unbiased, may be <= 0), and
  <E x, E x'> = sum_{g != h} <x_g, x'_h> / (G (G - 1)) for two vectors from the same batches.  This also covers
  cos(E gS, E gJ): both come from the same on-policy batches.
* cos(E x, E y) is the ratio of these.  If a squared-norm estimate it needs is <= 0, the cosine is NaN and
  flagged `noise_dominated`.  A ratio of unbiased U-statistics can leave [-1, 1] when a denominator is
  underestimated; the raw estimate is kept and flagged `out_of_range` (the flags take the precedence
  noise_dominated > jackknife_undefined > out_of_range).  The raw U-statistic numerators are reported as
  `dot.<x>.<y>` (and gain.*), next to sqnorm.*, so that summarize can pool numerators and denominators.
* Every scalar gets a delete-one-group jackknife SE, sqrt((G-1)/G sum_g (theta_(g) - theta_(.))^2).  Cross-side
  quantities delete group g of both sides jointly: (x_g, y_g) are i.i.d. pairs.  If a leave-one-out value is
  undefined, the SE is NaN and flagged `jackknife_undefined`.  z = est / se.  With G groups, z is referred to a
  t distribution with df = G - 1 (not the normal): each entry carries "df" and the two-sided t p-value "p".
  At G = 16 the two-sided 5 % critical value is 2.13 (P(|t_15| > 2) = 0.064); at G = 32 it is 2.04.
* Batch-level noise trace of x: tr Var(x_batch) = (B/G) sum_g ||x_g - xbar||^2 / (G - 1), from the group means
  (jackknifed).  An all-batch version from per-batch sums of squares (no SE) is reported as `noise_b.*`.

Reproducibility.  The environment reset seeds are drawn from [1e9, 1.5e9) on the behaviour side, from
[1.5e9, 1.9e9) on the on-policy side and from [1.9e9, 2e9) for the baseline-fit batches.  Training seeds are
< 6e8 (FollowupTrainer.seed_source) and eval seeds are 7e8 + ..., so all of these are disjoint.  The seeds come
from generators seeded by SeedSequence([seed, crc32(run_id), crc32(name), side]).  Separate children drive env
seeds, actions and Gaussian auxiliary draws.  The same seed gives the same numbers.

Jackknife calibration (tests/next_phase/test_stage2_direction.py).  When the signal term dominates, the mean
jackknife variance is within ~10 % of the true sampling variance.  When the means are ~0 (noise-dominated
squared norms), it is conservative: up to ~2x the variance, ~1.45x the SE.  This is the Efron-Stein upward bias
of a U-statistic's degenerate term.  This is a statement about the mean variance; interval coverage of
est +- t_{G-1} * SE is only approximate for ratio statistics at small G.

Pooling (summarize).  Per (cell, arm): the mean of per-checkpoint estimates with a t interval over seed means
(df = n_seeds - 1; `seed_t_ci95`), and a seed-level percentile bootstrap kept only as a descriptive range
(`seed_boot_pct95_descriptive`: with 3 seeds it can never be wider than [min, max] of the seed means and
covers the true mean ~75 % of the time).  Non-finite (noise-dominated) checkpoints are dropped from that mean,
which conditions it on the estimated squared norm being > 0; so for every ratio statistic summarize also
reports the `stacked` value: the same ratio of numerator and denominator U-statistics summed over ALL
checkpoints (the cosine of the stacked vectors (E x_1, ..., E x_n) and (E y_1, ..., E y_n)), with a
delete-one-seed jackknife t interval.  It has no selection and should be preferred whenever checkpoints were
flagged.
"""

from __future__ import annotations

import copy
import math
import os
import time
import zlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from ...diagnostics import params_vector
from ...estimators import (categorical_actor_terms, categorical_entropy, gaussian_actor_terms, gaussian_entropy,
                           gaussian_logprob)
from ...followup import diagnose as D
from ...followup.config import followup_code_hash
from ...followup.core import BehaviorPolicy, ObsNormalizer, SlotEnvs, collect_batch, features, make_snapshot
from ...train_ppo import gae_advantages
from ...utils import read_json, write_json

DTYPE = torch.float64
SEED_RANGES = {"beh": (1_000_000_000, 1_500_000_000), "onp": (1_500_000_000, 1_900_000_000),
               "fit": (1_900_000_000, 2_000_000_000)}
SIDE_CODES = {"beh": 0xBE4A, "onp": 0x09A7, "fit": 0xF17B}
GJ_BASELINES = ("critic", "fit")
BEH_STORED = ("a_off", "c", "step_off", "step_sc")          # group means kept in the npz
IS_STORED = ("a_is", "step_is")
ONP_STORED = ("gJ", "gS")
BEH_DIRECTIONS = ("c", "a_off", "a_sc", "step_off", "step_sc")
TARGETS = ("gJ", "gS")
FORMAT = "np_stage2_direction_v2"   # v2: dot.* / df / p / out_of_range, Ebar in the jackknife, effective-K resume
COS_PREFIX = "cos."


class DirectionError(ValueError):
    """The checkpoint cannot be used for the direction diagnostic (wrong algo, missing files, bad settings)."""


# ----------------------------------------------------------------------------
# checkpoint context
# ----------------------------------------------------------------------------


@dataclass
class DirCtx:
    run_dir: Path
    name: str
    run_id: str
    manifest: dict
    cfg: dict
    state: dict
    actor: torch.nn.Module
    critic: torch.nn.Module
    disc: bool
    cap: float
    K: int | None
    ent_coef: float
    baseline: str
    saved: dict                      # the load_diag dict (saved batch, X, A_used) for fidelity checks

    def X(self, raw: np.ndarray, ttg: np.ndarray) -> torch.Tensor:
        """Learner-normaliser features, as FollowupTrainer.X (the normaliser is frozen for the round)."""
        return torch.as_tensor(features(self.state["norm"], raw, ttg), dtype=DTYPE)

    def baseline_values(self, X: torch.Tensor) -> torch.Tensor:
        """FollowupTrainer.baseline_values: the critic, or the calibrated constant mu0 for baseline 'constant'."""
        with torch.no_grad():
            if self.baseline == "constant":
                return self.critic.mu0.expand(X.shape[0]).clone()
            return self.critic(X)

    @property
    def params(self) -> list:
        return list(self.actor.parameters())

    @property
    def n_params(self) -> int:
        return sum(p.numel() for p in self.actor.parameters())


def check_algo(run_dir: Path) -> dict:
    """The run manifest, after refusing anything but TIS+GAE (V-trace / PPO have other actor coefficients)."""
    mp = Path(run_dir) / "manifest.json"
    if not mp.exists():
        raise DirectionError(f"{run_dir}: no manifest.json")
    man = read_json(mp)
    algo = man["config"].get("algo")
    if algo != "tis_gae":
        raise DirectionError(f"{Path(run_dir).name}: the direction diagnostic is defined for algo tis_gae only "
                             f"(TIS+GAE, batch-normalised GAE actor coefficient); this run is {algo!r}")
    return man


def load_context(run_dir: str | Path, name: str, K: int | None = None) -> DirCtx:
    run_dir = Path(run_dir)
    man = check_algo(run_dir)
    d = D.load_diag(run_dir, name)
    if d is None:
        raise DirectionError(f"{run_dir.name}: {name} checkpoint or its batch is missing")
    st, cfg = d["state"], d["cfg"]
    if "actor_opt" not in st or "sampler_snapshot" not in st:
        raise DirectionError(f"{run_dir.name}/{name}: checkpoint lacks actor_opt or sampler_snapshot")
    disc = d["actor"].kind == "categorical"
    if not disc and K is None:
        K = int(cfg["aux_k"])
    return DirCtx(run_dir=run_dir, name=name, run_id=run_dir.name, manifest=man, cfg=cfg, state=st,
                  actor=d["actor"], critic=d["critic"], disc=disc, cap=float(cfg["tis_cap"]),
                  K=None if disc else int(K), ent_coef=float(cfg.get("entropy_coef", 0.0)),
                  baseline=str(cfg.get("baseline", "critic")), saved=d)


def saved_batch(ctx: DirCtx) -> dict:
    """The round's own saved batch (diag/<name>_batch.npz) in the flat layout behaviour_vectors takes."""
    return ctx.saved["batch"]


def run_aux_draws(ctx: DirCtx, n: int) -> torch.Tensor:
    """The run's own auxiliary draws of that round, from the checkpoint's saved 'aux' stream state.

    The checkpoint is written before the round, and the round draws aux only in actor_terms."""
    g = np.random.Generator(np.random.PCG64())
    g.bit_generator.state = ctx.state["rng"]["aux"]
    return torch.as_tensor(g.standard_normal((int(n), int(ctx.cfg["aux_k"]), ctx.actor.act_dim)), dtype=DTYPE)


def flat_episode_batch(batch) -> dict:
    """EpisodeBatch -> the layout of diagnose.load_diag: [E, H] grids for valid / reward / objective_terminal, the
    rest flattened over valid transitions in the trainer's row-major order (batch.x[batch.valid])."""
    v = batch.valid
    b = {"valid": v, "reward": batch.reward, "objective_terminal": batch.objective_terminal,
         "raw_obs": batch.raw_obs[v], "ttg": batch.ttg[v], "action": batch.action[v],
         "behavior_logp": batch.behavior_logp[v], "length": batch.length, "episode_seed": batch.episode_seed}
    for k in ("logq", "latent", "mu_q", "log_std_q"):
        x = getattr(batch, k)
        if x is not None:
            b[k] = x[v]
    return b


# ----------------------------------------------------------------------------
# per-batch pieces (trainer replication)
# ----------------------------------------------------------------------------


def _grads(loss: torch.Tensor, params: list) -> list[torch.Tensor]:
    if not loss.requires_grad:
        return [torch.zeros_like(p) for p in params]
    gs = torch.autograd.grad(loss, params, retain_graph=True, allow_unused=True)
    return [torch.zeros_like(p) if g is None else g for g, p in zip(gs, params)]


def _flat(gs) -> torch.Tensor:
    return torch.cat([g.flatten() for g in gs])


def normalised_gae(ctx: DirCtx, b: dict, X: torch.Tensor) -> tuple[np.ndarray, float, float]:
    """A_used of FollowupTrainer.train_round (tis_gae): GAE with the run baseline cached before any critic fit, no
    bootstrap at objective terminals, then (A - mean) / (std + adv_norm_eps) over the batch."""
    v = b["valid"]
    V = np.zeros(v.shape)
    V[v] = ctx.baseline_values(X).cpu().numpy()
    A_t, _ = gae_advantages(b["reward"], V, v, b["objective_terminal"], float(ctx.cfg["gamma"]),
                            float(ctx.cfg["gae_lambda"]))
    a = A_t[v]
    mu, sd = float(a.mean()), float(a.std())
    return (a - mu) / (sd + float(ctx.cfg["adv_norm_eps"])), mu, sd


def actor_terms(ctx: DirCtx, X: torch.Tensor, b: dict, cap: float, aux: torch.Tensor | None, kind: str = "tis",
                use_sc: bool = True):
    """(terms, entropy, tail mass per state) by the estimator calls of FollowupTrainer.actor_terms."""
    if ctx.disc:
        logp = ctx.actor(X)
        logq = torch.as_tensor(b["logq"], dtype=DTYPE)
        acts = torch.as_tensor(b["action"])
        terms = categorical_actor_terms(logp, logq, acts, kind, use_sc, cap)
        ent = categorical_entropy(logp)
        with torch.no_grad():
            tail = (logp.detach().exp() - cap * logq.exp()).clamp(min=0).sum(-1)       # exact E_q[(rho - c)_+]
        return terms, ent, tail
    mu, ls = ctx.actor(X)
    mu_q = torch.as_tensor(b["mu_q"], dtype=DTYPE)
    ls_q = torch.as_tensor(b["log_std_q"], dtype=DTYPE)
    u = torch.as_tensor(b["latent"], dtype=DTYPE)
    terms = gaussian_actor_terms(mu, ls, mu_q, ls_q, u, kind, use_sc, cap, aux)
    ent = gaussian_entropy(ls)
    tail = None
    if aux is not None:
        with torch.no_grad():
            au = mu_q[:, None, :] + ls_q.exp()[:, None, :] * aux
            lr_aux = gaussian_logprob(au, mu.detach()[:, None, :], ls.detach()[:, None, :]) \
                - gaussian_logprob(au, mu_q[:, None, :], ls_q[:, None, :])
            tail = (lr_aux.exp() - cap).clamp(min=0).mean(-1)                           # K-sample estimate
    return terms, ent, tail


def adam_step(ctx: DirCtx, total: list[torch.Tensor]) -> tuple[torch.Tensor, dict]:
    """FollowupTrainer.actor_step's update for the descent gradient `total`: clip to actor_max_grad_norm, then one
    Adam step from a fresh deep copy of the saved optimiser state.  Returns (theta_new - theta_old, info)."""
    raw = float(_flat(total).norm())
    if not math.isfinite(raw):
        raise FloatingPointError(f"{ctx.run_id}/{ctx.name}: non-finite actor gradient")
    scale = min(1.0, float(ctx.cfg["actor_max_grad_norm"]) / (raw + 1e-12))
    a2 = copy.deepcopy(ctx.actor)
    opt = torch.optim.Adam(a2.parameters(), lr=float(ctx.cfg["actor_lr"]))
    opt.load_state_dict(copy.deepcopy(ctx.state["actor_opt"]))     # load_state_dict aliases same-dtype tensors
    old = params_vector(a2)
    for p, g in zip(a2.parameters(), total):
        p.grad = g.detach() * scale
    opt.step()
    return params_vector(a2) - old, {"raw": raw, "scale": scale}


def behaviour_vectors(ctx: DirCtx, b: dict, aux: torch.Tensor | None = None,
                      aux_rng: np.random.Generator | None = None, ent_coef: float | None = None,
                      include_is: bool = False) -> dict:
    """One behaviour batch, both arms, exactly as the trainer's tis_gae round (see the module docstring).

    aux: Gaussian auxiliary draws [N, K, d] to use as given.  Otherwise they are drawn from aux_rng with K =
    ctx.K.  ent_coef overrides the run's entropy coefficient; 0 matches diagnose.frozen_buffer_check, which has
    no entropy term.  Returns flat float64 vectors (ascent convention) and per-batch scalars."""
    v = b["valid"]
    X = ctx.X(b["raw_obs"], b["ttg"])
    N = int(X.shape[0])
    A_used, mu_a, sd_a = normalised_gae(ctx, b, X)
    if not ctx.disc and aux is None:
        if aux_rng is None:
            raise ValueError("a Gaussian actor needs aux draws or aux_rng")
        aux = torch.as_tensor(aux_rng.standard_normal((N, int(ctx.K), ctx.actor.act_dim)), dtype=DTYPE)
    terms, ent, tail = actor_terms(ctx, X, b, ctx.cap, aux)
    coef = torch.as_tensor(A_used, dtype=DTYPE)
    params = ctx.params
    g_main = _grads(-(coef * terms.main).mean(), params)
    g_corr = _grads((coef * terms.correction).mean(), params)
    ec = ctx.ent_coef if ent_coef is None else float(ent_coef)
    g_ent = _grads(-ec * ent.mean(), params) if ec else [torch.zeros_like(p) for p in params]
    tot_off = [a + 0.0 + e for a, e in zip(g_main, g_ent)]            # the trainer's sum with use_sc false / true
    tot_sc = [a + c + e for a, c, e in zip(g_main, g_corr, g_ent)]
    step_off, i_off = adam_step(ctx, tot_off)
    step_sc, i_sc = adam_step(ctx, tot_sc)
    fm, fc, fe = _flat(g_main), _flat(g_corr), _flat(g_ent)
    out = {"a_off": -_flat(tot_off), "c": -fc, "a_sc": -_flat(tot_sc), "step_off": step_off, "step_sc": step_sc}
    sc = {"n": N, "episodes": int(v.shape[0]), "tail_mass": float(tail.mean()) if tail is not None else float("nan"),
          "main_norm": float(fm.norm()), "corr_norm": float(fc.norm()), "ent_norm": float(fe.norm()),
          "raw_off": i_off["raw"], "raw_sc": i_sc["raw"], "scale_off": i_off["scale"], "scale_sc": i_sc["scale"],
          "step_off_norm": float(step_off.norm()), "step_sc_norm": float(step_sc.norm()),
          "adv_raw_mean": mu_a, "adv_raw_std": sd_a,
          "taken_tail_mass": float((terms.ratio - ctx.cap).clamp(min=0).mean()),
          "clip_fraction": float((terms.ratio > ctx.cap * (1 + 1e-9)).double().mean())}
    if include_is:                                                    # untruncated IS: w = rho, centre = 0
        t_is, _, _ = actor_terms(ctx, X, b, ctx.cap, None, kind="is", use_sc=False)
        g_is = _grads(-(coef * t_is.main).mean(), params)
        tot_is = [a + 0.0 + e for a, e in zip(g_is, g_ent)]
        step_is, i_is = adam_step(ctx, tot_is)
        out["a_is"], out["step_is"] = -_flat(tot_is), step_is
        sc.update({"raw_is": i_is["raw"], "scale_is": i_is["scale"], "step_is_norm": float(step_is.norm())})
    out = {k: x.detach().cpu().numpy().astype(np.float64) for k, x in out.items()}
    out["scalars"] = sc
    return out


def reward_to_go(b: dict) -> np.ndarray:
    """Undiscounted reward-to-go to the episode's end, per valid transition (row-major order)."""
    v = b["valid"]
    r = np.where(v, b["reward"], 0.0)
    return np.flip(np.cumsum(np.flip(r, 1), 1), 1)[v]


def baseline_features(ctx: DirCtx, X: torch.Tensor) -> np.ndarray:
    """Features of the optional fitted gJ baseline: the saved critic's last hidden layer, [1, ttg, ttg^2, ttg^3] and
    the critic value.  All are functions of (obs, time-to-go) only, so any fixed linear map of them is a valid
    baseline."""
    mods = list(ctx.critic.net.children())
    if not isinstance(mods[-1], torch.nn.Linear):
        raise DirectionError("unexpected critic layout (last layer is not Linear)")
    with torch.no_grad():
        h = X
        for m in mods[:-1]:
            h = m(h)
        v = ctx.critic(X)
    t = X[:, -1]                                                     # features() puts time-to-go last
    return torch.cat([h, torch.stack([torch.ones_like(t), t, t ** 2, t ** 3], 1), v[:, None]], 1).numpy()


def fit_gj_baseline(ctx: DirCtx, batches: list[dict]) -> tuple[np.ndarray, dict]:
    """Least-squares fit of the undiscounted reward-to-go on baseline_features, on separate on-policy batches.
    These batches are never used in a gradient estimate.  So the fitted baseline is a fixed function of
    (obs, time-to-go), independent of every measurement batch: gJ stays unbiased, and its groups stay
    independent."""
    F = np.concatenate([baseline_features(ctx, ctx.X(b["raw_obs"], b["ttg"])) for b in batches])
    Y = np.concatenate([reward_to_go(b) for b in batches])
    A = F.T @ F
    lam = 1e-8 * float(np.trace(A)) / A.shape[0]
    w = np.linalg.solve(A + lam * np.eye(A.shape[0]), F.T @ Y)
    crit = np.concatenate([ctx.critic(ctx.X(b["raw_obs"], b["ttg"])).detach().numpy() for b in batches])
    info = {"fit_transitions": int(len(Y)), "fit_r2": float(1.0 - ((Y - F @ w) ** 2).mean() / Y.var()),
            "critic_r2_vs_undisc_rtg": float(1.0 - ((Y - crit) ** 2).mean() / Y.var()), "ridge": lam,
            "n_features": int(F.shape[1])}
    return w, info


def onpolicy_vectors(ctx: DirCtx, b: dict, gj_weights: np.ndarray | None = None) -> dict:
    """One on-policy batch: gJ_sum (episode-summed score x (undiscounted reward-to-go - baseline)) and gS (lag-0
    trainer surrogate).  The baseline is the critic, or with gj_weights the fitted baseline_features @ w.  See the
    module docstring; gJ_sum is divided by Ebar after collection."""
    v = b["valid"]
    X = ctx.X(b["raw_obs"], b["ttg"])
    N = int(X.shape[0])
    if ctx.disc:
        logp = ctx.actor(X).gather(-1, torch.as_tensor(b["action"])[:, None]).squeeze(-1)
    else:
        mu, ls = ctx.actor(X)
        logp = gaussian_logprob(torch.as_tensor(b["latent"], dtype=DTYPE), mu, ls)   # tanh Jacobian is parameter-free
    r = np.where(v, b["reward"], 0.0)
    R = reward_to_go(b)
    if gj_weights is None:
        with torch.no_grad():
            bJ = ctx.critic(X)                                       # physical units; the critic also for 'constant'
    else:
        bJ = torch.as_tensor(baseline_features(ctx, X) @ gj_weights, dtype=DTYPE)
    coefJ = torch.as_tensor(R, dtype=DTYPE) - bJ
    A_used, mu_a, sd_a = normalised_gae(ctx, b, X)
    params = ctx.params
    gJ_sum = _flat(_grads((coefJ * logp).sum(), params))
    gS = _flat(_grads((torch.as_tensor(A_used, dtype=DTYPE) * logp).mean(), params))
    ep_ret = r.sum(1)
    sc = {"n": N, "episodes": int(v.shape[0]), "undisc_return_mean": float(ep_ret.mean()),
          "undisc_return_sum": float(ep_ret.sum()), "undisc_return_sumsq": float((ep_ret ** 2).sum()),
          "adv_raw_mean": mu_a, "adv_raw_std": sd_a}
    return {"gJ_sum": gJ_sum.detach().numpy().astype(np.float64), "gS": gS.detach().numpy().astype(np.float64),
            "scalars": sc}


# ----------------------------------------------------------------------------
# collection
# ----------------------------------------------------------------------------


def _h32(s: str) -> int:
    return int(zlib.crc32(str(s).encode()))


def side_rngs(seed: int, run_id: str, name: str, side: str) -> dict:
    """Independent generators (env seeds, actions, aux) for one side of one checkpoint."""
    ss = np.random.SeedSequence([int(seed), _h32(run_id), _h32(name), SIDE_CODES[side]])
    e, a, x = ss.spawn(3)
    return {"env": np.random.Generator(np.random.PCG64(e)), "act": np.random.Generator(np.random.PCG64(a)),
            "aux": np.random.Generator(np.random.PCG64(x))}


class _SeedSource:
    def __init__(self, gen: np.random.Generator, side: str):
        self.gen, (self.lo, self.hi) = gen, SEED_RANGES[side]
        self.n = 0
        self.seeds: list[int] = []

    def __call__(self):
        s = int(self.gen.integers(self.lo, self.hi))
        self.seeds.append(s)
        self.n += 1
        return s, self.n - 1


def learner_policy(ctx: DirCtx) -> BehaviorPolicy:
    """p as evaluation sees it: the actor with the learner normaliser (FollowupTrainer.learner_policy)."""
    norm = ObsNormalizer(len(ctx.state["norm"]["mean"]), ctx.state["norm"]["clip"], ctx.state["norm"]["eps"])
    norm.load(ctx.state["norm"])
    return BehaviorPolicy(ctx.actor, make_snapshot(int(ctx.state["round"]), ctx.actor, norm))


class _Acc:
    """Running group sums of per-batch vectors (contiguous groups of equal size), sums of squares, scalars."""

    def __init__(self, n_batches: int, groups: int):
        self.B, self.G = int(n_batches), int(groups)
        self.per = self.B // self.G
        self.sums: dict[str, np.ndarray] = {}
        self.sumsq: dict[str, float] = {}
        self.scalars: dict[str, list] = {}

    def add(self, i: int, vecs: dict, scalars: dict) -> None:
        g = i // self.per
        for k, x in vecs.items():
            if k not in self.sums:
                self.sums[k] = np.zeros((self.G, x.shape[0]))
                self.sumsq[k] = 0.0
            self.sums[k][g] += x
            self.sumsq[k] += float(x @ x)
        for k, x in scalars.items():
            self.scalars.setdefault(k, []).append(x)

    def means(self) -> dict[str, np.ndarray]:
        return {k: s / self.per for k, s in self.sums.items()}


def _check_counts(beh_batches: int, onp_batches: int, groups: int) -> None:
    if groups < 3:
        raise DirectionError("groups must be >= 3 (a delete-one jackknife of a U-statistic needs >= 2 groups left)")
    for tag, n in (("beh_batches", beh_batches), ("onp_batches", onp_batches)):
        if n < groups or n % groups:
            raise DirectionError(f"{tag} = {n} must be a positive multiple of groups = {groups} (equal-size groups)")


# ----------------------------------------------------------------------------
# estimators on group means
# ----------------------------------------------------------------------------


def u_sq(Xg: np.ndarray) -> float:
    """Unbiased ||E x||^2 from G i.i.d. group means [G, P]: sum_{g != h} <x_g, x_h> / (G (G - 1))."""
    G = Xg.shape[0]
    s = Xg.sum(0)
    return float(s @ s - (Xg * Xg).sum()) / (G * (G - 1))


def u_cross_same(Xg: np.ndarray, Yg: np.ndarray) -> float:
    """Unbiased <E x, E y> for two vectors from the same groups: sum_{g != h} <x_g, y_h> / (G (G - 1))."""
    G = Xg.shape[0]
    return float(Xg.sum(0) @ Yg.sum(0) - (Xg * Yg).sum()) / (G * (G - 1))


def cross_indep(Xg: np.ndarray, Yg: np.ndarray) -> float:
    """Unbiased <E x, E y> for independent sides: xbar . ybar."""
    return float(Xg.mean(0) @ Yg.mean(0))


def jackknife(fn, G: int) -> tuple[float, float, int]:
    """(fn(all groups), delete-one-group jackknife SE, number of undefined leave-one-out values).  fn takes an
    index array of the kept groups."""
    full = fn(np.arange(G))
    loo = np.array([fn(np.delete(np.arange(G), g)) for g in range(G)], dtype=float)
    bad = int((~np.isfinite(loo)).sum())
    if bad or not math.isfinite(full):
        return float(full), float("nan"), bad
    return float(full), float(math.sqrt((G - 1) / G * ((loo - loo.mean()) ** 2).sum())), 0


def _jack_sides(fn, G: int, mode: str = "both") -> tuple[float, float, int]:
    """jackknife() for statistics of both sides.  fn takes {"beh": kept groups, "onp": kept groups}.  mode "both"
    deletes group g on both sides jointly (the reported SE).  "beh" / "onp" delete it on that side only, which
    gives that side's share of the variance (SE^2 ~ SE_beh^2 + SE_onp^2 for independent sides)."""
    allg = np.arange(G)
    sides = ("beh", "onp") if mode == "both" else (mode,)

    def kept(g):
        return {sd: (np.delete(allg, g) if sd in sides else allg) for sd in ("beh", "onp")}

    full = fn({"beh": allg, "onp": allg})
    loo = np.array([fn(kept(g)) for g in range(G)], dtype=float)
    bad = int((~np.isfinite(loo)).sum())
    if bad or not math.isfinite(full):
        return float(full), float("nan"), bad
    return float(full), float(math.sqrt((G - 1) / G * ((loo - loo.mean()) ** 2).sum())), 0


class _Gram:
    """All inner products between group means of every vector type (both sides), restricted to kept groups.
    idx = {"beh": kept behaviour groups, "onp": kept on-policy groups}.

    ep / ep_keys: optional per-group mean episode counts [G] of the on-policy side.  The vectors in ep_keys (gJ)
    were divided by the all-group Ebar = mean(ep); on a kept subset they are rescaled by mean(ep) /
    mean(ep[kept]), i.e. divided by the Ebar of the kept groups, so the jackknife includes Ebar's variability.
    On all groups the factor is exactly 1.0."""

    def __init__(self, vecs: dict[tuple[str, str], np.ndarray], ep: np.ndarray | None = None, ep_keys=()):
        self.keys = list(vecs)
        self.G = next(iter(vecs.values())).shape[0]
        self.off = {k: i * self.G for i, k in enumerate(self.keys)}
        Z = np.concatenate([vecs[k] for k in self.keys], 0)
        self.M = Z @ Z.T
        self.ep, self.ep_keys = None, frozenset()
        if ep is not None:
            ep = np.asarray(ep, dtype=np.float64)
            if ep.shape != (self.G,) or not np.all(np.isfinite(ep)) or not np.all(ep > 0):
                raise DirectionError(f"onp_episodes must be {self.G} positive group means, got {ep!r}")
            self.ep, self.ep_keys = ep, frozenset(ep_keys)
            self.ep_full = float(ep[np.arange(self.G)].mean())

    def s(self, u, idx) -> float:
        """Scale of vector u on the kept groups (1.0 unless u is Ebar-normalised and groups were deleted)."""
        if u not in self.ep_keys:
            return 1.0
        return self.ep_full / float(self.ep[idx[u[0]]].mean())

    def blk(self, u, v, idx):
        return self.M[np.ix_(self.off[u] + idx[u[0]], self.off[v] + idx[v[0]])]

    def sq(self, u, idx) -> float:
        B, n = self.blk(u, u, idx), len(idx[u[0]])
        s = self.s(u, idx)
        return float(B.sum() - np.trace(B)) / (n * (n - 1)) * (s * s)

    def dot(self, u, v, idx) -> float:
        B = self.blk(u, v, idx)
        s = self.s(u, idx) * self.s(v, idx)
        if u[0] == v[0]:                                          # same side: U-statistic cross
            n = len(idx[u[0]])
            return float(B.sum() - np.trace(B)) / (n * (n - 1)) * s
        return float(B.sum()) / (len(idx[u[0]]) * len(idx[v[0]])) * s  # independent sides: product of means

    def trvar(self, u, idx) -> float:
        """Trace of the sample covariance of the kept group means (unbiased for tr Var(x_g))."""
        B, n = self.blk(u, u, idx), len(idx[u[0]])
        s = self.s(u, idx)
        return float(np.trace(B) - B.sum() / n) / (n - 1) * (s * s)


def _ratio(a: float, b: float) -> float:
    return a / b if b != 0 and math.isfinite(a) and math.isfinite(b) else float("nan")


def t_pvalue(z: float, df: int) -> float:
    """Two-sided p-value of z under t_df (NaN for non-finite z)."""
    from scipy import stats as sps
    return float(2.0 * sps.t.sf(abs(z), df)) if math.isfinite(z) else float("nan")


def t_crit(df: int, level: float = 0.95) -> float:
    """Two-sided critical value of t_df (inf for df < 1)."""
    from scipy import stats as sps
    return float(sps.t.ppf(0.5 + level / 2.0, df)) if df >= 1 else float("inf")


def analyze_groups(beh: dict[str, np.ndarray], onp: dict[str, np.ndarray], per_group_beh: int,
                   per_group_onp: int, side_se: bool = True, onp_episodes: np.ndarray | None = None) -> dict:
    """All direction statistics from the group means (beh: a_off, c, step_off, step_sc [, a_is, step_is];
    onp: gJ, gS; each [G, P]).  a_sc = a_off + c and d_step = step_sc - step_off are derived here.  Returns
    {key: {"est", "se", "z", "df", "p", "flag", "se_beh", "se_onp"}}: df = G - 1 and p is the two-sided t_{G-1}
    p-value of z; se_beh / se_onp are one-side jackknife SEs (each side's share of the sampling variance), which
    tell how to split batches between the sides.

    onp_episodes: per-group mean episode counts [G] of the on-policy batches.  When given, onp["gJ"] is taken
    as the episode sums divided by Ebar = mean(onp_episodes), and every leave-one-out value divides by the Ebar
    of the kept groups instead (the full-sample estimates are unchanged, bit for bit).  Without it, Ebar is
    treated as fixed."""
    beh = {k: np.asarray(x, dtype=np.float64) for k, x in beh.items()}
    beh["a_sc"] = beh["a_off"] + beh["c"]
    beh["d_step"] = beh["step_sc"] - beh["step_off"]
    has_is = "a_is" in beh
    if has_is:
        beh["d_step_is"] = beh["step_is"] - beh["step_off"]
    vecs = {("beh", k): x for k, x in beh.items()}
    vecs.update({("onp", k): np.asarray(x, dtype=np.float64) for k, x in onp.items()})
    Gs = {x.shape[0] for x in vecs.values()}
    if len(Gs) != 1:
        raise DirectionError(f"group counts differ between vectors: {sorted(Gs)}")
    gm = _Gram(vecs, onp_episodes, (("onp", "gJ"),))
    G = gm.G
    full = {"beh": np.arange(G), "onp": np.arange(G)}
    B_ = lambda k: ("beh", k)  # noqa: E731
    O_ = lambda k: ("onp", k)  # noqa: E731
    specs: list[tuple[str, object, tuple]] = []        # (key, fn(idx), squared norms whose sign gates it)

    def cos(u, v):
        def f(idx):
            a, b = gm.sq(u, idx), gm.sq(v, idx)
            return gm.dot(u, v, idx) / math.sqrt(a * b) if a > 0 and b > 0 else float("nan")
        return f

    def proj(u, y):
        def f(idx):
            b = gm.sq(y, idx)
            return gm.dot(u, y, idx) / math.sqrt(b) if b > 0 else float("nan")
        return f

    def signed_norm(u):
        def f(idx):
            s = gm.sq(u, idx)
            return math.copysign(math.sqrt(abs(s)), s)
        return f

    def dot(u, v):
        return lambda idx: gm.dot(u, v, idx)

    dirs = BEH_DIRECTIONS + (("a_is", "step_is") if has_is else ())
    for y in TARGETS:
        Y = O_(y)
        for x in dirs:
            specs.append((f"cos.{x}.{y}", cos(B_(x), Y), (B_(x), Y)))
            specs.append((f"dot.{x}.{y}", dot(B_(x), Y), ()))
        for tag, (x1, x0) in (("a", ("a_sc", "a_off")), ("step", ("step_sc", "step_off"))):
            c1, c0 = cos(B_(x1), Y), cos(B_(x0), Y)
            specs.append((f"dcos.{tag}.{y}", (lambda c1, c0: lambda idx: c1(idx) - c0(idx))(c1, c0),
                          (B_(x1), B_(x0), Y)))
        for x in ("c", "a_off", "a_sc") + (("a_is",) if has_is else ()):
            specs.append((f"proj.{x}.{y}", proj(B_(x), Y), (Y,)))
        gains = (("off", "step_off"), ("sc", "step_sc"), ("diff", "d_step")) + \
            ((("is", "step_is"), ("diff_is", "d_step_is")) if has_is else ())
        for tag, x in gains:
            specs.append((f"gain.{tag}.{y}", (lambda u, Y: lambda idx: gm.dot(u, Y, idx))(B_(x), Y), ()))
            specs.append((f"gainn.{tag}.{y}", proj(B_(x), Y), (Y,)))
    for u, v in ((O_("gS"), O_("gJ")), (B_("c"), B_("a_off")), (B_("step_sc"), B_("step_off"))):
        specs.append((f"cos.{u[1]}.{v[1]}", cos(u, v), (u, v)))
        specs.append((f"dot.{u[1]}.{v[1]}", dot(u, v), ()))

    def norm_ratio(u, v):
        def f(idx):
            a, b = gm.sq(u, idx), gm.sq(v, idx)
            return math.sqrt(a / b) if a > 0 and b > 0 else float("nan")
        return f

    specs.append(("ratio.c.a_off", norm_ratio(B_("c"), B_("a_off")), (B_("c"), B_("a_off"))))
    specs.append(("ratio.d_step.step_off", norm_ratio(B_("d_step"), B_("step_off")), (B_("d_step"), B_("step_off"))))
    for side, keys, per in (("beh", list(beh), per_group_beh), ("onp", list(onp), per_group_onp)):
        for k in keys:
            u = (side, k)
            specs.append((f"sqnorm.{k}", (lambda u: lambda idx: gm.sq(u, idx))(u), ()))
            specs.append((f"norm.{k}", signed_norm(u), ()))
            specs.append((f"noise.{k}", (lambda u, per: lambda idx: per * gm.trvar(u, idx))(u, per), ()))
    for num, den in (("a_sc", "a_off"), ("step_sc", "step_off")) + ((("a_is", "a_off"),) if has_is else ()):
        u, v = B_(num), B_(den)
        specs.append((f"noise_ratio.{num}.{den}",
                      (lambda u, v: lambda idx: _ratio(gm.trvar(u, idx), gm.trvar(v, idx)))(u, v), ()))
    out = {}
    df = G - 1
    for key, fn, gates in specs:
        est, se, bad = _jack_sides(fn, G, "both")
        flag = None
        if any(gm.sq(u, full) <= 0 for u in gates):
            flag = "noise_dominated"
        elif bad:
            flag = "jackknife_undefined"
        elif key.startswith(COS_PREFIX) and abs(est) > 1.0:
            flag = "out_of_range"                                  # raw estimate kept (ratio of U-statistics)
        z = est / se if math.isfinite(se) and se > 0 else float("nan")
        out[key] = {"est": est, "se": se, "z": z, "df": df, "p": t_pvalue(z, df), "flag": flag}
        if side_se:
            out[key].update({"se_beh": _jack_sides(fn, G, "beh")[1], "se_onp": _jack_sides(fn, G, "onp")[1]})
    return out


def batch_noise(sums: dict, sumsq: dict, n_batches: int, scale: dict | None = None) -> dict:
    """All-batch unbiased tr Var(x_batch) = (sum_b ||x_b||^2 - B ||xbar||^2) / (B - 1) (no SE).  `scale` divides a
    vector (gJ by Ebar)."""
    out = {}
    for k, s in sums.items():
        f = (scale or {}).get(k, 1.0)
        m = s.sum(0) / n_batches / f
        out[k] = (sumsq[k] / f ** 2 - n_batches * float(m @ m)) / (n_batches - 1)
    return out


def _derived_batch_noise(beh_sums, beh_sumsq, B) -> dict:
    out = batch_noise(beh_sums, beh_sumsq, B)
    if "a_sc" in out and "a_off" in out and out["a_off"] > 0:
        out["ratio.a_sc.a_off"] = out["a_sc"] / out["a_off"]
    if "step_sc" in out and "step_off" in out and out["step_off"] > 0:
        out["ratio.step_sc.step_off"] = out["step_sc"] / out["step_off"]
    return out


def _mean_se(x) -> dict:
    a = np.asarray(x, dtype=float)
    a = a[np.isfinite(a)]
    if not len(a):
        return {"mean": float("nan"), "se": float("nan"), "n": 0}
    return {"mean": float(a.mean()), "se": float(a.std(ddof=1) / math.sqrt(len(a))) if len(a) > 1 else float("nan"),
            "n": int(len(a))}


# ----------------------------------------------------------------------------
# one checkpoint
# ----------------------------------------------------------------------------


def out_paths(out_dir: str | Path, run_id: str, name: str) -> tuple[Path, Path]:
    d = Path(out_dir) / run_id
    return d / f"{name}.json", d / f"{name}.npz"


def direction_checkpoint(run_dir: str | Path, name: str, beh_batches: int, onp_batches: int, groups: int = 32,
                         K: int | None = None, seed: int = 0, include_is: bool = False,
                         out_dir: str | Path | None = None, log=None, gj_baseline: str = "critic",
                         fit_batches: int = 8) -> dict:
    """The direction diagnostic on one diag checkpoint (TIS+GAE only; DirectionError otherwise).  Collects
    beh_batches behaviour and onp_batches on-policy batches (multiples of `groups`), and returns the JSON-ready
    result dict.

    gj_baseline "critic" (default) uses b = critic(X) in gJ.  "fit" first collects `fit_batches` extra on-policy
    batches (own seed range, used for nothing else) and fits fit_gj_baseline on them.  With out_dir, it also
    writes <out_dir>/<run_id>/<name>.json and .npz (group means [G, P] per vector type, per-batch scalars, env
    seeds).  It is resumable: an existing JSON with the same settings is returned unchanged, and one with other
    settings (or an older FORMAT) raises DirectionError.  K is the Gaussian auxiliary draw count (None: the run's
    aux_k); it is ignored for categorical actors, and the resume check compares the effective K."""
    run_dir = Path(run_dir)
    if gj_baseline not in GJ_BASELINES:
        raise DirectionError(f"gj_baseline must be one of {GJ_BASELINES}, got {gj_baseline!r}")
    if out_dir is not None:
        jp, npz_p = out_paths(out_dir, run_dir.name, name)
        if jp.exists():
            r = read_json(jp)
            if r.get("format") != FORMAT:
                raise DirectionError(f"{jp} has format {r.get('format')!r}, not {FORMAT!r}; use another out_dir")
            have_s = r["settings"]
            run_k = int(check_algo(run_dir)["config"]["aux_k"])
            if int(have_s.get("run_aux_k", run_k)) != run_k:
                raise DirectionError(f"{jp} was computed for run aux_k {have_s.get('run_aux_k')}, the run has {run_k}")
            eff_K = None if have_s.get("actor_kind") == "categorical" else (int(K) if K is not None else run_k)
            want = {"beh_batches": int(beh_batches), "onp_batches": int(onp_batches), "groups": int(groups),
                    "seed": int(seed), "include_is": bool(include_is), "gj_baseline": gj_baseline,
                    "fit_batches": int(fit_batches) if gj_baseline == "fit" else 0, "K": eff_K}
            have = {k: have_s.get(k) for k in want}
            if have != want:
                raise DirectionError(f"{jp} exists with other settings {have} (requested {want}); use another out_dir")
            r["resumed"] = True
            return r
    _check_counts(beh_batches, onp_batches, groups)
    t_all = time.time()
    ctx = load_context(run_dir, name, K)
    cfg, st = ctx.cfg, ctx.state
    H, target = int(cfg["horizon"]), int(cfg["batch_target_transitions"])
    envs = SlotEnvs(cfg["env_id"], int(cfg["env_slots"]), H)
    wall, steps, seeds_used = {}, {}, {}
    # behaviour side
    t0 = time.time()
    rg = side_rngs(seed, ctx.run_id, name, "beh")
    src = _SeedSource(rg["env"], "beh")
    beh_pol = BehaviorPolicy(ctx.actor, st["sampler_snapshot"])
    acc_b = _Acc(beh_batches, groups)
    for i in range(beh_batches):
        batch = collect_batch(envs, beh_pol, target, src, rg["act"])
        out = behaviour_vectors(ctx, flat_episode_batch(batch), aux_rng=rg["aux"], include_is=include_is)
        sc = out.pop("scalars")
        acc_b.add(i, out, sc)
        if log and (i + 1) % max(1, beh_batches // 4) == 0:
            log(f"  {ctx.run_id}/{name} beh {i + 1}/{beh_batches}")
    wall["beh"], steps["beh"], seeds_used["beh"] = time.time() - t0, int(sum(acc_b.scalars["n"])), src.seeds
    # on-policy side (optionally preceded by the independent baseline-fit batches)
    onp_pol = learner_policy(ctx)
    gj_w, fit_info = None, None
    if gj_baseline == "fit":
        t0 = time.time()
        rg = side_rngs(seed, ctx.run_id, name, "fit")
        src = _SeedSource(rg["env"], "fit")
        fb = [flat_episode_batch(collect_batch(envs, onp_pol, target, src, rg["act"])) for _ in range(int(fit_batches))]
        gj_w, fit_info = fit_gj_baseline(ctx, fb)
        wall["fit"], steps["fit"], seeds_used["fit"] = time.time() - t0, int(sum(int(b["valid"].sum()) for b in fb)), \
            src.seeds
        del fb
    t0 = time.time()
    rg = side_rngs(seed, ctx.run_id, name, "onp")
    src = _SeedSource(rg["env"], "onp")
    acc_o = _Acc(onp_batches, groups)
    for i in range(onp_batches):
        batch = collect_batch(envs, onp_pol, target, src, rg["act"])
        out = onpolicy_vectors(ctx, flat_episode_batch(batch), gj_w)
        sc = out.pop("scalars")
        acc_o.add(i, out, sc)
        if log and (i + 1) % max(1, onp_batches // 4) == 0:
            log(f"  {ctx.run_id}/{name} onp {i + 1}/{onp_batches}")
    wall["onp"], steps["onp"], seeds_used["onp"] = time.time() - t0, int(sum(acc_o.scalars["n"])), src.seeds
    Ebar = float(np.mean(acc_o.scalars["episodes"]))
    beh_means = acc_b.means()
    onp_means = acc_o.means()
    onp_means["gJ"] = onp_means.pop("gJ_sum") / Ebar
    beh_store = {k: beh_means[k] for k in BEH_STORED + (IS_STORED if include_is else ())}
    t0 = time.time()
    stats = analyze_groups(beh_store, onp_means, acc_b.per, acc_o.per,
                           onp_episodes=group_episode_means(acc_o.scalars["episodes"], groups))
    nb_beh = _derived_batch_noise(acc_b.sums, acc_b.sumsq, beh_batches)
    onp_sums = {"gJ": acc_o.sums["gJ_sum"], "gS": acc_o.sums["gS"]}
    onp_sumsq = {"gJ": acc_o.sumsq["gJ_sum"], "gS": acc_o.sumsq["gS"]}
    nb_onp = batch_noise(onp_sums, onp_sumsq, onp_batches, {"gJ": Ebar})
    wall["analysis"] = time.time() - t0
    sb, so = acc_b.scalars, acc_o.scalars
    ep_ret_n = float(np.sum(so["episodes"]))
    ret_mean = float(np.sum(so["undisc_return_sum"]) / ep_ret_n)
    ret_var = float(np.sum(so["undisc_return_sumsq"]) / ep_ret_n - ret_mean ** 2) * ep_ret_n / max(ep_ret_n - 1, 1)
    behaviour = {"tail_mass": _mean_se(sb["tail_mass"]), "transitions": _mean_se(sb["n"]),
                 "episodes": _mean_se(sb["episodes"]), "main_grad_norm": _mean_se(sb["main_norm"]),
                 "corr_grad_norm": _mean_se(sb["corr_norm"]), "ent_grad_norm": _mean_se(sb["ent_norm"]),
                 "clip_frac_off": float(np.mean(np.array(sb["scale_off"]) < 1.0)),
                 "clip_frac_sc": float(np.mean(np.array(sb["scale_sc"]) < 1.0)),
                 "step_off_norm": _mean_se(sb["step_off_norm"]), "step_sc_norm": _mean_se(sb["step_sc_norm"]),
                 "taken_tail_mass": _mean_se(sb["taken_tail_mass"]), "clip_fraction": _mean_se(sb["clip_fraction"]),
                 "noise_b": nb_beh}
    if include_is:
        behaviour["clip_frac_is"] = float(np.mean(np.array(sb["scale_is"]) < 1.0))
    onpolicy = {"transitions": _mean_se(so["n"]), "episodes": _mean_se(so["episodes"]), "Ebar": Ebar,
                "undisc_return": {"mean": ret_mean, "se": math.sqrt(max(ret_var, 0.0) / ep_ret_n),
                                  "episodes": int(ep_ret_n)}, "noise_b": nb_onp}
    sampler = st["sampler_snapshot"]
    res = {
        "format": FORMAT, "run_id": ctx.run_id, "run_dir": str(run_dir), "name": name,
        "fraction": int(name.split("_")[1]) / 100.0 if name.startswith("diag_") else None,
        "stats": stats, "behaviour": behaviour, "onpolicy": onpolicy,
        "settings": {
            "beh_batches": int(beh_batches), "onp_batches": int(onp_batches), "groups": int(groups),
            "per_group_beh": acc_b.per, "per_group_onp": acc_o.per, "K": ctx.K, "run_aux_k": int(cfg["aux_k"]),
            "seed": int(seed), "seed_ranges": SEED_RANGES, "include_is": bool(include_is),
            "gj_baseline": gj_baseline, "fit_batches": int(fit_batches) if gj_baseline == "fit" else 0,
            "gj_baseline_fit": fit_info,
            "is_note": "untruncated IS via estimator weight kind 'is' (main = rho log p, centre 0 exactly)"
            if include_is else None,
            "cap": ctx.cap, "baseline": ctx.baseline, "gae_lambda": float(cfg["gae_lambda"]),
            "gamma": float(cfg["gamma"]),
            "entropy_coef": ctx.ent_coef, "actor_lr": float(cfg["actor_lr"]),
            "actor_max_grad_norm": float(cfg["actor_max_grad_norm"]),
            "batch_target_transitions": target, "env_slots": int(cfg["env_slots"]), "horizon": H,
            "env_id": cfg["env_id"], "actor_kind": ctx.actor.kind, "n_params": ctx.n_params,
            "run_arm": "on" if bool(cfg.get("sc", False)) else "off", "algo": cfg["algo"],
            "requested_lag": int(ctx.manifest["run"]["lag"]), "round": int(st["round"]),
            "behavior_version": int(sampler.version), "realized_lag": int(st["round"]) - int(sampler.version),
            "checkpoint_env_steps": int(st["env_steps"]),
            "env_steps_used": steps, "wall_seconds": {**wall, "total": time.time() - t_all},
            "followup_code_hash": followup_code_hash(), "run_code_hash": ctx.manifest.get("code_hash"),
            "config_hash": ctx.manifest.get("config_hash"),
            "gJ_normalisation": "per-batch episode sums / Ebar (mean episodes per on-policy batch); E[episode sum] "
                                "= E[n] grad J exactly (Wald); scale-free gJ statistics are exactly invariant to "
                                "the division; raw-scale gJ quantities are ratio estimators whose jackknife "
                                "recomputes Ebar from the kept groups",
            "estimators": "group means; U-statistic same-side, product of means cross-side; delete-one-group "
                          "jackknife (joint across sides); z referred to t with df = groups - 1",
            "jackknife_df": int(groups) - 1},
    }
    if out_dir is not None:
        jp, npz_p = out_paths(out_dir, ctx.run_id, name)
        jp.parent.mkdir(parents=True, exist_ok=True)
        arrs = {f"beh__{k}": v for k, v in beh_store.items()}
        arrs.update({f"onp__{k}": v for k, v in onp_means.items()})
        arrs.update({f"bsc__{k}": np.asarray(v, dtype=float) for k, v in sb.items()})
        arrs.update({f"osc__{k}": np.asarray(v, dtype=float) for k, v in so.items()})
        arrs.update({f"bsumsq__{k}": np.float64(v) for k, v in acc_b.sumsq.items()})
        arrs.update({f"osumsq__{k}": np.float64(v) for k, v in acc_o.sumsq.items()})
        if gj_w is not None:
            arrs["gj_baseline_weights"] = gj_w
            arrs["fit_env_seeds"] = np.asarray(seeds_used["fit"], dtype=np.int64)
        arrs.update({"beh_env_seeds": np.asarray(seeds_used["beh"], dtype=np.int64),
                     "onp_env_seeds": np.asarray(seeds_used["onp"], dtype=np.int64),
                     "per_group": np.array([acc_b.per, acc_o.per]), "Ebar": np.float64(Ebar),
                     "format": np.array(FORMAT)})
        tmp = npz_p.with_name(npz_p.stem + ".tmp.npz")
        np.savez_compressed(tmp, **arrs)
        os.replace(tmp, npz_p)
        write_json(jp, res)                                       # the JSON last: its existence marks completion
    return res


def group_episode_means(episodes, groups: int) -> np.ndarray:
    """Per-group mean episode counts [G] of the on-policy batches (contiguous groups of equal size)."""
    e = np.asarray(episodes, dtype=np.float64)
    return e.reshape(int(groups), -1).mean(1)


def reanalyze_npz(npz_path: str | Path, ebar_jackknife: bool = True) -> dict:
    """analyze_groups recomputed from a saved .npz; it equals the JSON's `stats` (v2).  ebar_jackknife=False
    treats Ebar as fixed (the v1 analysis)."""
    z = np.load(npz_path, allow_pickle=False)
    beh = {k[5:]: z[k] for k in z.files if k.startswith("beh__")}
    onp = {k[5:]: z[k] for k in z.files if k.startswith("onp__")}
    per = z["per_group"]
    G = next(iter(onp.values())).shape[0]
    ep = group_episode_means(z["osc__episodes"], G) if ebar_jackknife else None
    return analyze_groups(beh, onp, int(per[0]), int(per[1]), onp_episodes=ep)


def run_job(run_dir: str, name: str, out_dir: str, beh_batches: int, onp_batches: int, groups: int,
            K: int | None, seed: int, include_is: bool, gj_baseline: str = "critic", fit_batches: int = 8) -> dict:
    """Pool worker: one checkpoint.  Returns a short status row; errors become {"skip": ...} rows."""
    meta = {"run_id": Path(run_dir).name, "name": name}
    jp, _ = out_paths(out_dir, Path(run_dir).name, name)
    try:
        torch.set_num_threads(1)
        t0 = time.time()
        existed = jp.exists()
        r = direction_checkpoint(run_dir, name, beh_batches, onp_batches, groups, K, seed, include_is, out_dir,
                                 gj_baseline=gj_baseline, fit_batches=fit_batches)
        if existed:
            return {**meta, "skip": "exists", "json": str(jp)}
        s = r["stats"]
        return {**meta, "json": str(jp), "wall_seconds": time.time() - t0,
                **{k: s[k]["est"] for k in ("cos.c.gJ", "cos.c.gS", "gainn.diff.gJ")},
                **{f"{k}_se": s[k]["se"] for k in ("cos.c.gJ", "cos.c.gS", "gainn.diff.gJ")}}
    except DirectionError as e:
        return {**meta, "skip": f"refused: {e}"}
    except Exception as e:  # noqa: BLE001 -- recorded in the CLI log; other checkpoints continue
        return {**meta, "skip": f"error: {e!r}"}


# ----------------------------------------------------------------------------
# pooling across seeds and checkpoints
# ----------------------------------------------------------------------------


def parse_run_id(run_id: str) -> dict:
    """fu.<block>.<task>.<method>.<rest...>.s<seed> -> block, cell (= task.algo.rest; method -> algo), arm, seed."""
    p = run_id.split(".")
    if len(p) < 5 or p[0] != "fu" or not p[-1].startswith("s"):
        raise ValueError(f"unexpected run id {run_id!r}")
    method = p[3]
    on = method.endswith("_sc")
    algo = method[:-3] if on else method
    return {"block": p[1], "cell": ".".join([p[2], algo] + p[4:-1]), "arm": "on" if on else "off",
            "seed": int(p[-1][1:])}


def _f(x) -> float:
    try:
        return float(x)
    except (TypeError, ValueError):
        return float("nan")


POOL_PREFIXES = ("cos.", "dcos.", "gainn.", "proj.", "ratio.", "noise_ratio.")


def _nan_div(a, b):
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(b > 0, a / np.where(b > 0, b, 1.0), np.nan)


def _stack_cos(d, a, b):
    return _nan_div(d, np.sqrt(np.clip(a, 0, None) * np.clip(b, 0, None))) * np.where((a > 0) & (b > 0), 1.0, np.nan)


def stacked_def(key: str):
    """(component stat keys, fn) of the stacked (pooled numerator / pooled denominator) version of a ratio
    statistic, or None.  fn maps {component: array of pooled sums} to the statistic (NaN where a pooled
    squared norm is <= 0)."""
    p = key.split(".")
    if len(p) != 3:
        return None
    kind, u, v = p
    if kind == "cos":
        comps = (f"dot.{u}.{v}", f"sqnorm.{u}", f"sqnorm.{v}")
        return comps, lambda s: _stack_cos(s[comps[0]], s[comps[1]], s[comps[2]])
    if kind == "dcos":
        x1, x0 = {"a": ("a_sc", "a_off"), "step": ("step_sc", "step_off")}.get(u, (None, None))
        if x1 is None:
            return None
        comps = (f"dot.{x1}.{v}", f"dot.{x0}.{v}", f"sqnorm.{x1}", f"sqnorm.{x0}", f"sqnorm.{v}")
        return comps, lambda s: _stack_cos(s[comps[0]], s[comps[2]], s[comps[4]]) - \
            _stack_cos(s[comps[1]], s[comps[3]], s[comps[4]])
    if kind in ("proj", "gainn"):
        comps = (f"dot.{u}.{v}" if kind == "proj" else f"gain.{u}.{v}", f"sqnorm.{v}")
        return comps, lambda s: _nan_div(s[comps[0]], np.sqrt(np.clip(s[comps[1]], 0, None))) * \
            np.where(s[comps[1]] > 0, 1.0, np.nan)
    if kind == "ratio":
        comps = (f"sqnorm.{u}", f"sqnorm.{v}")
        return comps, lambda s: np.sqrt(np.clip(_nan_div(s[comps[0]], s[comps[1]]), 0, None)) * \
            np.where(s[comps[0]] > 0, 1.0, np.nan)
    if kind == "noise_ratio":
        comps = (f"noise.{u}", f"noise.{v}")
        return comps, lambda s: _nan_div(s[comps[0]], s[comps[1]])
    return None


def _stacked(rows: list[dict], key: str, rng, n_boot: int) -> dict | None:
    """The stacked version of a ratio statistic over ALL checkpoints of a (cell, arm) (no selection on the
    per-checkpoint denominators), with a delete-one-seed jackknife t interval (df = n_seeds - 1) and a
    descriptive seed-bootstrap range."""
    sd = stacked_def(key)
    if sd is None:
        return None
    comps, fn = sd
    use = [r for r in rows if all(c in r["stats"] and math.isfinite(_f(r["stats"][c]["est"])) for c in comps)]
    if not use:
        return None
    seeds = sorted({r["_info"]["seed"] for r in use})
    S = np.array([[sum(_f(r["stats"][c]["est"]) for r in use if r["_info"]["seed"] == s) for c in comps]
                  for s in seeds])                                        # [n_seeds, n_comps] per-seed sums

    def val(M):
        return np.asarray(fn({c: M[..., j] for j, c in enumerate(comps)}), dtype=float)

    est = float(val(S.sum(0)))
    out = {"est": est, "defined": bool(math.isfinite(est)), "n_checkpoints": len(use), "n_seeds": len(seeds),
           "components": list(comps), "seed_jack_se": None, "seed_jack_t_ci95": None,
           "seed_boot_pct95_descriptive": None}
    n = len(seeds)
    if n >= 3 and math.isfinite(est):
        loo = val(S.sum(0)[None, :] - S)
        if np.all(np.isfinite(loo)):
            se = float(math.sqrt((n - 1) / n * ((loo - loo.mean()) ** 2).sum()))
            h = t_crit(n - 1) * se
            out["seed_jack_se"], out["seed_jack_t_ci95"] = se, [est - h, est + h]
    if n >= 2 and n_boot:
        idx = rng.integers(0, n, size=(int(n_boot), n))
        bv = val(S[idx].sum(1))
        ok = np.isfinite(bv)
        if ok.any():
            out["seed_boot_pct95_descriptive"] = [float(np.quantile(bv[ok], 0.025)),
                                                   float(np.quantile(bv[ok], 0.975))]
        out["boot_nan"] = int((~ok).sum())
    return out


def summarize(results: list[dict], n_boot: int = 10000, boot_seed: int = 0, prefixes=POOL_PREFIXES) -> dict:
    """Pool per (cell, arm) across seeds and checkpoints.  Per statistic:
    * mean / median of the finite per-checkpoint estimates, seed means, and `seed_t_ci95`, a t interval over the
      seed means (df = n_seeds - 1; exact for normal seed means).  `seed_boot_pct95_descriptive` is the seed-level
      percentile bootstrap; it under-covers badly at few seeds (~75 % at 3, ~84 % at 5, ~90 % at 10 seeds), so it
      is a descriptive range only.
    * `n_nonfinite` / `conditional_on_finite`: checkpoints whose estimate was NaN (noise dominated) are dropped
      from the mean, which conditions it on the estimated squared norm being > 0; `flag_counts`, and for cosines
      `n_out_of_range` (|est| > 1).
    * `stacked`: for ratio statistics, the ratio of numerator and denominator U-statistics summed over ALL
      checkpoints (see stacked_def / _stacked) -- no selection; prefer it when checkpoints were flagged.
    * sign counts over checkpoints and seed means; n_z_ge_2 / n_z_le_m2 (|z| >= 2) and n_p05_pos / n_p05_neg
      (two-sided t_{G-1} p < 0.05) over checkpoints."""
    groups: dict[tuple[str, str], list[dict]] = {}
    for r in results:
        if r.get("format") != FORMAT:
            continue
        info = parse_run_id(r["run_id"])
        groups.setdefault((info["cell"], info["arm"]), []).append({**r, "_info": info})
    rng = np.random.default_rng(boot_seed)
    out = {}
    for (cell, arm), rows in sorted(groups.items()):
        keys = sorted({k for r in rows for k in r["stats"] if k.startswith(tuple(prefixes))})
        ent = {"cell": cell, "arm": arm, "blocks": sorted({r["_info"]["block"] for r in rows}),
               "seeds": sorted({r["_info"]["seed"] for r in rows}), "names": sorted({r["name"] for r in rows}),
               "n_checkpoints": len(rows), "stats": {}}
        for k in keys:
            vals = [(r["_info"]["seed"], _f(r["stats"][k]["est"]), _f(r["stats"][k]["z"]), _f(r["stats"][k].get("p")),
                     r["stats"][k].get("flag")) for r in rows if k in r["stats"]]
            flags: dict[str, int] = {}
            for *_, f in vals:
                if f:
                    flags[f] = flags.get(f, 0) + 1
            fin = [(s, v, z, p) for s, v, z, p, _ in vals if math.isfinite(v)]
            e = {"n": int(len(fin)), "n_total": len(vals), "n_nonfinite": len(vals) - len(fin),
                 "conditional_on_finite": len(fin) < len(vals), "n_flagged": sum(flags.values()),
                 "flag_counts": flags}
            if k.startswith(COS_PREFIX):
                e["n_out_of_range"] = int(sum(1 for _, v, *_ in fin if abs(v) > 1.0))
            st = _stacked(rows, k, rng, n_boot)
            if fin:
                seeds = sorted({x[0] for x in fin})
                smeans = np.array([np.mean([x[1] for x in fin if x[0] == s]) for s in seeds])
                v = np.array([x[1] for x in fin])
                zs = np.array([x[2] for x in fin])
                ps = np.array([x[3] for x in fin])
                ns = len(seeds)
                e.update({"n_seeds": ns, "mean": float(v.mean()), "median": float(np.median(v)),
                          "seed_means": dict(zip(map(str, seeds), map(float, smeans)))})
                e["seed_t_ci95"], e["seed_sd"], e["seed_t_df"] = None, None, ns - 1
                if ns > 1:
                    m, sdv = float(smeans.mean()), float(smeans.std(ddof=1))
                    h = t_crit(ns - 1) * sdv / math.sqrt(ns)
                    e["seed_t_ci95"], e["seed_sd"] = [m - h, m + h], sdv
                e["seed_boot_pct95_descriptive"] = None
                if ns > 1 and n_boot:
                    idx = rng.integers(0, ns, size=(int(n_boot), ns))
                    bm = smeans[idx].mean(1)
                    e["seed_boot_pct95_descriptive"] = [float(np.quantile(bm, 0.025)), float(np.quantile(bm, 0.975))]
                e.update({"n_pos": int((v > 0).sum()), "n_neg": int((v < 0).sum()),
                          "seeds_pos": int((smeans > 0).sum()), "seeds_neg": int((smeans < 0).sum()),
                          "n_z_ge_2": int((zs >= 2).sum()), "n_z_le_m2": int((zs <= -2).sum()),
                          "n_p05_pos": int(((ps < 0.05) & (v > 0)).sum()),
                          "n_p05_neg": int(((ps < 0.05) & (v < 0)).sum())})
            if st is not None:
                e["stacked"] = st
            ent["stats"][k] = e
        out[f"{cell}|{arm}"] = ent
    return {"format": FORMAT + "_summary", "n_boot": int(n_boot), "boot_seed": int(boot_seed),
            "pooling": "mean of finite per-checkpoint estimates with a t interval over seed means (df = n_seeds - 1);"
                       " seed percentile bootstrap descriptive only; `stacked` = pooled numerator / pooled "
                       "denominator U-statistics over all checkpoints (no selection on noise-dominated ones)",
            "cells": out}
