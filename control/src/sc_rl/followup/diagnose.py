"""Frozen-buffer diagnostics on saved diagnostic checkpoints (FOLLOWUP_PROPOSAL.md section 7.3, 7.5, 7.7).

A diagnostic checkpoint `checkpoints/diag_XXX.pt` holds the learner, critic, optimiser and normaliser state BEFORE a
training round, and `diag/diag_XXX_batch.npz` the complete-episode batch that round collected from its behaviour
snapshot.  From them we recompute exactly the advantage the actor used (with the run's `baseline`: the saved critic,
or V := critic.mu0 for baseline 'constant', as in the trainer) and:

* frozen_buffer_check: raw-gradient identity  g_base - g_SC = mean_t(A_used,t m_w(s_t))  with m_w(s_t) computed
  per state independently (vmap of grad C_w(s_t)), the norms ||mean_t A m|| and mean_t ||A m||, then one Adam step
  from the saved optimiser state with each (clipped) gradient: parameter step norm and KL(p_old || p_new).
* gaussian_k_check: Monte Carlo error of the Gaussian weighted centre's correction gradient for K auxiliary samples,
  relative to a K_ref reference, ||g_corr(K) - g_corr(K_ref)|| / ||g_corr(K_ref)|| (median over replicates).
"""

from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
import torch

from ..estimators import categorical_actor_terms, categorical_kl, gaussian_actor_terms, gaussian_kl
from ..train_ppo import gae_advantages
from ..train_vtrace import batch_vtrace_targets
from ..utils import read_json
from .core import ObsNormalizer, SlotEnvs, build_actor, build_critic, features

DTYPE = torch.float64


def load_diag(run_dir: Path, name: str) -> dict | None:
    run_dir = Path(run_dir)
    ck = run_dir / "checkpoints" / f"{name}.pt"
    bf = run_dir / "diag" / f"{name}_batch.npz"
    if not ck.exists() or not bf.exists():
        return None
    st = torch.load(ck, weights_only=False)
    cfg = read_json(run_dir / "manifest.json")["config"]
    env = SlotEnvs(cfg["env_id"], 1, int(cfg["horizon"]))
    actor = build_actor(env, cfg, cfg["actor_hidden"], 0)
    actor.load_state_dict(st["actor"])
    critic = build_critic(env, cfg["critic_hidden"], 0)
    critic.load_state_dict(st["critic"])
    z = np.load(bf, allow_pickle=False)
    L = z["length"]
    E, H = len(L), int(cfg["horizon"])
    valid = np.arange(H)[None, :] < L[:, None]
    rows, ts = z["episode_row"], z["t"]

    def grid(x, fill=0.0, dtype=float):
        out = np.full((E, H) + x.shape[1:], fill, dtype=dtype)
        out[rows, ts] = x
        return out

    b = {"valid": valid, "reward": grid(z["reward"]), "objective_terminal": grid(z["objective_terminal"], False, bool),
         "behavior_logp": z["behavior_logp"], "raw_obs": z["raw_obs"], "ttg": z["ttg"], "action": z["action"]}
    for k in ("logq", "latent", "mu_q", "log_std_q"):
        if k in z.files:
            b[k] = z[k]
    X = torch.as_tensor(features(st["norm"], b["raw_obs"], b["ttg"]), dtype=DTYPE)
    with torch.no_grad():                    # the trainer's baseline_values: critic, or the calibrated constant mu0
        Vv = np.full(X.shape[0], float(critic.mu0)) if cfg.get("baseline") == "constant" else critic(X).numpy()
    V = np.zeros((E, H))
    V[valid] = Vv
    if cfg["algo"] == "tis_gae":
        A, _ = gae_advantages(b["reward"], V, valid, b["objective_terminal"], float(cfg["gamma"]), float(cfg["gae_lambda"]))
        a = A[valid]
        A_used = (a - a.mean()) / (a.std() + float(cfg["adv_norm_eps"]))
        adv_stats = (float(a.mean()), float(a.std()))
        cap = float(cfg["tis_cap"])
    else:
        with torch.no_grad():
            if actor.kind == "categorical":
                lp = actor(X).gather(-1, torch.as_tensor(b["action"])[:, None]).squeeze(-1).numpy()
            else:
                from ..estimators import gaussian_logprob

                mu, ls = actor(X)
                lp = gaussian_logprob(torch.as_tensor(b["latent"]), mu, ls).numpy()
        log_rho = np.zeros((E, H))
        log_rho[valid] = lp - b["behavior_logp"]
        vt = batch_vtrace_targets(b["reward"], valid, b["objective_terminal"], V, log_rho, float(cfg["gamma"]),
                                  float(cfg["rho_bar"]), float(cfg["c_bar"]), float(cfg["lambda"]),
                                  float(cfg["pg_rho_bar"]))
        A_used = vt.q_minus_v[valid]
        adv_stats = None
        cap = float(cfg["pg_rho_bar"])
    b["episode_seed"], b["length"], b["episode_row"], b["t"] = z["episode_seed"], L, rows, ts
    return {"cfg": cfg, "state": st, "actor": actor, "critic": critic, "X": X, "batch": b, "A_used": A_used,
            "cap": cap, "adv_stats": adv_stats, "name": name, "run_dir": str(run_dir)}


def _terms(actor, X, b, cap, aux=None):
    if actor.kind == "categorical":
        logp = actor(X)
        return categorical_actor_terms(logp, torch.as_tensor(b["logq"], dtype=DTYPE), torch.as_tensor(b["action"]),
                                       "tis", True, cap), logp
    mu, ls = actor(X)
    return gaussian_actor_terms(mu, ls, torch.as_tensor(b["mu_q"], dtype=DTYPE), torch.as_tensor(b["log_std_q"], dtype=DTYPE),
                                torch.as_tensor(b["latent"], dtype=DTYPE), "tis", True, cap, aux), (mu, ls)


def _flat_grad(loss, params):
    gs = torch.autograd.grad(loss, params, retain_graph=True, allow_unused=True)
    return torch.cat([(torch.zeros_like(p) if g is None else g).flatten() for g, p in zip(gs, params)])


def per_state_centers(actor, X, b, cap, aux=None, chunk: int = 512) -> torch.Tensor:
    """m_w(s_i) = grad C_w(s_i) for every state, computed independently per state ([N, P])."""
    from torch.func import functional_call, grad, vmap

    from ..estimators import gaussian_cross_entropy_center, gaussian_logprob

    params = {k: p.detach() for k, p in actor.named_parameters()}
    buffers = dict(actor.named_buffers())
    names = list(params)
    out = []
    N = X.shape[0]
    with torch.no_grad():
        if actor.kind == "categorical":
            lp = actor(X)
            lq = torch.as_tensor(b["logq"], dtype=DTYPE)
            qw = torch.minimum(lp.exp(), cap * lq.exp())
        else:
            mu, ls = actor(X)
            mq, lsq = torch.as_tensor(b["mu_q"], dtype=DTYPE), torch.as_tensor(b["log_std_q"], dtype=DTYPE)
            au = mq[:, None, :] + lsq.exp()[:, None, :] * aux
            wm1 = (gaussian_logprob(au, mu[:, None, :], ls[:, None, :]) - gaussian_logprob(au, mq[:, None, :], lsq[:, None, :])
                   ).exp().clamp(max=cap) - 1.0
    for s in range(0, N, chunk):
        sl = slice(s, s + chunk)
        if actor.kind == "categorical":
            def C(prm, x, w_):
                return (w_ * functional_call(actor, (prm, buffers), (x[None],))[0]).sum()

            g = vmap(grad(C), in_dims=(None, 0, 0))(params, X[sl], qw[sl])
        else:
            def C(prm, x, m_q, l_q, a_u, w1):
                m_, l_ = functional_call(actor, (prm, buffers), (x[None],))
                return gaussian_cross_entropy_center(m_, l_, m_q[None], l_q[None])[0] + (w1 * gaussian_logprob(a_u, m_, l_)).mean()

            g = vmap(grad(C), in_dims=(None, 0, 0, 0, 0, 0))(params, X[sl], mq[sl], lsq[sl], au[sl], wm1[sl])
        out.append(torch.cat([g[k].reshape(g[k].shape[0], -1) for k in names], 1))
    return torch.cat(out, 0)


def frozen_buffer_check(run_dir: Path, name: str, aux_seed: int = 7, diag_k: int = 256) -> dict | None:
    """Gaussian centres use K = max(run K, diag_k) fresh auxiliary draws (same draws on both sides of the identity),
    so the reported norms are closer to the true weighted centre than the run's K-sample estimate."""
    d = load_diag(run_dir, name)
    if d is None:
        return None
    actor, X, b, cap, cfg = d["actor"], d["X"], d["batch"], d["cap"], d["cfg"]
    A = torch.as_tensor(d["A_used"], dtype=DTYPE)
    aux = None
    k_used = None
    if actor.kind == "gaussian":
        k_used = max(int(cfg["aux_k"]), int(diag_k))
        aux = torch.as_tensor(np.random.default_rng(aux_seed).standard_normal((X.shape[0], k_used, actor.act_dim)))
    terms, dist0 = _terms(actor, X, b, cap, aux)
    params = list(actor.parameters())
    g_base = _flat_grad((A * terms.main).mean(), params)                    # ascent direction, SC off
    g_sc = _flat_grad((A * (terms.main - terms.correction)).mean(), params)  # ascent direction, SC on
    m = per_state_centers(actor, X, b, cap, aux)
    Am = A[:, None] * m
    pred = Am.mean(0)
    diff = g_base - g_sc
    out = {"run_dir": str(run_dir), "name": name, "n": int(X.shape[0]), "params": int(m.shape[1]),
           "identity_max_abs_err": float((diff - pred).abs().max()), "identity_rel_err":
           float((diff - pred).norm() / pred.norm()) if float(pred.norm()) > 1e-12 else float("nan"),
           "norm_mean_A_m": float(pred.norm()),
           "mean_norm_A_m": float(Am.norm(dim=1).mean()), "g_base_norm": float(g_base.norm()),
           "g_sc_norm": float(g_sc.norm()), "cos_base_sc": float(g_base @ g_sc / (g_base.norm() * g_sc.norm())),
           "centre_k": k_used, "realized_lag": int(d["state"]["round"]) - int(d["state"]["sampler_snapshot"].version)}
    # one optimiser step from the saved Adam state for each variant (actor_max_grad_norm clipping)
    st = d["state"]
    if "actor_opt" in st:
        post = {}
        for tag, g in (("base", g_base), ("sc", g_sc)):
            a2 = copy.deepcopy(actor)
            opt = torch.optim.Adam(a2.parameters(), lr=float(cfg["actor_lr"]))
            opt.load_state_dict(copy.deepcopy(st["actor_opt"]))   # load_state_dict aliases same-dtype tensors and
            #                                                     Adam updates them in place: without the copy the
            #                                                     second variant would start from the first's step
            scale = min(1.0, float(cfg["actor_max_grad_norm"]) / (float(g.norm()) + 1e-12))
            i = 0
            for p in a2.parameters():
                n = p.numel()
                p.grad = -(g[i:i + n].reshape(p.shape) * scale)              # loss gradient = -ascent
                i += n
            old = torch.cat([p.detach().flatten() for p in a2.parameters()])
            opt.step()
            new = torch.cat([p.detach().flatten() for p in a2.parameters()])
            with torch.no_grad():
                if actor.kind == "categorical":
                    kl = categorical_kl(dist0.detach(), a2(X)).mean()
                else:
                    mu2, ls2 = a2(X)
                    kl = gaussian_kl(dist0[0].detach(), dist0[1].detach(), mu2, ls2).mean()
            out[f"{tag}_clip_scale"] = scale
            out[f"{tag}_param_step_norm"] = float((new - old).norm())
            out[f"{tag}_step_kl"] = float(kl)
            post[tag] = (new, a2)
        with torch.no_grad():                                                # what SC changes in one update
            out["step_param_diff_norm"] = float((post["base"][0] - post["sc"][0]).norm())
            if actor.kind == "categorical":
                out["step_kl_base_vs_sc"] = float(categorical_kl(post["base"][1](X), post["sc"][1](X)).mean())
            else:
                (m_b, l_b), (m_s, l_s) = post["base"][1](X), post["sc"][1](X)
                out["step_kl_base_vs_sc"] = float(gaussian_kl(m_b, l_b, m_s, l_s).mean())
    out["rel_norm_mean_A_m"] = out["norm_mean_A_m"] / out["g_base_norm"] if out["g_base_norm"] > 0 else float("nan")
    return out


def gaussian_k_check(run_dir: Path, name: str, matrix: dict, ladder, k_ref: int, replicates: int = 4,
                     seed: int = 99) -> dict | None:
    d = load_diag(run_dir, name)
    if d is None or d["actor"].kind != "gaussian":
        return None
    actor, X, b, cap = d["actor"], d["X"], d["batch"], d["cap"]
    A = torch.as_tensor(d["A_used"], dtype=DTYPE)
    params = list(actor.parameters())
    rng = np.random.default_rng(seed)
    N, dim = X.shape[0], actor.act_dim

    def g_corr(K: int, chunk: int) -> torch.Tensor:
        tot = None
        for s in range(0, N, chunk):
            sl = slice(s, s + chunk)
            aux = torch.as_tensor(rng.standard_normal((min(chunk, N - s), K, dim)))
            sub = {k: (v[sl] if isinstance(v, np.ndarray) and v.shape[:1] == (N,) else v) for k, v in b.items()}
            terms, _ = _terms(actor, X[sl], sub, cap, aux)
            g = _flat_grad((A[sl] * terms.correction).sum() / N, params)
            tot = g if tot is None else tot + g
        return tot

    ref = g_corr(int(k_ref), 64)
    ratios = {}
    for K in ladder:
        rs = [float((g_corr(int(K), 1024) - ref).norm() / ref.norm()) for _ in range(replicates)]
        ratios[str(K)] = float(np.median(rs))
    st = d["state"]
    return {"run_dir": str(run_dir), "name": name, "n": int(N), "k_ref": int(k_ref), "ref_norm": float(ref.norm()),
            "ratio": ratios, "replicates": replicates, "round": int(st["round"]),
            "realized_lag": int(st["round"]) - int(st["sampler_snapshot"].version)}


def norm_hash(st: dict) -> str:
    return ObsNormalizer.hash_state(st)


def vtrace_prefix_coefficient(rewards, values, log_rhos, cfg: dict) -> float:
    """Unweighted V-trace actor coefficient r_0 + gamma v_1 - V(x_0) of the first step of one complete episode suffix
    (objective terminal at its last step), from the trainer's own batch_vtrace_targets; log_rhos[0] does not enter."""
    L = len(rewards)
    term = np.zeros((1, L), dtype=bool)
    term[0, -1] = True
    vt = batch_vtrace_targets(np.array([rewards], dtype=np.float64), np.ones((1, L), dtype=bool), term,
                              np.array([values], dtype=np.float64), np.array([log_rhos], dtype=np.float64),
                              float(cfg["gamma"]), float(cfg["rho_bar"]), float(cfg["c_bar"]), float(cfg["lambda"]),
                              float(cfg["pg_rho_bar"]))
    return float(vt.q_minus_v[0, 0])


def clone_check(run_dir: Path, name: str, n_prefix: int = 8, n_cont: int = 16, seed: int = 0) -> dict | None:
    """MC estimate of E_q[A_used | s] at saved prefix states by exact simulator replay + independent continuations.

    Prefix states (stratified over the batch's transitions) are reconstructed by resetting the env with the
    episode's recorded seed and replaying its recorded actions (MuJoCo is deterministic given the actions; the
    replayed observation is checked against the recorded one).  From the cloned (qpos, qvel) and remaining time,
    n_cont continuations sample a ~ q (the round's behaviour snapshot) with an independent RNG and follow q to
    termination or H.  A_raw at the prefix is GAE(gamma, lambda) along the continuation with the frozen
    pre-update critic and learner normaliser; A_used = (A_raw - mu_B) / (sigma_B + eps) with the batch's
    statistics (TIS+GAE runs).  For V-trace runs A_used = A_raw is the unweighted actor coefficient
    r_t + gamma v_{t+1} - V(x_t), with the V-trace targets of the continuation computed by the trainer's own
    batch_vtrace_targets from the learner/behaviour log-ratios along it.  Runs with baseline 'constant' use
    V := critic.mu0 along the continuation, as the trainer did.  Reported with Monte Carlo standard errors; this
    is not an oracle.
    """
    import gymnasium as gym

    from .core import BehaviorPolicy

    from ..estimators import gaussian_logprob

    d = load_diag(run_dir, name)
    if d is None or d["actor"].kind != "gaussian" or d["cfg"]["algo"] not in ("tis_gae", "vtrace"):
        return None
    cfg, st, b = d["cfg"], d["state"], d["batch"]
    vtrace = cfg["algo"] == "vtrace"
    H, gamma = int(cfg["horizon"]), float(cfg["gamma"])
    lam = float(cfg["lambda"]) if vtrace else float(cfg["gae_lambda"])
    mu_B, sd_B = d["adv_stats"] if not vtrace else (0.0, 1.0)
    eps_n = 0.0 if vtrace else float(cfg["adv_norm_eps"])
    beh = BehaviorPolicy(d["actor"], st["sampler_snapshot"])
    rng = np.random.default_rng([seed, 0xC10E])
    N = len(b["t"])
    order = np.argsort(b["t"], kind="stable")
    picks = order[np.linspace(0, N - 1, n_prefix + 2).astype(int)[1:-1]]
    env = gym.make(cfg["env_id"], disable_env_checker=True, max_episode_steps=H)
    raw_env = env.unwrapped
    ns = st["norm"]
    critic = d["critic"]
    rows_out, n_steps = [], 0
    with torch.no_grad():
        for i in picks:
            k, t0 = int(b["episode_row"][i]), int(b["t"][i])
            ep_idx = np.nonzero(b["episode_row"] == k)[0]
            acts = b["action"][ep_idx[np.argsort(b["t"][ep_idx])]]
            o, _ = env.reset(seed=int(b["episode_seed"][k]))
            for a in acts[:t0]:
                o, *_ = env.step(a)
            n_steps += t0
            replay_err = float(np.abs(np.asarray(o) - b["raw_obs"][i]).max())
            qpos, qvel = raw_env.data.qpos.copy(), raw_env.data.qvel.copy()
            vals = []
            for _ in range(n_cont):
                raw_env.set_state(qpos, qvel)
                ob, t, R, Vs, done_term = np.asarray(o, dtype=np.float64), t0, [], [], False
                log_rho = []
                while True:
                    ttg = np.array([(H - t) / H])
                    x = torch.as_tensor(features(ns, ob[None], ttg), dtype=DTYPE)
                    Vs.append(float(critic.mu0) if cfg.get("baseline") == "constant" else float(critic(x)))
                    a, info = beh.act(beh.features(ob[None], ttg), rng)
                    if vtrace:
                        mu, ls = d["actor"](x)
                        lp = float(gaussian_logprob(torch.as_tensor(info["latent"], dtype=DTYPE), mu, ls))
                        log_rho.append(lp - float(info["behavior_logp"][0]))
                    ob, r, term, _, _ = raw_env.step(a[0])
                    ob = np.asarray(ob, dtype=np.float64)
                    R.append(float(r))
                    t += 1
                    n_steps += 1
                    if term or t >= H:
                        done_term = True
                        break
                if vtrace:
                    vals.append(vtrace_prefix_coefficient(R, Vs, log_rho, cfg))
                    continue
                # GAE at the prefix: no bootstrap at termination / H (complete continuation)
                adv, nxt = 0.0, 0.0
                for j in range(len(R) - 1, -1, -1):
                    v_next = Vs[j + 1] if j + 1 < len(R) else 0.0
                    delta = R[j] + gamma * v_next - Vs[j]
                    adv = delta + gamma * lam * (adv if j + 1 < len(R) else 0.0)
                vals.append(adv)
            vals = np.array(vals)
            used = (vals - mu_B) / (sd_B + eps_n)
            rows_out.append({"episode_row": k, "t": t0, "replay_obs_max_err": replay_err,
                             "E_A_raw": float(vals.mean()), "E_A_raw_se": float(vals.std(ddof=1) / np.sqrt(len(vals))),
                             "E_A_used": float(used.mean()), "E_A_used_se": float(used.std(ddof=1) / np.sqrt(len(used))),
                             "batch_A_used_at_prefix": float(d["A_used"][i]), "continuations": int(n_cont)})
    return {"run_dir": str(run_dir), "name": name, "algo": cfg["algo"], "mu_B": None if vtrace else mu_B,
            "sigma_B": None if vtrace else sd_B, "rows": rows_out,
            "env_steps": int(n_steps), "note": "Monte Carlo estimate with SE; not an oracle"}
