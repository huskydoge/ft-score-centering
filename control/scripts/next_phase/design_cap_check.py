"""Design-stage checks for the next phase (no env steps): SC correction size and Gaussian K error under cap 1 vs 2.

1. On the saved main-block buffers (TIS+GAE, Hopper L4 / LunarLander L16, seeds 200-202, 10/50/90 % checkpoints),
   recompute the frozen-buffer SC correction with w = min(rho, c) for c in {2, 1}.  A_used (normalised GAE) does not
   depend on the cap, so this is the counterfactual correction for the same (p, q, data), not the trajectory a
   c = 1 learner would produce.
2. Gaussian K ladder (reference K = 4096, 4 replicates) at c = 1 on Hopper L4 main-block checkpoints and at c = 2 on
   the Hopper L16 SC-off stress pilot checkpoints.

3. Episode-level split of the batch correction into a systematic part and zero-mean noise.  Episodes of one batch
   are (nearly) i.i.d. given (p, q, critic, normaliser), so for per-episode sums S_e of A_t m_w(s_t),
   sum_{e != f} S_e . S_f is unbiased for ||E[sum_e S_e]||^2 (signed: negative means noise dominates).  The same
   is done for the SC-off gradient A w z and the SC gradient A (w z - m_w); the noise variance of each batch
   gradient is the sample covariance trace of S_e times E.  (Batch advantage normalisation couples episodes
   weakly through mu_B, sigma_B; ignored.)

Only the cap seen by sc_rl.followup.diagnose is overridden; training code is not touched.
Usage: python scripts/next_phase/design_cap_check.py results/next_phase/design_checks/cap_check.json
"""
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch

from sc_rl.followup import diagnose as D

ROOT = Path(__file__).resolve().parents[2] / "results" / "followup" / "runs"
_load = D.load_diag


def use_cap(cap):
    def f(run_dir, name):
        d = _load(run_dir, name)
        if d is not None and cap is not None:
            d["cap"] = cap
        return d
    D.load_diag = f


def episode_split(d, cap, K=1024, seed=5):
    """Per-episode sums of the SC-off gradient and of the correction; systematic norm and noise variance."""
    actor, X, b = d["actor"], d["X"], d["batch"]
    A = torch.as_tensor(d["A_used"], dtype=torch.float64)
    N = X.shape[0]
    aux = None
    if actor.kind == "gaussian":
        aux = torch.as_tensor(np.random.default_rng(seed).standard_normal((N, K, actor.act_dim)))
    terms, _ = D._terms(actor, X, b, cap, aux)
    params = list(actor.parameters())
    rows = b["episode_row"]
    Sb, Sc = [], []
    for e in np.unique(rows):
        msk = torch.as_tensor(rows == e)
        Sb.append(D._flat_grad((A[msk] * terms.main[msk]).sum() / N, params))
        Sc.append(D._flat_grad((A[msk] * terms.correction[msk]).sum() / N, params))
    out = {"episodes": len(Sb)}
    for tag, S in (("base", torch.stack(Sb)), ("corr", torch.stack(Sc)), ("sc", torch.stack(Sb) - torch.stack(Sc))):
        E, tot = S.shape[0], S.sum(0)
        sig2 = float(tot @ tot - (S * S).sum()) * E / (E - 1)         # unbiased ||E[sum_e S_e]||^2
        noise = float(((S - S.mean(0)) ** 2).sum()) * E / (E - 1)     # trace Var(sum_e S_e)
        out[f"{tag}_raw"] = float(tot.norm())
        out[f"{tag}_sys_signed"] = math.copysign(math.sqrt(abs(sig2)), sig2)
        out[f"{tag}_sys_sq"] = sig2
        out[f"{tag}_noise_var"] = noise
    return out


def main(out_path: str) -> None:
    rows = []
    for task, lag in (("lunar", 16), ("hopper", 4)):
        for seed in (200, 201, 202):
            rd = ROOT / f"fu.main.{task}.tis_gae.L{lag}.s{seed}"
            for name in ("diag_010", "diag_050", "diag_090"):
                for cap in (2.0, 1.0):
                    use_cap(cap)
                    out = D.frozen_buffer_check(rd, name, diag_k=1024)
                    if out is None:
                        continue
                    tail = None
                    d = D.load_diag(rd, name)
                    if d["actor"].kind == "categorical":                 # exact E_q[(rho - c)_+]
                        with torch.no_grad():
                            p = d["actor"](d["X"]).exp()
                        tail = float((p - cap * torch.as_tensor(d["batch"]["logq"]).exp()).clamp(min=0).sum(-1).mean())
                    base = out.get("base_step_kl", 0.0)
                    ch = (max(out["step_kl_base_vs_sc"], 0.0) / base) ** 0.5 if base > 0 else float("nan")
                    rows.append({"task": task, "lag": lag, "seed": seed, "name": name, "cap": cap,
                                 "full_age": out["realized_lag"] == lag, "rel_norm_mean_A_m": out["rel_norm_mean_A_m"],
                                 "cos_base_sc": out["cos_base_sc"], "one_step_change_fraction": ch,
                                 "exact_tail_mass": tail, "centre_k": out["centre_k"], **episode_split(d, cap)})
                    print(json.dumps(rows[-1]), flush=True)
    kchecks = []
    for cap, run, seeds in ((1.0, "fu.main.hopper.tis_gae.L4", (200, 201)),
                            (None, "fu.pilot_stress.hopper.tis_gae.L16", (0, 1))):
        use_cap(cap)
        for seed in seeds:
            for name in ("diag_050", "diag_090"):
                rd = ROOT / f"{run}.s{seed}"
                r = D.gaussian_k_check(rd, name, None, [16, 64, 256, 1024], 4096, replicates=4)
                kchecks.append({"run": f"{run}.s{seed}", "name": name, "cap": cap if cap is not None else 2.0,
                                "realized_lag": r["realized_lag"], "ratio_vs_k4096": r["ratio"], "ref_norm": r["ref_norm"]})
                print(json.dumps(kchecks[-1]), flush=True)
    D.load_diag = _load
    summary = {}
    for task in ("lunar", "hopper"):
        for cap in (2.0, 1.0):
            rr = [r for r in rows if r["task"] == task and r["cap"] == cap]
            summary[f"{task}_c{cap:g}"] = {
                k: {"median": float(np.median([r[k] for r in rr])), "min": float(min(r[k] for r in rr)),
                    "max": float(max(r[k] for r in rr))}
                for k in ("rel_norm_mean_A_m", "one_step_change_fraction", "cos_base_sc")
                + (("exact_tail_mass",) if task == "lunar" else ())}
            for sub, names in (("all", ("diag_010", "diag_050", "diag_090")), ("50_90", ("diag_050", "diag_090"))):
                ss = [r for r in rr if r["name"] in names]
                summary[f"{task}_c{cap:g}"][f"pooled_{sub}"] = {
                    # signed sum of squared systematic norms over pooled raw squared norms (correction / SC-off grad)
                    "corr_sys_sq_over_corr_raw_sq": sum(r["corr_sys_sq"] for r in ss) / sum(r["corr_raw"] ** 2 for r in ss),
                    "corr_sys_sq_over_base_raw_sq": sum(r["corr_sys_sq"] for r in ss) / sum(r["base_raw"] ** 2 for r in ss),
                    "base_sys_sq_over_base_raw_sq": sum(r["base_sys_sq"] for r in ss) / sum(r["base_raw"] ** 2 for r in ss),
                    "noise_var_sc_over_base": sum(r["sc_noise_var"] for r in ss) / sum(r["base_noise_var"] for r in ss),
                    "episodes_median": float(np.median([r["episodes"] for r in ss]))}
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    Path(out_path).write_text(json.dumps({"env_steps": 0, "note": __doc__, "summary": summary, "rows": rows,
                                          "k_check": kchecks}, indent=1))


if __name__ == "__main__":
    main(sys.argv[1])
