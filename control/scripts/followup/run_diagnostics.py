#!/usr/bin/env python
"""Post-hoc diagnostics on frozen checkpoints of confirmatory runs (FOLLOWUP_PROPOSAL.md section 7).

  frozen_buffer  raw-gradient identity, ||mean A m|| vs mean ||A m||, one-step optimiser KL (no env steps)
  stage          per-stage (10 bins of t) means of A_raw, A_used, G - V from metrics.jsonl (no env steps)
  clone          Hopper simulator-clone continuations at 10% / 50% checkpoints (env steps, charged to the
                 evaluation/diagnostic budget; capped by budget.diag_clone_transitions)
  trend          within-pilot terciles of the activation statistics at the selected lags (post-hoc, no env steps)
  cap2_tail      exact E_q[(rho - 2)_+] on saved LunarLander batches, TIS pilot vs same-lag V-trace (post-hoc, no env steps)
"""

from __future__ import annotations

import argparse
import sys
import time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from sc_rl.followup.config import CONFIGS, RESULTS, load_matrix  # noqa: E402
from sc_rl.followup.core import SlotEnvs, build_actor, features  # noqa: E402
from sc_rl.followup.diagnose import clone_check, frozen_buffer_check  # noqa: E402
from sc_rl.followup.schedule import apply_budget_override, extra_usage, record_extra, status  # noqa: E402
from sc_rl.utils import read_json, read_jsonl, write_json  # noqa: E402

OUT = RESULTS / "diagnostics"


def confirm_runs(blocks=("main", "vtrace_sc")):
    out = []
    for d in sorted((RESULTS / "runs").glob("fu.*")):
        if not (d / "manifest.json").exists():
            continue
        sp = read_json(d / "manifest.json")["run"]
        if sp["block"] in blocks and status(RESULTS, d.name) == "complete":
            out.append((d, sp))
    return out


def do_frozen(args):
    rows = []
    blocks = tuple(args.blocks.split(","))
    for d, sp in confirm_runs(blocks):
        if sp["seed"] not in args.seeds or ".boundary." in d.name or (args.tasks and sp["task"] not in args.tasks):
            continue
        for name in ("diag_010", "diag_050", "diag_090"):
            t0 = time.time()
            r = frozen_buffer_check(d, name, diag_k=args.diag_k)
            if r:
                r.update({"task": sp["task"], "method": sp["method"], "seed": sp["seed"], "lag": sp["lag"],
                          "block": sp["block"], "full_age": r["realized_lag"] == sp["lag"], "seconds": time.time() - t0})
                rows.append(r)
                print(f"frozen {d.name} {name}: identity err {r['identity_max_abs_err']:.2e} "
                      f"|mean A m| {r['norm_mean_A_m']:.3g} mean|A m| {r['mean_norm_A_m']:.3g} "
                      f"rel {r['rel_norm_mean_A_m']:.3g} KL(base||sc step) {r.get('step_kl_base_vs_sc', float('nan')):.2e}",
                      flush=True)
    name = "frozen_buffer.json" if blocks == ("main", "vtrace_sc") else f"frozen_buffer_{'_'.join(blocks)}.json"
    if args.tasks:
        name = name.replace(".json", f"_{'_'.join(args.tasks)}.json")
    write_json(OUT / name, {"rows": rows, "seeds": args.seeds, "blocks": list(blocks), "diag_k": args.diag_k,
                            "tasks": args.tasks})


def do_stage(args):
    agg = defaultdict(list)
    for d, sp in confirm_runs():
        ms = read_jsonl(d / "metrics.jsonl")
        N = read_json(d / "manifest.json")["config"]["nominal_steps"]
        for frac in (0.1, 0.5, 0.9):
            m = next((x for x in ms if x["env_steps"] >= frac * N and "stage" in x), None)
            if m:
                agg[(sp["block"], sp["task"], sp["method"], frac)].append(m["stage"])
    out = {}
    for (blk, task, meth, frac), st in sorted(agg.items()):
        # pool the runs' bins weighted by sample count; a bin no run reached is null, not 0
        keys = [k for k in st[0] if k != "count"]
        cnt = np.sum([s["count"] for s in st], 0).astype(float)
        pooled = {k: [None if c == 0 else round(float(x), 4) for x, c in
                      zip(np.sum([np.multiply(s[k], s["count"]) for s in st], 0) / np.maximum(cnt, 1), cnt)]
                  for k in keys}
        out[f"{blk}/{task}/{meth}/{int(frac * 100)}%"] = pooled | {"count": cnt.astype(int).tolist(), "n_runs": len(st)}
    write_json(OUT / "stage_residuals.json", out)
    print(f"stage residuals: {len(out)} groups")


def do_trend(M):
    act, stress = M["pilot"]["mechanism_activation"], M["pilot"]["stress"]
    thr_rel, thr_tail = float(act["min_rel_correction"]), float(act["min_tail_mass"])
    lo, hi = stress["kl_window"]
    selected = {t: v["selected_lag"] for t, v in read_json(CONFIGS / "stress_gate.json")["tasks"].items()}
    rows, window = [], []
    for d in sorted((RESULTS / "runs").glob("fu.pilot_stress.*")):
        sp = read_json(d / "manifest.json")["run"]
        if sp["method"] != stress["method"]:
            continue
        ms = [m for m in read_jsonl(d / "metrics.jsonl") if "rel_center_grad_unbiased" in m]
        passing = [m for m in ms if lo <= m["kl_q_p_mean"] <= hi and m["tail_mass"] >= thr_tail
                   and m["rel_center_grad_unbiased"] >= thr_rel]
        window.append({"run": d.name, "lag": sp["lag"], "seed": sp["seed"],
                       "rounds_kl_in_window": sum(lo <= m["kl_q_p_mean"] <= hi for m in ms),
                       "rounds_in_window_passing_both": len(passing),
                       "first_passing": next(({k: m.get(k) for k in ("env_steps", "realized_lag", "kl_q_p_mean", "tail_mass",
                                                                     "rel_center_grad_unbiased")} for m in passing), None)})
        if sp["lag"] != selected[sp["task"]]:
            continue
        fa = [m for m in ms if m.get("realized_lag") == sp["lag"]]
        u, t = (np.array([m[k] for m in fa]) for k in ("rel_center_grad_unbiased", "tail_mass"))
        terciles = []
        for idx in np.array_split(np.arange(len(fa)), 3):
            terciles.append({"env_steps": [fa[idx[0]]["env_steps"], fa[idx[-1]]["env_steps"]], "rounds": len(idx),
                             "rel_unbiased_q50": float(np.median(u[idx])), "frac_rel_ge_threshold": float(np.mean(u[idx] >= thr_rel)),
                             "tail_q50": float(np.median(t[idx])),
                             "kl_q50": float(np.median([fa[i]["kl_q_p_mean"] for i in idx]))})
        rows.append({"run": d.name, "task": sp["task"], "lag": sp["lag"], "seed": sp["seed"],
                     "aux_k": read_json(d / "manifest.json")["config"].get("aux_k"), "terciles": terciles,
                     "frac_rounds_passing_both": float(np.mean((u >= thr_rel) & (t >= thr_tail))),
                     "frac_rel_negative": float(np.mean(u < 0))})
    write_json(OUT / "activation_trend.json", {"rows": rows, "window_rounds": window, "thresholds": act, "kl_window": [lo, hi],
                                               "status": "post-hoc; does not alter the pre-registered rule outcome"})
    print(f"activation trend: {len(rows)} selected-lag runs", flush=True)


@torch.no_grad()
def do_cap2_tail():
    rows, cap = [], 2.0
    for pattern in ("fu.pilot_stress.lunar.tis_gae.L16.s*", "fu.vtrace_sc.lunar.vtrace.L16.s*", "fu.vtrace_sc.lunar.vtrace_sc.L16.s*"):
        for d in sorted((RESULTS / "runs").glob(pattern)):
            cfg = read_json(d / "manifest.json")["config"]
            env = SlotEnvs(cfg["env_id"], 1, int(cfg["horizon"]))  # dimensions only; never stepped
            actor = build_actor(env, cfg, cfg["actor_hidden"], 0)
            env.envs[0].close()
            for name in ("diag_010", "diag_050", "diag_090"):
                st = torch.load(d / "checkpoints" / f"{name}.pt", weights_only=False)
                actor.load_state_dict(st["actor"])
                z = np.load(d / "diag" / f"{name}_batch.npz", allow_pickle=False)
                logp = actor(torch.as_tensor(features(st["norm"], z["raw_obs"], z["ttg"]), dtype=torch.float64))
                logq = torch.as_tensor(z["logq"], dtype=torch.float64)
                p, q = logp.exp(), logq.exp()
                rows.append({"run": d.name, "checkpoint": name, "n": len(logq),
                             "tail_cap2": float((p - cap * q).clamp(min=0).sum(-1).mean()),
                             "kl_q_p": float((q * (logq - logp)).sum(-1).mean()), "max_rho": float((p / q).max())})
    write_json(OUT / "lunar_cap2_tail.json", {"rows": rows, "cap": cap, "env_steps": 0,
                                              "status": "post-hoc; V-trace runs are indirect evidence for TIS"})
    print(f"cap-2 tail: {len(rows)} checkpoints", flush=True)


CLONE_METHODS = ("tis_gae", "tis_gae_sc", "vtrace", "vtrace_sc")


def do_clone(args, M):
    cap = int(M["budget"]["diag_clone_transitions"])
    used = extra_usage(RESULTS).get("diagnostics", {}).get("eval", 0)
    rows = []
    blocks = tuple(args.clone_blocks.split(","))
    for d, sp in confirm_runs(blocks):
        if sp["task"] != "hopper" or sp["seed"] not in args.clone_seeds or sp["method"] not in CLONE_METHODS \
                or (args.clone_lag is not None and sp["lag"] != args.clone_lag) or ".boundary." in d.name:
            continue
        for name in ("diag_010", "diag_050"):
            if used + args.n_prefix * args.n_cont * 1000 > cap:
                print(f"clone budget reached ({used} of {cap}); stopping")
                break
            t0, c0 = time.time(), time.process_time()
            r = clone_check(d, name, args.n_prefix, args.n_cont)
            if r is None:
                continue
            r.update({"method": sp["method"], "seed": sp["seed"], "lag": sp["lag"], "block": sp["block"]})
            used += r["env_steps"]
            record_extra(RESULTS, {"phase": "diagnostics", "kind": f"clone:{d.name}:{name}", "train_transitions": 0,
                                   "eval_transitions": r["env_steps"], "wall_seconds": time.time() - t0,
                                   "cpu_seconds": time.process_time() - c0})
            rows.append(r)
            e = np.array([x["E_A_used"] for x in r["rows"]])
            se = np.array([x["E_A_used_se"] for x in r["rows"]])
            print(f"clone {d.name} {name}: E[A_used|s] = {np.round(e, 3)} (SE {np.round(se, 3)}), "
                  f"{r['env_steps']} steps", flush=True)
    name = "hopper_clone.json" if blocks == ("main",) else f"hopper_clone_{'_'.join(blocks)}.json"
    write_json(OUT / name, {"rows": rows, "used_transitions_all_clone_sessions": used, "cap": cap, "blocks": list(blocks),
                            "n_prefix": args.n_prefix, "n_cont": args.n_cont})


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--what", default="frozen,stage,clone")
    ap.add_argument("--seeds", type=lambda s: [int(x) for x in s.split(",")], default=[200, 201, 202])
    ap.add_argument("--clone-seeds", type=lambda s: [int(x) for x in s.split(",")], default=[200, 201])
    ap.add_argument("--n-prefix", type=int, default=8)
    ap.add_argument("--n-cont", type=int, default=16)
    ap.add_argument("--blocks", default="main,vtrace_sc", help="frozen: run blocks to diagnose (e.g. pilot_stress)")
    ap.add_argument("--tasks", type=lambda s: s.split(","), default=None, help="frozen: only these tasks (adds a suffix)")
    ap.add_argument("--clone-blocks", default="main", help="clone: run blocks (e.g. pilot_stress, vtrace_sc)")
    ap.add_argument("--clone-lag", type=int, default=None, help="clone: only runs at this lag")
    ap.add_argument("--diag-k", type=int, default=1024, help="frozen: Gaussian centre draws (>= the run's K)")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    M = apply_budget_override(load_matrix())
    what = set(args.what.split(","))
    if "frozen" in what:
        do_frozen(args)
    if "stage" in what:
        do_stage(args)
    if "clone" in what:
        do_clone(args, M)
    if "trend" in what:
        do_trend(M)
    if "cap2_tail" in what:
        do_cap2_tail()
    return 0


if __name__ == "__main__":
    sys.exit(main())
