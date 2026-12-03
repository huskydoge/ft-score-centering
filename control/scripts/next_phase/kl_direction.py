#!/usr/bin/env python
"""NP Stage 2 add-on to D: does SC's change to the update move the learner toward or away from the behaviour policy?

Exploratory, added 2026-11-07. It was motivated by the logged-metric finding that on Hopper (1,N) SC-on runs have
lower KL(q||p) and tail mass.

For each D output (<out>/<run_id>/<name>.npz with per-group means of c, step_off, step_sc over fresh behaviour
batches), this script loads the same diag checkpoint and its own saved batch (independent of D's fresh batches).
On that batch's states it computes

    g_kl = grad_theta mean_s KL(q(.|s) || p_theta(.|s))        (analytic per state; q = the round's behaviour policy)
    g_tail = grad_theta mean_s sum_a (p_theta - c q)_+          (categorical only; exact)

and then the first-order change of mean KL(q||p) caused by one update of each arm:

    dKL_off = <E step_off, g_kl>,  dKL_sc = <E step_sc, g_kl>,  ddiff = <E (step_sc - step_off), g_kl>

The E is over the D groups (independent batches), so dKL is unbiased given g_kl. g_kl comes from an independent
batch, which gives an unbiased product. The SE is a delete-one-group jackknife over the D groups; g_kl's own
state-sampling noise is not included. Also reported: cos(E c, g_kl), using the U-statistic for ||E c||^2 and the
plain ||g_kl||, and the same quantities for g_tail.

Reading: ddiff < 0 means SC's change makes each update increase the divergence from the behaviour policy less
(or decrease it more) than SC-off does.

Usage: .venv/bin/python scripts/next_phase/kl_direction.py --in-dir results/next_phase/stage2/direction/out \
           --out results/next_phase/stage2/direction/kl_direction.json [--workers 4]
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / "results" / "next_phase" / "runs"


def one(args) -> dict:
    try:
        return _one(args)
    except Exception as e:  # noqa: BLE001
        return {"run_id": Path(args[0]).parent.name, "name": Path(args[0]).stem, "error": repr(e)}


def _one(args) -> dict:
    npz_path, = args
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    import torch

    torch.set_num_threads(1)
    from sc_rl.estimators import categorical_kl, gaussian_kl
    from sc_rl.next_phase.stage2 import direction as DI

    p = Path(npz_path)
    run_id, name = p.parent.name, p.stem
    out = {"run_id": run_id, "name": name}
    try:
        ctx = DI.load_context(RUNS / run_id, name)
    except Exception as e:  # noqa: BLE001
        out["error"] = repr(e)
        return out
    z = np.load(p)
    b = DI.saved_batch(ctx)
    X = ctx.X(b["raw_obs"], b["ttg"])
    params = list(ctx.actor.parameters())

    def flat_grad(loss):
        gs = torch.autograd.grad(loss, params, allow_unused=True)
        return torch.cat([(torch.zeros_like(q) if g is None else g).flatten() for g, q in zip(gs, params)]).numpy()

    if ctx.disc:
        logp = ctx.actor(X)
        logq = torch.as_tensor(b["logq"], dtype=torch.float64)
        kl = categorical_kl(logq, logp).mean()
        g_kl = flat_grad(kl)
        logp = ctx.actor(X)
        tail = (logp.exp() - ctx.cap * logq.exp()).clamp(min=0).sum(-1).mean()
        g_tail = flat_grad(tail)
        kl0, tail0 = float(kl.detach()), float(tail.detach())
    else:
        mu, ls = ctx.actor(X)
        mu_q = torch.as_tensor(b["mu_q"], dtype=torch.float64)
        ls_q = torch.as_tensor(b["log_std_q"], dtype=torch.float64)
        kl = gaussian_kl(mu_q, ls_q, mu, ls).mean()
        g_kl, g_tail, kl0, tail0 = flat_grad(kl), None, float(kl.detach()), None
    G = z["beh__c"].shape[0]
    Cg, So, Ss = z["beh__c"], z["beh__step_off"], z["beh__step_sc"]
    Dg = Ss - So

    def lin(Mg, g):
        return DI.jackknife(lambda idx: float(Mg[idx].mean(0) @ g), G)

    def cosv(Mg, g):
        def f(idx):
            sq, ng = DI.u_sq(Mg[idx]), float(np.linalg.norm(g))
            return float(Mg[idx].mean(0) @ g) / math.sqrt(sq) / ng if sq > 0 and ng > 0 else float("nan")
        return DI.jackknife(f, G)

    # Degenerate SC change (review fix, 2026-11-07): when c is analytically zero (e.g. Lunar c = 2 with no
    # truncation), only round-off is left and the ratio above is a meaningless O(1) number.  Such checkpoints get
    # cos = NaN with a flag; |cos| > 1 (U-statistic denominator noise) is flagged out_of_range and also set to NaN.
    # The stacked (ratio-of-sums) inputs num / usq / gsq are stored so the summary can report a selection-free
    # pooled value next to the mean of per-checkpoint values.
    c_rel = float(np.linalg.norm(Cg.mean(0))) / max(float(np.linalg.norm(So.mean(0))), 1e-300)
    c_degenerate = c_rel < 1e-8

    res = {}
    for gname, g in (("kl", g_kl), ("tail", g_tail)):
        if g is None:
            continue
        for key, Mg in (("off", So), ("sc", Ss), ("diff", Dg)):
            est, se, bad = lin(Mg, g)
            res[f"d{gname}.{key}"] = {"est": est, "se": se, "z": est / se if se and se > 0 else float("nan")}
        est, se, bad = cosv(Cg, g)
        flag = "c_degenerate" if c_degenerate else ("out_of_range" if math.isfinite(est) and abs(est) > 1 else None)
        if flag:
            est, se = float("nan"), float("nan")
        res[f"cos.c.{gname}"] = {"est": est, "se": se, "z": est / se if se and se > 0 else float("nan"), "flag": flag,
                                 "num": float(Cg.mean(0) @ g), "usq": float(DI.u_sq(Cg)), "gsq": float(g @ g)}
        res[f"norm.g_{gname}"] = float(np.linalg.norm(g))
    res["c_rel_norm"] = c_rel
    out.update({"kl_qp_saved_batch": kl0, "tail_saved_batch": tail0, "groups": int(G), "stats": res,
                "round": int(ctx.state["round"]), "lag": int(ctx.cfg["lag"])})
    return out


RID = re.compile(r"^fu\.(?P<block>[^.]+)\.(?P<task>[a-z]+)\.(?P<method>[a-z_]+)\.(?P<rest>.+)\.s(?P<seed>\d+)$")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--in-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    files = sorted(Path(a.in_dir).glob("*/*.npz"))
    with ProcessPoolExecutor(a.workers) as ex:
        rows = list(ex.map(one, [(str(f),) for f in files], chunksize=2))
    cells = defaultdict(list)
    for r in rows:
        m = RID.match(r["run_id"])
        if not m or "error" in r:
            continue
        arm = "on" if m["method"].endswith("_sc") else "off"
        algo = "vtrace" if m["method"].startswith("vtrace") else "tis_gae"
        rest = re.sub(r"\.K\d+", "", m["rest"]).replace(".D1", ".W")
        cells[f"{m['task']}.{algo}.{rest}|{arm}"].append(r)
    from scipy import stats as sst

    summ = {}
    for cell, rs in sorted(cells.items()):
        keys = sorted({k for r in rs for k in r["stats"] if isinstance(r["stats"][k], dict)})
        s = {"n_checkpoints": len(rs)}
        for k in keys:
            v = np.array([r["stats"][k]["est"] for r in rs if k in r["stats"]], dtype=float)
            v = v[np.isfinite(v)]
            if len(v) < 2:
                continue
            seeds = defaultdict(list)
            for r in rs:
                if k in r["stats"] and math.isfinite(r["stats"][k]["est"]):
                    seeds[r["run_id"]].append(r["stats"][k]["est"])
            sm = np.array([np.mean(x) for x in seeds.values()])
            h = float(sst.t.ppf(0.975, len(sm) - 1) * sm.std(ddof=1) / math.sqrt(len(sm))) if len(sm) > 1 else float("nan")
            s[k] = {"mean": float(v.mean()), "median": float(np.median(v)), "n_pos": int((v > 0).sum()),
                    "n_neg": int((v < 0).sum()), "n_z_pos2": int(sum(1 for r in rs if k in r["stats"] and
                                                                       r["stats"][k].get("z", 0) > 2)),
                    "n_z_neg2": int(sum(1 for r in rs if k in r["stats"] and r["stats"][k].get("z", 0) < -2)),
                    "seed_mean": float(sm.mean()), "seed_t_ci95": [float(sm.mean() - h), float(sm.mean() + h)],
                    "n_seeds": int(len(sm))}
        for k in [k for k in keys if k.startswith("cos.c.")]:
            ok = [r["stats"][k] for r in rs if k in r["stats"] and not r["stats"][k].get("flag")
                  and "num" in r["stats"][k]]
            if ok and k in s:
                den = math.sqrt(max(sum(x["usq"] for x in ok), 0.0) * sum(x["gsq"] for x in ok))
                s[k]["stacked"] = float(sum(x["num"] for x in ok) / den) if den > 0 else float("nan")
                s[k]["n_flagged"] = int(sum(1 for r in rs if k in r["stats"] and r["stats"][k].get("flag")))
        # relative: SC's change in first-order KL growth / SC-off's KL growth (ratio of means)
        try:
            s["dkl.rel_diff_over_off"] = float(np.mean([r["stats"]["dkl.diff"]["est"] for r in rs]) /
                                               abs(np.mean([r["stats"]["dkl.off"]["est"] for r in rs])))
        except Exception:  # noqa: BLE001
            pass
        summ[cell] = s
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump({"rows": rows, "cells": summ, "note": __doc__.split("\n\n")[0]}, open(a.out, "w"), indent=1)
    for cell, s in summ.items():
        d = s.get("dkl.diff", {})
        o = s.get("dkl.off", {})
        c = s.get("cos.c.kl", {})
        print(f"{cell:34s} n={s['n_checkpoints']:3d}  dKL_off={o.get('mean', float('nan')):+.3e}  "
              f"dKL_sc-off={d.get('mean', float('nan')):+.3e} ({d.get('n_pos')}+/{d.get('n_neg')}-, "
              f"z>2:{d.get('n_z_pos2')} z<-2:{d.get('n_z_neg2')})  rel={s.get('dkl.rel_diff_over_off', float('nan')):+.3f}  "
              f"cos(c,gKL)={c.get('mean', float('nan')):+.3f} CI={c.get('seed_t_ci95')} stacked={c.get('stacked', float('nan')):+.3f} "
              f"flagged={c.get('n_flagged', 0)}")


if __name__ == "__main__":
    main()
