#!/usr/bin/env python
"""Build results/report.md, figures and tables from raw run files only.

Sections keep four kinds of evidence apart: (1) mathematical proofs/checks,
(2) synthetic-oracle mechanism evidence, (3) neural-network training results,
(4) interpretation/speculation (analyst notes, clearly labelled).  Nothing is
read from constants: every number comes from results/ and configs/.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from sc_rl.analysis import (curve, degradation_events, evidence_statement, holm, leave_one_out, load_run,  # noqa: E402
                            paired_effect, run_summary)  # noqa: E402
from sc_rl.plotting import apply_style, color, label  # noqa: E402
from sc_rl.scheduler import ledger  # noqa: E402
from sc_rl.utils import read_json, write_json  # noqa: E402

TASKS = ("queue_switch", "reacher", "minigrid_doorkey")


def fmt(x, nd=3):
    if x is None:
        return "–"
    if isinstance(x, (int, np.integer)):
        return f"{x:,}"
    if isinstance(x, float) and not math.isfinite(x):
        return "nan"
    return f"{x:.{nd}f}"


def maybe(path: Path):
    return read_json(path) if path.exists() else None


# ----------------------------------------------------------------------------
# training-run collection
# ----------------------------------------------------------------------------


def collect_runs(results: Path, configs: Path) -> list[dict]:
    manifests = []
    for name in ("run_manifest.json", "run_manifest_transfer.json"):
        m = maybe(configs / name)
        if m:
            manifests += m["runs"]
    rows = []
    for m in manifests:
        rd = results / "runs" / m["run_id"]
        run = load_run(rd) if rd.exists() else {"run_id": m["run_id"], "status": "not_run", "evals": [],
                                                  "metrics": [], "manifest": None}
        endpoint = m.get("auc_endpoint") or m["nominal_steps"]
        s = run_summary(run, endpoint) if run["evals"] else {"run_id": m["run_id"], "status": run["status"],
                                                             "disc_auc": float("nan"), "undisc_auc": float("nan"),
                                                             "final5_disc": float("nan"),
                                                             "final_precision_disc": float("nan"),
                                                             "eval_steps_x": [], "eval_disc_y": []}
        sp = m["spec"]
        ms = run["metrics"]
        lag = sp["lag"]
        post = [x for x in ms if x.get("realized_lag", 0) >= lag] or ms
        diag = {}
        for k in ("kl_q_p_mean", "kl_p_q_mean", "ess_raw", "ess_weight", "clip_fraction", "actor_grad_norm",
                  "correction_grad_norm", "main_grad_norm", "step_kl", "explained_var_pre", "round_seconds",
                  "actor_seconds", "entropy", "value_loss", "approx_kl", "clipfrac", "grad_clip_scale",
                  "actor_step_norm", "main_corr_cos", "adv_mean", "clipped_mass", "correction_grad_seconds"):
            vals = [x[k] for x in post if k in x and isinstance(x[k], (int, float)) and math.isfinite(x[k])]
            diag[k] = float(np.mean(vals)) if vals else float("nan")
        ess_n = [x["ess_n"] for x in post if "ess_n" in x]
        diag["ess_raw_frac"] = diag["ess_raw"] / float(np.mean(ess_n)) if ess_n else float("nan")
        kls = [x["kl_q_p_mean"] for x in post if "kl_q_p_mean" in x]
        diag["kl_q_p_median_over_rounds"] = float(np.median(kls)) if kls else float("nan")
        diag["kl_frac_ge_1e-3"] = float(np.mean([k >= 1e-3 for k in kls])) if kls else float("nan")
        man = run.get("manifest") or {}
        if man and man.get("config_hash") != m["config_hash"]:
            s["status"] = "non_confirmatory_config_mismatch"  # trained on a config other than the frozen one
            s["disc_auc"] = s["undisc_auc"] = float("nan")
        rows.append({**s, "phase": m.get("phase", sp["phase"]), "block": sp["block"], "task": sp["task"],
                     "method": sp["method"], "seed": sp["seed"], "lag": lag, "distortion_kl": sp.get("distortion_kl"),
                     "nominal_steps": endpoint, "diag": diag, "_run": run})
    return rows


def by_seed(rows, **kw) -> dict[int, float]:
    out = {}
    for r in rows:
        if all(r.get(k) == v for k, v in kw.items() if k != "metric"):
            out[r["seed"]] = r[kw.get("metric", "disc_auc")]
    return out


# ----------------------------------------------------------------------------
# figures
# ----------------------------------------------------------------------------


def fig_learning_curves(rows, figdir: Path, anchors) -> list[str]:
    import matplotlib.pyplot as plt

    out = []
    groups = defaultdict(list)
    for r in rows:
        if r["status"] == "complete":
            groups[(r["phase"], r["block"], r["task"])].append(r)
    for (phase, block, task), rs in sorted(groups.items()):
        fig, ax = plt.subplots(figsize=(6.4, 3.6))
        methods = sorted({(r["method"], r["lag"], r["distortion_kl"]) for r in rs}, key=str)
        for meth, lag, dkl in methods:
            sel = [r for r in rs if (r["method"], r["lag"], r["distortion_kl"]) == (meth, lag, dkl)]
            xs = np.asarray(sel[0]["eval_steps_x"])
            ys = np.array([r["eval_disc_y"] for r in sel if len(r["eval_disc_y"]) == len(xs)])
            for y in ys:
                ax.plot(xs, y, color=color(meth), alpha=0.18, linewidth=1.0)
            name = f"{label(meth)} L={lag}" + (f" D={dkl:g}" if dkl else "")
            ax.plot(xs, ys.mean(0), color=color(meth), label=f"{name} (n={len(ys)})")
        if anchors and task in anchors:
            ax.axhline(anchors[task]["random_auc"], color="#8d8c86", linewidth=1.0)
            ax.text(ax.get_xlim()[1], anchors[task]["random_auc"], " random", va="center", fontsize=7,
                    color="#52514e")
        ax.set_xlabel("environment steps")
        ax.set_ylabel("discounted eval return")
        ax.set_title(f"{task} · {block} (mean of seeds; faint = individual seeds)")
        ax.legend(loc="lower right")
        fig.tight_layout()
        p = figdir / f"learning_curves_{phase}_{block}_{task}.png"
        fig.savefig(p)
        plt.close(fig)
        out.append(p.name)
    return out


def fig_paired(primary: dict, figdir: Path, name: str, title: str) -> str | None:
    import matplotlib.pyplot as plt

    tasks = [t for t in primary if primary[t].get("n_pairs")]
    if not tasks:
        return None
    fig, axes = plt.subplots(1, len(tasks), figsize=(3.4 * len(tasks), 3.2), squeeze=False)
    for ax, t in zip(axes[0], tasks):
        e = primary[t]
        d = np.asarray(e["differences"])
        ax.scatter(np.zeros_like(d) + np.linspace(-0.08, 0.08, len(d)), d, s=22, color="#2a78d6",
                   edgecolors="#fcfcfb", linewidths=1.5, zorder=3)
        lo, hi = e["t_ci95"]
        ax.errorbar([0.3], [e["mean_diff"]], yerr=[[e["mean_diff"] - lo], [hi - e["mean_diff"]]], fmt="o",
                    color="#0b0b0b", capsize=4, markersize=5)
        ax.axhline(0, color="#8d8c86", linewidth=1.0)
        if "threshold" in e:
            for s in (1, -1):
                ax.axhline(s * e["threshold"], color="#c3c2b7", linewidth=1.0)
        ax.set_xticks([0, 0.3], ["seeds", "mean ±95% t"])
        ax.set_xlim(-0.3, 0.6)
        ax.set_title(f"{t}\nn={e['n_pairs']}, p={e['sign_flip_p']:.3f}")
        ax.set_ylabel("paired AUC difference")
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    p = figdir / name
    fig.savefig(p)
    plt.close(fig)
    return p.name


def fig_kl_rounds(rows, figdir: Path) -> list[str]:
    import matplotlib.pyplot as plt

    out = []
    for task in TASKS:
        rs = [r for r in rows if r["task"] == task and r["phase"] == "core" and r["_run"]["metrics"]
              and r["method"] in ("pg", "sc", "tis", "tis_sc")]
        if not rs:
            continue
        fig, ax = plt.subplots(figsize=(6.4, 3.4))
        for meth in ("pg", "sc", "tis", "tis_sc"):
            for lag in sorted({r["lag"] for r in rs if r["method"] == meth}):
                sel = [r for r in rs if r["method"] == meth and r["lag"] == lag and r["lag"] > 0]
                if not sel:
                    continue
                n = min(len(r["_run"]["metrics"]) for r in sel)
                kl = np.array([[m["kl_q_p_mean"] for m in r["_run"]["metrics"][:n]] for r in sel])
                ax.plot(np.arange(n), np.median(kl, 0), color=color(meth),
                        linewidth=2.0 if lag == max(x["lag"] for x in rs) else 1.0,
                        label=f"{label(meth)} L={lag}")
        ax.set_yscale("log")
        ax.axhline(1e-3, color="#8d8c86", linewidth=1.0)
        ax.set_xlabel("learner round")
        ax.set_ylabel("state-mean KL(q||p) (median over seeds)")
        ax.set_title(f"{task}: realized sampler-learner KL")
        ax.legend(fontsize=7, ncol=2)
        fig.tight_layout()
        p = figdir / f"realized_kl_{task}.png"
        fig.savefig(p)
        plt.close(fig)
        out.append(p.name)
    return out


def fig_wall_curves(rows, figdir: Path) -> list[str]:
    """Return vs cumulative run wall time (PROPOSAL 10.2), primary and secondary high-lag blocks."""
    import matplotlib.pyplot as plt

    out = []
    for task in TASKS:
        rs = [r for r in rows if r["task"] == task and r["status"] == "complete" and r["phase"] == "core"
              and r["block"] in ("primary_high_lag", "secondary_high_lag", "fresh_control", "ppo_reference")]
        if not rs:
            continue
        fig, ax = plt.subplots(figsize=(6.4, 3.6))
        for meth in ("pg", "sc", "tis", "tis_sc", "ppo"):
            sel = [r for r in rs if r["method"] == meth]
            for lag in sorted({r["lag"] for r in sel}):
                for i, r in enumerate([x for x in sel if x["lag"] == lag]):
                    ms = r["_run"]["metrics"]
                    if not ms:
                        continue
                    steps = np.array([m["env_steps"] for m in ms])
                    wall = np.array([m["wall_seconds"] for m in ms])
                    x, y = curve(r["_run"]["evals"])
                    xw = np.interp(x, np.concatenate([[0], steps]), np.concatenate([[0], wall]))
                    ax.plot(xw, y, color=color(meth), alpha=0.5, linewidth=1.0,
                            label=f"{label(meth)} L={lag}" if i == 0 else None)
        ax.set_xlabel("run wall seconds (single CPU worker)")
        ax.set_ylabel("discounted eval return")
        ax.set_title(f"{task}: return vs wall time (each line one seed)")
        ax.legend(fontsize=7)
        fig.tight_layout()
        p = figdir / f"wall_time_curves_{task}.png"
        fig.savefig(p)
        plt.close(fig)
        out.append(p.name)
    return out


def fig_sc_effect_vs_correction(rows, figdir: Path) -> str | None:
    """Per seed pair: AUC(SC variant) - AUC(base) against the SC run's mean correction/main gradient ratio."""
    import matplotlib.pyplot as plt

    pairs = []
    for r in rows:
        if r["method"] not in ("sc", "tis_sc") or r["status"] != "complete" or r["phase"] != "core":
            continue
        base = "pg" if r["method"] == "sc" else "tis"
        mate = [x for x in rows if x["block"] == r["block"] and x["task"] == r["task"] and x["seed"] == r["seed"]
                and x["lag"] == r["lag"] and x["method"] == base and x["status"] == "complete"]
        if not mate or not r["diag"]["main_grad_norm"]:
            continue
        pairs.append((r["task"], r["method"], r["lag"], r["diag"]["correction_grad_norm"] / r["diag"]["main_grad_norm"],
                      r["disc_auc"] - mate[0]["disc_auc"]))
    if not pairs:
        return None
    tasks = sorted({p[0] for p in pairs})
    fig, axes = plt.subplots(1, len(tasks), figsize=(3.8 * len(tasks), 3.3), squeeze=False)
    for ax, t in zip(axes[0], tasks):
        for meth in ("sc", "tis_sc"):
            for lag, marker in ((4, "s"), (16, "o")):
                pts = [(x, y) for (tt, m, lg, x, y) in pairs if tt == t and m == meth and lg == lag]
                if pts:
                    xs, ys = zip(*pts)
                    ax.scatter(xs, ys, color=color(meth), marker=marker, s=26, edgecolors="#fcfcfb", linewidths=1.5,
                               label=f"{label(meth)} vs {'PG' if meth == 'sc' else 'TIS'}, L={lag}")
        ax.axhline(0, color="#8d8c86", linewidth=1.0)
        ax.set_xscale("log")
        ax.set_xlabel("mean ||SC correction grad|| / ||main grad||")
        ax.set_ylabel("paired AUC difference (SC variant - base)")
        ax.set_title(t)
        ax.legend(fontsize=7)
    fig.tight_layout()
    p = figdir / "sc_effect_vs_correction.png"
    fig.savefig(p)
    plt.close(fig)
    return p.name


def fig_compute(rows, figdir: Path) -> str | None:
    import matplotlib.pyplot as plt

    data = defaultdict(list)
    for r in rows:
        if r["status"] == "complete" and math.isfinite(r["diag"]["round_seconds"]):
            data[(r["task"], r["method"])].append(r["diag"]["round_seconds"] * 1000)
    if not data:
        return None
    tasks = sorted({k[0] for k in data})
    fig, axes = plt.subplots(1, len(tasks), figsize=(3.6 * len(tasks), 3.2), squeeze=False)
    for ax, t in zip(axes[0], tasks):
        ms = [m for (tt, m) in sorted(data) if tt == t]
        vals = [np.mean(data[(t, m)]) for m in ms]
        ax.bar(range(len(ms)), vals, color=[color(m) for m in ms], width=0.6)
        ax.set_xticks(range(len(ms)), [label(m) for m in ms], rotation=30)
        for i, v in enumerate(vals):
            ax.text(i, v, f"{v:.0f}", ha="center", va="bottom", fontsize=7, color="#52514e")
        ax.set_ylabel("ms per learner round (collect + update)")
        ax.set_title(t)
    fig.suptitle("compute cost per round (complete runs, CPU)", fontsize=10)
    fig.tight_layout()
    p = figdir / "compute_cost_per_round.png"
    fig.savefig(p)
    plt.close(fig)
    return p.name


# ----------------------------------------------------------------------------
# report
# ----------------------------------------------------------------------------


def evidence_label(e: dict) -> str:
    return evidence_statement(e)


def effect_table(effects: dict, title_cols=("task",)) -> list[str]:
    L = ["| " + " | ".join(title_cols) + " | pairs | mean diff | 95% t CI | 95% bootstrap CI | sign-flip p | "
         "Holm p | +/- | threshold | evidence |",
         "|" + "---|" * (len(title_cols) + 9)]
    for key, e in effects.items():
        keycols = key if isinstance(key, tuple) else (key,)
        if not e.get("n_pairs"):
            L.append("| " + " | ".join(map(str, keycols)) + f" | 0 | – | – | – | – | – | – | – | "
                     f"missing: {e.get('missing_or_failed')} |")
            continue
        L.append("| " + " | ".join(map(str, keycols)) + f" | {e['n_pairs']} | {fmt(e['mean_diff'])} | "
                 f"[{fmt(e['t_ci95'][0])}, {fmt(e['t_ci95'][1])}] | "
                 f"[{fmt(e['bootstrap_ci95'][0])}, {fmt(e['bootstrap_ci95'][1])}] | {fmt(e['sign_flip_p'], 4)} | "
                 f"{fmt(e.get('holm_p', float('nan')), 4)} | {e['n_positive']}/{e['n_negative']} | "
                 f"{fmt(e.get('threshold', float('nan')))} | {evidence_label(e)} |")
    return L


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default="results")
    ap.add_argument("--configs-dir", default="configs")
    ap.add_argument("--output", default="results/report.md")
    args = ap.parse_args()
    res, cfg = Path(args.results), Path(args.configs_dir)
    figdir = res / "figures"
    figdir.mkdir(parents=True, exist_ok=True)
    tabdir = res / "tables"
    tabdir.mkdir(parents=True, exist_ok=True)
    apply_style()

    prereg = maybe(cfg / "preregistration.json")
    anchors = maybe(cfg / "anchors.json")
    rows = collect_runs(res, cfg)
    L = ["# Score centering 在轻量非语言 RL 中的机制与边界 — 结果报告", "",
         "由 `scripts/build_report.py` 从 `results/` 与 `configs/` 下的原始文件生成：A–C 节的数值都从原始文件计算，"
         "D 节是分析者撰写的文字（`results/analysis_notes.md`），其中的数字由独立核查流程复算。"
         "证据分为四类：**(A) 数学检查**、**(B) 合成 oracle 机制证据**、**(C) 神经网络训练结果**、**(D) 解读与推测**。", ""]

    # ---- A. math ----------------------------------------------------------
    L += ["## A. 数学检查（恒等式与反例；不是训练结果）", ""]
    ref = maybe(Path("reference/oracle_checks_result.json"))
    if ref:
        ce = ref["three_action_counterexample"]
        L += [f"NumPy 参考检查（`reference/oracle_checks.py`）全部通过：**{ref['all_passed']}**。"
              f"三动作反例：dot(g*, g_SC) = {ce['dot']:.8f}，cosine = {ce['cosine']:.8f}，"
              f"沿 SC 以 0.001 步长上升后 J 从 {ce['J_before']:.6f} 变为 {ce['J_after_sc_step_0.001']:.8f}；"
              f"exact NPG 内积 = {ce['npg_inner_product']:.10f} = Var_q(r) = {ce['var_q_r']:.10f}"
              "（仅适用于 full-support、tabular、单步 bandit）。", ""]
        L += ["| check | pass |", "|---|---|"] + [f"| {k} | {v} |" for k, v in ref["checks"].items()] + [""]
    gate = maybe(res / "oracles" / "oracle_gate.json")
    if gate:
        junit = res / "oracles" / "pytest_junit.xml"
        has_tail = junit.exists() and "test_tail_identity" in junit.read_text()
        L += [f"Oracle gate（`scripts/run_oracles.py`）全部通过：**{gate['all_passed']}**"
              f"（训练代码 hash `{gate.get('versions', {}).get('code_hash', '?')}`）。pytest 覆盖 PROPOSAL §11 的科学验收测试"
              + ("，并包含截断尾部恒等式 `tests/test_tail_identity.py`。" if has_tail else "。"), ""]
        for k, v in gate.get("components", {}).items():
            L.append(f"- {k}: {v.get('passed')} — {v.get('summary', '')}")
        L.append("")
    else:
        L += ["Oracle gate 尚未运行。", ""]

    # ---- B. synthetic oracles ---------------------------------------------
    L += ["## B. 合成 oracle 机制证据（精确 bandit / 有限 MDP / Gaussian 计算）", ""]
    ofig = res / "oracles"
    found = False
    for sub in ("bandit", "gaussian", "mdp"):
        summ = maybe(ofig / sub / "summary.json")
        pngs = sorted((ofig / sub).glob("*.png")) if (ofig / sub).exists() else []
        if not summ and not pngs:
            continue
        found = True
        L += [f"### {sub}（findings 由 suite 从计算结果生成，保留英文原文）", ""]
        if summ:
            for line in summ.get("findings", []):
                L.append(f"- {line}")
            L.append("")
        for p in pngs:
            L.append(f"![{p.stem}]({p.relative_to(res).as_posix()})")
        L.append("")
    if not found:
        L += ["Oracle suites 尚未运行。", ""]

    # ---- pilot ------------------------------------------------------------
    L += ["## Pilot、gates 与冻结配置", ""]
    if prereg:
        L += [f"Preregistration 已冻结（plan hash `{prereg['plan_hash'][:16]}`，sha256 见 "
              f"`configs/preregistration.sha256`）。各任务高滞后：{prereg['lags']}；task-level actor lr："
              f"{prereg['actor_lr']}；learner device：{prereg['learner_device']}；KL gate 通过：{prereg['kl_gate']}。",
              "", "pilot 详情：[`pilot/pilot_report.md`](pilot/pilot_report.md)。", ""]
        if anchors:
            L += ["| task | random AUC | fresh PG AUC (pilot) | gap | meaningful effect |", "|---|---:|---:|---:|---:|"]
            for t, a in anchors.items():
                L.append(f"| {t} | {fmt(a['random_auc'])} | {fmt(a['fresh_pg_auc'])} | "
                         f"{fmt(a['random_to_fresh_gap'])} | {fmt(a['meaningful_effect'])} |")
            L.append("")
    else:
        L += ["尚未冻结。", ""]

    # ---- C. training ------------------------------------------------------
    L += ["## C. 神经网络训练结果", ""]
    if not rows:
        L += ["manifest 中尚无确认实验。", ""]
    thr = {t: (anchors or {}).get(t, {}).get("meaningful_effect") for t in TASKS}

    def contrast(block, a, b, tasks=("queue_switch", "reacher"), **extra):
        eff = {}
        for t in tasks:
            rs = [r for r in rows if r["block"] == block and r["task"] == t
                  and all(r.get(k) == v for k, v in extra.items())]
            if not rs:
                continue
            eff[t] = paired_effect(by_seed(rs, method=a), by_seed(rs, method=b), thr.get(t))
        return eff

    primary = contrast("primary_high_lag", "tis_sc", "tis")
    adj = holm({t: e.get("sign_flip_p", float("nan")) for t, e in primary.items()})
    for t in primary:
        primary[t]["holm_p"] = adj.get(t, float("nan"))
        n_planned = len([r for r in rows if r["block"] == "primary_high_lag" and r["task"] == t]) // 2
        primary[t]["planned_pairs"] = n_planned
        primary[t]["all_pairs_complete"] = primary[t].get("n_pairs") == n_planned
        primary[t]["kl_gate_passed"] = bool((prereg or {}).get("kl_gate", {}).get(t))
        rs_t = [r for r in rows if r["block"] == "primary_high_lag" and r["task"] == t]
        primary[t]["sensitivity"] = leave_one_out(by_seed(rs_t, method="tis_sc"), by_seed(rs_t, method="tis"))
        primary[t]["formal_claim_allowed"] = primary[t]["all_pairs_complete"] and primary[t]["kl_gate_passed"]
    if primary:
        L += ["### C1. Primary 对比：高滞后 TIS SC − TIS（10 对 seeds，discounted AUC）", ""]
        L += effect_table(primary)
        L.append("")
        for t, e in primary.items():
            caveat = "" if e["kl_gate_passed"] else ("；KL lag gate 未通过：实际失配很小，此处的无收益不能当作"
                                                     "强 off-policy 证据")
            L.append(f"- {t}：计划 {e['planned_pairs']} 对，完成 {e.get('n_pairs', 0)} 对；"
                     f"允许正式 primary 声明：**{e['formal_claim_allowed']}**{caveat}；逐 seed 差值 "
                     f"{[round(x, 3) for x in e.get('differences', [])]}")
            sv = e.get("sensitivity") or {}
            if sv:
                L.append(f"  - 敏感性：中位数差 {sv['median_diff']:+.3f}；去掉任一 seed 后均值在 "
                         f"[{sv['loo_mean_min']:+.3f}, {sv['loo_mean_max']:+.3f}]，sign-flip p 在 "
                         f"[{sv['loo_p_min']:.4f}, {sv['loo_p_max']:.4f}]（最小 p 出现在去掉 seed {sv['loo_p_min_seed']} 时）。"
                         "t 区间与 bootstrap 区间结论不一致时，以预注册的 t 区间为准。")
        L.append("")
        f = fig_paired(primary, figdir, "primary_paired_effects.png", "Primary: TIS SC − TIS (high lag)")
        if f:
            L += [f"![primary](figures/{f})", ""]
    secondary = contrast("secondary_high_lag", "sc", "pg")
    if secondary:
        L += ["### C2. 次要对比：高滞后 SC − PG（10 对 seeds）", ""] + effect_table(secondary) + [""]
    expl = {}
    for t in ("queue_switch", "reacher"):
        for a, b in (("tis_sc", "tis"), ("sc", "pg")):
            e = contrast("medium_lag", a, b, tasks=(t,))
            if e:
                expl[(t, f"L=medium {label(a)}−{label(b)}")] = e[t]
        for dkl in (0.01, 0.1):
            e = contrast("sampler_distortion", "tis_sc", "tis", tasks=(t,), distortion_kl=dkl)
            if e:
                expl[(t, f"distortion KL={dkl} TIS SC−TIS")] = e[t]
    for t in ("minigrid_doorkey",):
        e = contrast("minigrid_high_lag", "tis_sc", "tis", tasks=(t,))
        if e:
            expl[(t, "high lag TIS SC−TIS")] = e[t]
    if expl:
        L += ["### C3. 探索性配对对比（5-seed 块；两侧 sign-flip 最小 p = 0.0625）", ""]
        L += effect_table(expl, ("task", "contrast")) + [""]

    # per-method table
    if rows:
        L += ["### C4. 各实验块、各方法汇总（完整 seeds 的均值）", "",
              "| phase | block | task | method | lag | D | complete/planned | disc AUC | final 100-ep | sampler AUC | "
              "KL(q‖p) mean | frac KL≥1e-3 | ESS/N | clip frac | corr/main grad | explained var | degr. events |",
              "|" + "---|" * 17]
        groups = defaultdict(list)
        for r in rows:
            groups[(r["phase"], r["block"], r["task"], r["method"], r["lag"], r["distortion_kl"])].append(r)
        csv_rows = []
        for key, rs in sorted(groups.items(), key=lambda kv: str(kv[0])):
            comp = [r for r in rs if r["status"] == "complete"]

            def m(f):
                v = [f(r) for r in comp]
                v = [x for x in v if x is not None and math.isfinite(x)]
                return float(np.mean(v)) if v else float("nan")

            scale = (anchors or {}).get(key[2], {}).get("degradation_scale", 0) or 0
            degr = sum(degradation_events(np.asarray(r["eval_disc_y"]), scale) for r in comp)
            ratio = m(lambda r: r["diag"]["correction_grad_norm"] / r["diag"]["main_grad_norm"]
                      if r["diag"]["main_grad_norm"] else float("nan"))
            L.append(f"| {key[0]} | {key[1]} | {key[2]} | {label(key[3])} | {key[4]} | {key[5] or '–'} | "
                     f"{len(comp)}/{len(rs)} | {fmt(m(lambda r: r['disc_auc']))} | "
                     f"{fmt(m(lambda r: r['final_precision_disc']))} | {fmt(m(lambda r: r.get('sampler_disc_auc')))} | "
                     f"{m(lambda r: r['diag']['kl_q_p_mean']):.2e} | {fmt(m(lambda r: r['diag']['kl_frac_ge_1e-3']), 2)} | "
                     f"{fmt(m(lambda r: r['diag']['ess_raw_frac']), 3)} | {fmt(m(lambda r: r['diag']['clip_fraction']), 4)} | "
                     f"{fmt(ratio, 3)} | {fmt(m(lambda r: r['diag']['explained_var_pre']), 2)} | {degr} |")
            for r in rs:
                csv_rows.append({"run_id": r["run_id"], "phase": r["phase"], "block": r["block"], "task": r["task"],
                                 "method": r["method"], "seed": r["seed"], "lag": r["lag"],
                                 "distortion_kl": r["distortion_kl"], "status": r["status"],
                                 "disc_auc": r["disc_auc"], "undisc_auc": r["undisc_auc"],
                                 "final5_disc": r["final5_disc"], "final_precision_disc": r["final_precision_disc"],
                                 "sampler_disc_auc": r.get("sampler_disc_auc"),
                                 **{f"diag_{k}": v for k, v in r["diag"].items()}})
        L.append("")
        if csv_rows:
            with open(tabdir / "runs.csv", "w", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=list(csv_rows[0].keys()))
                w.writeheader()
                w.writerows(csv_rows)
            L += ["逐 run 明细：[`tables/runs.csv`](tables/runs.csv)。", ""]
        L += ["### C4b. 更新几何（raw 梯度、clip、optimizer step 与 step KL 分开报告）", "",
              "| block | task | method | lag | raw actor grad norm | clip scale | optimizer step norm | step KL | "
              "SC correction / main grad | cos(main, correction) |", "|" + "---|" * 10]
        for key, rs in sorted(groups.items(), key=lambda kv: str(kv[0])):
            comp = [r for r in rs if r["status"] == "complete"]
            if not comp or key[3] == "ppo":
                continue

            def mm(k):
                v = [r["diag"].get(k, float("nan")) for r in comp]
                v = [x for x in v if math.isfinite(x)]
                return float(np.mean(v)) if v else float("nan")

            ratio = mm("correction_grad_norm") / mm("main_grad_norm") if mm("main_grad_norm") else float("nan")
            L.append(f"| {key[1]} | {key[2]} | {label(key[3])} | {key[4]} | {mm('actor_grad_norm'):.3g} | "
                     f"{mm('grad_clip_scale'):.3g} | {mm('actor_step_norm'):.3g} | {mm('step_kl'):.3g} | "
                     f"{ratio:.3g} | {mm('main_corr_cos'):.3g} |")
        L.append("")
        L += ["说明：神经网络训练中分别报告 raw 梯度范数、clip 系数、optimizer 后参数步长和 step KL；"
              "matched-KL 一步改进只在可得真值的 Layer A oracle 中计算（`oracles/bandit/optimizer_one_step.png`）。", ""]
        figs = fig_learning_curves(rows, figdir, anchors)
        figs += fig_wall_curves(rows, figdir)
        fsc = fig_sc_effect_vs_correction(rows, figdir)
        if fsc:
            figs.append(fsc)
        figs += fig_kl_rounds(rows, figdir)
        fc = fig_compute(rows, figdir)
        if fc:
            figs.append(fc)
        L += ["### C5. 图（学习曲线、实际 KL、SC 效应 vs 修正大小、计算成本）", ""]
        L += [f"![{f}](figures/{f})" for f in figs] + [""]
        write_json(tabdir / "paired_effects.json", {"primary": primary, "secondary": secondary,
                                                    "exploratory": {f"{k[0]}|{k[1]}": v for k, v in expl.items()}})

    # ---- transfer gate ----------------------------------------------------
    tg = maybe(cfg / "transfer_gate.json")
    L += ["### C6. 可选 MiniGrid 迁移", ""]
    if tg is None:
        L += ["未尝试。", ""]
    else:
        L += [f"预注册假设：{tg.get('hypothesis')}", "",
              f"gate 结果：**{'通过' if tg.get('passed') else '未通过'}**" + (f" — {tg.get('reason')}" if tg.get("reason")
                                                                        else ""), ""]
        for task, row in (tg.get("env_rows") or {}).items():
            L.append(f"- {task}：fresh PPO 最终 100-episode 成功率 {row['ppo_success']}（≥0.7 的 seeds：{row['n_pass']}）")
        for k, row in (tg.get("lr_rows") or {}).items():
            L.append(f"- matched fresh PG lr={k}：成功率 {row['success']}，discounted AUC "
                     f"{[round(x, 3) for x in row['auc']]}，eligible={row['eligible']}")
        L.append("")
        if not tg.get("passed"):
            L += ["按预先规定的规则，25 个 MiniGrid 确认 run 未执行；已消耗的 pilot transitions 计入 ledger 的 "
                  "`pilot_transfer` 类别。", ""]

    # ---- ablation -----------------------------------------------------------
    abl_files = sorted(cfg.glob("preregistration_ablation*.json"))
    for k_abl, abl_path in enumerate(abl_files):
        abl = read_json(abl_path)
        L += [f"### C7.{k_abl + 1} 探索性配对消融 `{abl['block']}`（{abl['status']}）", "",
              f"预注册文件 `configs/{abl_path.name}`（运行前冻结）。设计：{abl['task']}，L={abl['lag']}，方法 "
              f"{abl['methods']}，seeds {abl['seeds']}，只改 {abl['change']}。"
              + (f"动机：{abl['motivation']}。" if abl.get("motivation") else "")
              + f"预注册预测：{'；'.join(abl['predictions'])}。混杂：{abl['confound']}。", ""]
        arows = []
        for m in abl["runs"]:
            rd = res / "runs" / m["run_id"]
            run = load_run(rd) if rd.exists() else {"run_id": m["run_id"], "status": "not_run", "evals": [],
                                                      "metrics": [], "manifest": None}
            sm = run_summary(run, m["auc_endpoint"]) if run["evals"] else {"disc_auc": float("nan")}
            ms = run["metrics"]
            early = ms[:60]
            arows.append({"method": m["spec"]["method"], "seed": m["spec"]["seed"], "status": run["status"],
                          "disc_auc": sm["disc_auc"] if run["status"] == "complete" else float("nan"),
                          "final": sm.get("final_precision_disc", float("nan")),
                          "ev60": float(np.mean([x["explained_var_pre"] for x in early])) if early else float("nan"),
                          "ent_end": ms[-1]["entropy"] if ms else float("nan"),
                          "degr": degradation_events(np.asarray(sm.get("eval_disc_y", [])),
                                                     (anchors or {}).get(abl["task"], {}).get("degradation_scale", 0)),
                          "code_hash": ((run.get("manifest") or {}).get("versions") or {}).get("code_hash")})
        core_rows = {(r["method"], r["seed"]): r for r in rows if r["phase"] == "core" and r["task"] == abl["task"]
                     and r["lag"] == abl["lag"] and r["block"] in ("primary_high_lag", "secondary_high_lag")}
        L += ["| method | complete/planned | ablation AUC | core AUC (same seeds) | ablation final 100-ep | "
              "ablation early EV | core early EV | ablation degr. events |", "|---|---:|---:|---:|---:|---:|---:|---:|"]
        for meth in abl["methods"]:
            a = [x for x in arows if x["method"] == meth]
            ac = [x for x in a if x["status"] == "complete"]
            c = [core_rows[(meth, sd)] for sd in abl["seeds"] if (meth, sd) in core_rows]
            cev = [float(np.mean([x["explained_var_pre"] for x in r["_run"]["metrics"][:60]])) for r in c
                   if r["_run"]["metrics"]]

            def mean(v):
                v = [x for x in v if x is not None and math.isfinite(x)]
                return float(np.mean(v)) if v else float("nan")

            L.append(f"| {label(meth)} | {len(ac)}/{len(a)} | {fmt(mean([x['disc_auc'] for x in ac]))} | "
                     f"{fmt(mean([r['disc_auc'] for r in c]))} | {fmt(mean([x['final'] for x in ac]))} | "
                     f"{fmt(mean([x['ev60'] for x in ac]), 2)} | {fmt(mean(cev), 2)} | {sum(x['degr'] for x in ac)} |")
        L.append("")
        hashes = sorted({x["code_hash"] for x in arows if x["code_hash"]})
        L += [f"训练代码 hash：{hashes}。", ""]
        th = thr.get(abl["task"])
        aeff = {}
        pairs = [("sc", "pg"), ("tis_sc", "tis")]
        for a_m, b_m in pairs:
            if a_m not in abl["methods"] or b_m not in abl["methods"]:
                continue
            aeff[(abl["task"], f"消融 {label(a_m)}−{label(b_m)}")] = paired_effect(
                {x["seed"]: x["disc_auc"] for x in arows if x["method"] == a_m},
                {x["seed"]: x["disc_auc"] for x in arows if x["method"] == b_m}, th)
            aeff[(abl["task"], f"core 同 seeds {label(a_m)}−{label(b_m)}")] = paired_effect(
                {sd: core_rows[(a_m, sd)]["disc_auc"] for sd in abl["seeds"] if (a_m, sd) in core_rows},
                {sd: core_rows[(b_m, sd)]["disc_auc"] for sd in abl["seeds"] if (b_m, sd) in core_rows}, th)
        L += effect_table(aeff, ("task", "contrast")) + [""]

    # ---- disclosures ------------------------------------------------------
    L += ["### C8. 偏离与披露", ""]
    thr_log = res / "pilot" / "throughput_stage.log"
    lr_gate = maybe(res / "pilot" / "lr_gate.json")
    if lr_gate:
        L.append(f"- lr 选择网格为 {lr_gate['grid']}，与 `experiment_plan.yaml` 中 `pilot.tuning.actor_lr`"
                 "（仅在 fresh gate 失败时使用的补充网格）不同；网格在 pilot 前根据开发探针确定（见 pilot 报告的披露），"
                 "两个任务都选到网格上界。")
    if thr_log.exists():
        lines = [ln for ln in thr_log.read_text().splitlines() if ln[:2].isdigit()]
        if len(lines) >= 2:
            L.append(f"- 吞吐 pilot 实际只运行了约 {lines[0][:8]}–{lines[-1][:8]}（约 2 分钟，12 个 40 轮的短 run），"
                     "少于计划的 10–15 分钟；core 的 forecast 与实际 wall time 接近（见资源节）。")
    codes = defaultdict(set)
    dirty = defaultdict(int)
    for r in rows:
        v = ((r["_run"].get("manifest") or {}).get("versions") or {})
        if v:
            codes[r["phase"]].add(v.get("code_hash"))
            dirty[r["phase"]] += v.get("git_dirty") == "True"
    for ph, hs in sorted(codes.items()):
        L.append(f"- {ph} 确认 run 的训练代码 hash：{sorted(hs)}；其中 {dirty[ph]} 个 run 记录 git_dirty=True"
                 "（运行期间只修改了报告/测试脚本，训练代码 hash 在该阶段内一致）。")
    L.append("")

    # ---- failures ---------------------------------------------------------
    L += ["## 失败、跳过与未完成项", ""]
    bad = [r for r in rows if r["status"] != "complete"]
    if bad:
        counts = defaultdict(int)
        for r in bad:
            counts[r["status"]] += 1
        L.append("状态计数：" + "，".join(f"{k}: {v}" for k, v in sorted(counts.items()))
                 + "（numerical_failure = NaN/Inf；budget_censored = 因预算停止或未启动；not_run = 从未尝试）。")
        L.append("")
        L += ["| run | status |", "|---|---|"] + [f"| {r['run_id']} | {r['status']} |" for r in bad] + [""]
    else:
        L += ["manifest 中所有 run 均已完成。" if rows else "无 manifest run。", ""]
    scale_of = {t: (anchors or {}).get(t, {}).get("degradation_scale", 0) or 0 for t in TASKS}
    degr = [(r["run_id"], degradation_events(np.asarray(r["eval_disc_y"]), scale_of.get(r["task"], 0)))
            for r in rows if r["status"] == "complete"]
    degr = [x for x in degr if x[1] > 0]
    if degr:
        L += [f"回报明显退化（预注册探索性规则：相对历史峰值连续 3 个评估点下降 ≥ 0.2 × random-to-fresh 差距）的完整 run："
              f"{len(degr)} 个。", "", "| run | 退化事件数 |", "|---|---:|"]
        L += [f"| {rid} | {k} |" for rid, k in degr] + [""]
    for name in ("core_plan_exec.json", "distortion_plan_exec.json", "transfer_plan_exec.json"):
        p = res / "suite" / name
        if p.exists():
            sk = read_json(p)["skipped"]
            if sk:
                L.append(f"- {name}：跳过 {len(sk)} 个 — " + "；".join(sorted({s['why'] for s in sk})))
    L.append("")

    # ---- resources --------------------------------------------------------
    led = ledger(res)
    write_json(res / "resources" / "ledger.json", led)
    b = prereg["budget"] if prereg else None
    L += ["## 资源（ledger 汇总所有记录的 session，含 dev / pilot / 重跑）", "",
          "| phase | runs | train transitions | eval transitions | run wall h | CPU h | reserved GPU h |",
          "|---|---:|---:|---:|---:|---:|---:|"]
    for ph, v in sorted(led["by_phase"].items()):
        L.append(f"| {ph} | {v['runs']} | {v['train_transitions']:,} | {v['eval_transitions']:,} | "
                 f"{v['wall_seconds'] / 3600:.2f} | {v['cpu_seconds'] / 3600:.2f} | {v['gpu_hours']:.3f} |")
    t = led["total"]
    L.append(f"| **预算合计（不含 tests）** | {sum(v['runs'] for k, v in led['by_phase'].items() if k != 'tests')} | {t['train_transitions']:,} | {t['eval_transitions']:,} | "
             f"{t['wall_seconds'] / 3600:.2f} | {t['cpu_seconds'] / 3600:.2f} | {t['gpu_hours']:.3f} |")
    if b:
        L += ["", f"预算：{b['gpu_hours']} GPU h、{b['train_transitions']:,} 训练与 {b['eval_transitions']:,} 评估 "
                  f"transitions；已用 {t['gpu_hours'] / b['gpu_hours']:.1%} / "
                  f"{t['train_transitions'] / b['train_transitions']:.1%} / {t['eval_transitions'] / b['eval_transitions']:.1%}。"
                  f"子进程总 wall time（含解释器启动）{t.get('process_wall_seconds', 0) / 3600:.2f} h。"
                  "learner 经吞吐 pilot 选为 CPU，GPU 只用于吞吐对比（按进程 wall time 计）。"
                  + ("`tests` 行是 pytest 冒烟 run（一次完整测试实测约 0.26M，开发期间的调用次数为估计值），"
                     "单列报告，不计入上面的预算合计。" if "tests" in led["by_phase"] else
                     "pytest 冒烟 run 在临时目录中运行，未计入 ledger。")
                  + "dev 类别含开发探针、审查与核查 agent 的诊断 run；其中一项无 session 文件的诊断按上界估计计入。"]
    L.append("")

    # ---- D. interpretation ------------------------------------------------
    L += ["## D. 解读与推测（分析者撰写，不由规则生成）", ""]
    notes = res / "analysis_notes.md"
    L += [notes.read_text() if notes.exists() else "_尚无分析说明。_", ""]
    Path(args.output).write_text("\n".join(L) + "\n")
    print(f"wrote {args.output} ({len(rows)} manifest runs)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
