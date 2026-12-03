#!/usr/bin/env python
"""Build results/followup/report.md, resources.json, figures and tables from raw run files only.

Everything numeric is recomputed here from results/followup/runs/*/{eval,metrics}.jsonl, status.json,
manifest.json, the gate files in configs/followup/ and the FrozenLake DP summary.  An optional hand-written
interpretation (results/followup/analysis_notes.md) is appended verbatim after the generated sections.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402

from sc_rl.followup.analysis import holm, leave_one_out, load, paired, summarize, verdict_cn  # noqa: E402
from sc_rl.followup.config import CONFIGS, RESULTS, load_matrix  # noqa: E402
from sc_rl.followup.schedule import apply_budget_override, budget_state  # noqa: E402
from sc_rl.scheduler import ledger  # noqa: E402
from sc_rl.utils import read_json, read_jsonl, write_json  # noqa: E402

TASK_CN = {"lunar": "LunarLander-v3", "hopper": "Hopper-v5", "swimmer": "Swimmer-v5", "frozenlake": "FrozenLake-v1",
           "fetch": "FetchReach-v4"}
SUPP = CONFIGS / "supp"           # supplementary tasks (Swimmer, FetchReach), run at the user's request of 2026-11-02


def fmt(x, p=3):
    if x is None:
        return "—"
    if isinstance(x, (int, np.integer)):
        return str(int(x))
    if isinstance(x, float) and not math.isfinite(x):
        return "NaN"
    return f"{x:.{p}g}" if isinstance(x, float) else str(x)


def rj(name, d=CONFIGS):
    p = d / name
    return read_json(p) if p.exists() else None


def runs_index():
    out = {}
    rd = RESULTS / "runs"
    if rd.exists():
        for d in sorted(rd.iterdir()):
            if (d / "manifest.json").exists() or (d / "status.json").exists():
                r = load(d)
                out[d.name] = r
    return out


def spec(r):
    return (r["manifest"] or {}).get("run", {})


def select(runs, **kw):
    out = []
    for r in runs.values():
        s = spec(r)
        if all(s.get(k) == v or (k == "baseline" and s.get("overrides", {}).get("baseline") == v) for k, v in kw.items()):
            out.append(r)
    return out


def metric_series(r, key):
    p = Path(r["dir"]) / "metrics.jsonl"
    if not p.exists():
        return np.zeros(0), np.zeros(0)
    ms = read_jsonl(p)
    x = np.array([m["env_steps"] for m in ms if key in m and m[key] is not None], dtype=float)
    y = np.array([m[key] for m in ms if key in m and m[key] is not None], dtype=float)
    return x, y


def round_stats(rs, keys, full_age_only=True) -> dict:
    """Pooled per-round (median, q90, n) over runs; full-age rounds only (realized lag == requested lag)."""
    vals = defaultdict(list)
    for r in rs:
        lag = spec(r).get("lag")
        p = Path(r["dir"]) / "metrics.jsonl"
        if not p.exists():
            continue
        for m in read_jsonl(p):
            if full_age_only and m.get("realized_lag") != lag:
                continue
            for k in keys:
                v = m.get(k)
                if isinstance(v, (int, float)) and math.isfinite(float(v)):
                    vals[k].append(float(v))
    out = {k: (float(np.median(v)), float(np.quantile(v, 0.9)), len(v)) for k, v in vals.items()}
    if "tail_mass" in vals:
        out["tail_positive_frac"] = float(np.mean(np.array(vals["tail_mass"]) > 0))
    return out


def q2(x, i, p=3):
    return fmt(x[i], p) if x else "—"


# ----------------------------------------------------------------------------- figures


def plot_curves(runs_by_method: dict, title: str, path: Path, key="undisc_return", ylabel="undiscounted return"):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7, 4))
    colors = ["#1f77b4", "#d62728", "#2ca02c", "#9467bd", "#ff7f0e", "#8c564b"]
    for (m, rs), c in zip(sorted(runs_by_method.items()), colors):
        for i, r in enumerate(rs):
            from sc_rl.followup.analysis import curve

            x, y = curve(r["evals"], key)
            if len(x):
                ax.plot(x / 1e6, y, color=c, alpha=0.35, lw=0.8, label=m if i == 0 else None)
                if r["status"] != "complete":
                    ax.plot(x[-1:] / 1e6, y[-1:], "x", color=c)
    ax.set_xlabel("env steps (M)")
    ax.set_ylabel(ylabel)
    ax.set_title(title, fontsize=9)
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def plot_paired(effects: dict, path: Path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    keys = [k for k, e in effects.items() if e.get("n_pairs")]
    if not keys:
        return
    fig, ax = plt.subplots(figsize=(7, 0.6 + 0.5 * len(keys)))
    for i, k in enumerate(keys):
        e = effects[k]
        d = list(e["differences"].values())
        ax.scatter(d, [i] * len(d), s=14, color="#555", zorder=3)
        lo, hi = e["t_ci95"] if e["n_pairs"] > 1 else (e["mean"], e["mean"])
        ax.plot([lo, hi], [i, i], color="#d62728", lw=2)
        ax.plot([e["mean"]], [i], "D", color="#d62728")
        if "delta" in e:
            ax.plot([-e["delta"], e["delta"]], [i + 0.25, i + 0.25], color="#2ca02c", lw=1)
    ax.axvline(0, color="k", lw=0.6)
    ax.set_yticks(range(len(keys)))
    ax.set_yticklabels(keys, fontsize=7)
    ax.set_xlabel("paired AUC difference (SC - base); red: mean + 95% t CI; green: [-delta, delta]")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def plot_metric(runs_by_method: dict, key: str, title: str, path: Path, logy=False):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7, 3.6))
    colors = ["#1f77b4", "#d62728", "#2ca02c", "#9467bd"]
    for (m, rs), c in zip(sorted(runs_by_method.items()), colors):
        for i, r in enumerate(rs):
            x, y = metric_series(r, key)
            if len(x):
                ax.plot(x / 1e6, y, color=c, alpha=0.35, lw=0.7, label=m if i == 0 else None)
    if logy:
        ax.set_yscale("symlog", linthresh=1e-4)
    ax.set_xlabel("env steps (M)")
    ax.set_title(title, fontsize=9)
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


# ----------------------------------------------------------------------------- sections


def section_frozenlake(runs, M, figdir, tables) -> list[str]:
    L = ["## 3. FrozenLake：精确 DP 机制与 tabular 训练", ""]
    s = RESULTS / "oracle" / "frozenlake" / "frozenlake_oracle.json"
    if s.exists():
        S = read_json(s)
        L += ["**[数学/oracle]** 由 `gymnasium` FrozenLake-v1 的真实转移表（`env.unwrapped.P`）构造有限时域 DP（H=100，"
              f"γ=1）。J* = {fmt(S.get('J_star'), 4)}，均匀策略 J0 = {fmt(S.get('J0_uniform'), 4)}，fresh gate 阈值 "
              f"J0+0.5(J*−J0) = {fmt(S.get('gate_threshold'), 4)}。全部硬检查通过：{S.get('all_hard_checks_passed')}。", "",
              "| 硬检查 | 结果 |", "|---|---|"]
        for k, v in S.get("checks", {}).items():
            L.append(f"| {k} | {'通过' if v is True or (isinstance(v, dict) and v.get('pass')) else '**失败**'} |")
        L += ["", "关键数值（`identity_numbers`）：", "", "```",
              json.dumps(S.get("identity_numbers", {}), ensure_ascii=False, indent=1)[:2500], "```", "",
              "| 预测 | 结果 | 陈述 |", "|---|---|---|"]
        for k, v in S.get("predictions", {}).items():
            L.append(f"| {k} | {v.get('outcome')} | {str(v.get('claim', ''))[:220]} |")
        L += ["", "完整预测细节见 `results/followup/oracle/frozenlake/frozenlake_oracle.json`。V-trace actor probe 摘要：", "",
              "```", json.dumps(S.get("vtrace_summary", {}), ensure_ascii=False, indent=1)[:3000], "```", "",
              "![](../oracle/frozenlake/frozenlake_probe.png)", "![](../oracle/frozenlake/frozenlake_vtrace.png)", "",
              f"真实环境 MC 校验：最终 suite {fmt(S.get('mc_transitions'))} 个 transition（另有开发期约 0.41M），计入 FrozenLake 8M 块。", ""]
    g = rj("frozenlake_gate.json")
    if g:
        L += ["**[训练] fresh gate（seeds 10–12，lag 0）**：阈值 " + fmt(g["threshold"], 4), "",
              "| baseline | 最终精确成功率 (seed: value) | 通过数 | gate |", "|---|---|---|---|"]
        for b, v in g["baselines"].items():
            L.append(f"| {b} | " + ", ".join(f"{k}: {fmt(x, 3)}" for k, x in v["final_exact_success"].items())
                     + f" | {v['n_pass']}/3 | {'通过' if v['passed'] else '未通过'} |")
        L.append("")
    fl = [r for r in runs.values() if spec(r).get("task") == "frozenlake" and spec(r).get("block") in ("fl_fresh", "fl_stale")]
    if fl:
        if rj("addendum_user_unblock.json"):
            L += ["**[训练，探索性] fresh/stale 矩阵在 gate 未通过的情况下按用户指令（2026-11-02，addendum）运行**：配置不变、未调参；"
                  "learner 未通过预设的可学性门槛，结果只能在“学得很慢”的条件下解读。", ""]
        effects = {}
        for b in M["frozenlake"]["baselines"]:
            byk = defaultdict(dict)
            for r in fl:
                sp = spec(r)
                if sp["overrides"].get("baseline") != b:
                    continue
                sm = summarize(r)
                byk[(sp["block"], sp["method"])][sp["seed"]] = sm["undisc_auc"]
                tables.append({"task": "frozenlake", "baseline": b, "block": sp["block"], "method": sp["method"],
                               "seed": sp["seed"], "status": r["status"], "auc_exact_success": sm["undisc_auc"],
                               "final_exact_success": sm.get("final_exact_success", sm["final_return"])})
            e = paired(byk[("fl_stale", "tis_sc")], byk[("fl_stale", "tis")], None)
            effects[f"frozenlake/{b}/L16 tis_sc-tis"] = e
            ef = paired(byk[("fl_stale", "tis")], byk[("fl_fresh", "tis")], None)
            effects[f"frozenlake/{b}/stale tis - fresh"] = ef
        L += ["**[训练] 配对效应（exact success AUC，概率单位）**", "", "| 对比 | n | 均值 | 95% t CI | sign-flip p | +/− |",
              "|---|---|---|---|---|---|"]
        for k, e in effects.items():
            if e.get("n_pairs"):
                L.append(f"| {k} | {e['n_pairs']} | {fmt(e['mean'], 3)} | [{fmt(e['t_ci95'][0], 3)}, "
                         f"{fmt(e['t_ci95'][1], 3)}] | {fmt(e['sign_flip_p'], 3)} | {e['n_pos']}/{e['n_neg']} |")
        L.append("")
        for b in M["frozenlake"]["baselines"]:
            rs = defaultdict(list)
            for r in fl:
                sp = spec(r)
                if sp["overrides"].get("baseline") == b:
                    rs[f"{sp['block']}:{sp['method']}"].append(r)
            if rs:
                plot_curves(rs, f"FrozenLake {b}: exact success", figdir / f"frozenlake_{b}.png", ylabel="exact success")
                L.append(f"![](figures/frozenlake_{b}.png)")
        L.append("")
    return L


def section_pilots(runs, M) -> list[str]:
    L = ["## 4. Pilot、fresh gate 与压力选择", ""]
    t = RESULTS / "pilot" / "throughput.json"
    if t.exists():
        T = read_json(t)
        L += [f"**吞吐 pilot**（{fmt(T.get('pilot_wall_seconds', 0) / 60, 3)} 分钟 wall，CPU learners，load average "
              f"{fmt(T.get('load_average', [None])[0])}）", "",
              "| run | train steps/s | update s/round | mean batch | eval µs/transition | actor/critic params |",
              "|---|---|---|---|---|---|"]
        for k, v in T["rows"].items():
            L.append(f"| {k} | {v['train_steps_per_sec']:.0f} | {v['update_seconds_per_round']:.2f} | "
                     f"{v['mean_batch']:.0f} | {v['eval_seconds_per_transition'] * 1e6:.0f} | {v['actor_params']}/"
                     f"{v['critic_params']} |")
        L.append("")
    s = RESULTS / "pilot" / "lr_selection.json"
    if s.exists():
        S = read_json(s)
        L += ["**lr pilot（SC-off，seeds 0/1，undiscounted AUC）**：" + S["rule"], "",
              "| task/algo | lr: mean ± SE | 选择 |", "|---|---|---|"]
        for task, d in S["selection"].items():
            for algo, v in d.items():
                L.append(f"| {task}/{algo} | " + "; ".join(f"{lr}: {fmt(x['mean'], 4)} ± {fmt(x['se'], 3)}"
                                                         for lr, x in v["table"].items()) + f" | {v['chosen']} |")
        L.append("")
    g = rj("fresh_gate.json")
    if g:
        L += ["**fresh gate（seeds 100–102，正式长度，无 SC）**", "",
              "| task | J_random | PPO final | PPO 门槛 | matched 门槛 | TIS+GAE final | V-trace final | δ (AUC) |",
              "|---|---|---|---|---|---|---|---|"]
        for task, v in g["tasks"].items():
            a = v["algos"]
            L.append(f"| {task} | {fmt(v['J_random'], 4)} | " + ", ".join(fmt(x, 4) for x in v["ppo_final"].values())
                     + f" ({'通过' if v['ppo_passed'] else '未通过'}) | {v['ppo_abs_threshold']} | {fmt(v['matched_threshold'], 4)} | "
                     + ", ".join(fmt(x, 4) for x in a.get("tis_gae", {}).get("final", {}).values())
                     + f" ({'通过' if a.get('tis_gae', {}).get('passed') else '未通过'}) | "
                     + ", ".join(fmt(x, 4) for x in a.get("vtrace", {}).get("final", {}).values())
                     + f" ({'通过' if a.get('vtrace', {}).get('passed') else '未通过'}) | {fmt(v['delta_auc'], 3)} |")
        L.append("")
    sg = rj("stress_gate.json")
    if sg:
        L += ["**压力 pilot（SC-off TIS+GAE，seeds 0/1）**：post-startup full-age rounds 的 pooled median", "",
              "| task | lag | full-age updates | 已校准 | KL(q‖p) | tail mass | clip frac | ‖mean A m‖/‖main‖ | 无偏版本 | ESS(w)/N |",
              "|---|---|---|---|---|---|---|---|---|---|"]
        for task, v in sg["tasks"].items():
            for lag, r in sorted(v["rows"].items(), key=lambda kv: int(kv[0])):
                L.append(f"| {task} | {lag} | {r['full_age_updates_by_seed']} | {r['calibrated']} | "
                         f"{fmt(r['kl_q_p_median'], 3)} | {fmt(r['tail_mass_median'], 3)} | "
                         f"{fmt(r['clip_fraction_median'], 3)} | {fmt(r['rel_center_grad_median'], 3)} | "
                         f"{fmt(r.get('rel_center_grad_unbiased_median'), 3)} | {fmt(r['ess_weight_frac_median'], 3)} |")
            L.append(f"| {task} | **选择** {v['selected_lag']} | | | 窗口 {v['kl_window']} | 机制激活: "
                     f"{v['mechanism_active']} | | | | |")
        act = M["pilot"]["mechanism_activation"]
        L += ["", f"机制激活规则（冻结前写入）：median tail mass ≥ {act['min_tail_mass']} 且 median 无偏相对中心 ≥ "
                  f"{act['min_rel_correction']}；不满足则该任务 TIS 确认块由冻结诊断替代，报告为未激活。", ""]
        st_runs = [r for r in runs.values() if spec(r).get("block") == "pilot_stress"
                   and spec(r).get("method") == M["pilot"]["stress"]["method"]]
        if st_runs:
            L += ["**压力 pilot 逐轮分布**（full-age rounds，两个 seed 合并；tail>0 = 该轮 tail mass 严格为正的比例）", "",
                  "| task | lag | rounds | tail>0 | tail q50 / q90 | rel 中心 q50 / q90 | 无偏 rel 中心 q50 / q90 | KL q50 / q90 | clip scale q50 |",
                  "|---|---|---|---|---|---|---|---|---|"]
            keys = ("tail_mass", "rel_center_grad", "rel_center_grad_unbiased", "kl_q_p_mean", "grad_clip_scale")
            for task in sorted({spec(r)["task"] for r in st_runs}):
                for lag in sorted({spec(r)["lag"] for r in st_runs if spec(r)["task"] == task}):
                    x = round_stats([r for r in st_runs if spec(r)["task"] == task and spec(r)["lag"] == lag], keys)
                    if not x:
                        L.append(f"| {task} | {lag} | 0 | — | — | — | — | — | — |")
                        continue
                    t, c, u, k, g = (x.get(n) for n in keys)
                    L.append(f"| {task} | {lag} | {t[2]} | {fmt(x['tail_positive_frac'], 3)} | {q2(t, 0)} / {q2(t, 1)} | "
                             f"{q2(c, 0)} / {q2(c, 1)} | {q2(u, 0)} / {q2(u, 1)} | {q2(k, 0)} / {q2(k, 1)} | {q2(g, 0)} |")
            L.append("")
    trend = RESULTS / "diagnostics" / "activation_trend.json"
    if trend.exists():
        T = read_json(trend)
        L += ["**激活统计量在 pilot 内的时间趋势**（事后分析，非预注册，不改变上面的规则判定；选定 lag 的 full-age rounds 按时间三等分。"
              "pilot 只覆盖名义长度的前 20%）", "",
              "| task / lag / seed | 三等分 env steps | rounds | 无偏 rel 中心 q50 | ≥ 门槛的比例 | tail q50 | KL q50 |", "|---|---|---|---|---|---|---|"]
        for r in T["rows"]:
            for x in r["terciles"]:
                L.append(f"| {r['task']} / {r['lag']} / s{r['seed']} | {x['env_steps'][0]}–{x['env_steps'][1]} | {x['rounds']} | "
                         f"{fmt(x['rel_unbiased_q50'], 3)} | {fmt(x['frac_rel_ge_threshold'], 2)} | {fmt(x['tail_q50'], 3)} | "
                         f"{fmt(x['kl_q50'], 3)} |")
        L += ["", "同时满足两个门槛的轮次比例（full-age）：" + "，".join(
            f"{r['task']} L{r['lag']} s{r['seed']} {fmt(r['frac_rounds_passing_both'], 2)}（无偏统计量为负 {fmt(r['frac_rel_negative'], 2)}，K = {r['aux_k']}）"
            for r in T["rows"]) + "。", ""]
        hits = [w for w in T["window_rounds"] if w["rounds_in_window_passing_both"]]
        L += ["全部 lag 上，KL 落入窗口且同时过两个门槛的单轮（单轮统计量，噪声大，不是规则使用的合并中位数）：" + "；".join(
            f"{w['run']}：{w['rounds_in_window_passing_both']}/{w['rounds_kl_in_window']} 轮" for w in hits) + "。", ""]
    k = rj("gaussian_k_check.json")
    if k:
        L += ["**Gaussian center K 检查**：‖g_corr(K) − g_corr(K_ref)‖/‖g_corr(K_ref)‖ 中位数，门槛 "
              f"{k['rule']['ratio_threshold']}；全部 Gaussian SC runs 统一使用 K = {k['chosen_K_all_gaussian_sc']}。", ""]
        for task, v in k["tasks"].items():
            if v.get("k_rule_status") and v["k_rule_status"] != "satisfied":
                L.append(f"- **警告**：{task} 的 K 规则状态为 `{v['k_rule_status']}`；该任务 Gaussian SC 结果中的差异须先怀疑辅助样本"
                         "估计噪声（FOLLOWUP 11）。")
            if "median_ratio_by_K" in v:
                L.append(f"- {task}（lag {v['lag']}）：" + ", ".join(f"K={kk}: {fmt(x, 3)}" for kk, x in
                                                                  sorted(v["median_ratio_by_K"].items(), key=lambda kv: int(kv[0]))))
        L.append("")
    return L


def section_boundary(runs, figdir) -> list[str]:
    L = ["### 4b. 探索性 L=16 边界检查（非确认性）", ""]
    p = RESULTS / "pilot" / "boundary_check.json"
    if not p.exists():
        return L + ["（未运行。）", ""]
    B = read_json(p)
    dcl = B["declaration"]
    L += [f"[训练] 在 stress/K-check 结果之后、冻结与任何 SC 训练之前写入 matrix（`pilot.boundary_check`），预算从 reserve 划出。"
          f"{TASK_CN[dcl['task']]}，lag {dcl['lag']}（KL 远在预设窗口外），{dcl['method']} 与已有 SC-off stress run 配对"
          "（同 seed、同初始化/校准/rollout 流/评估 seeds）。2 个 seeds、pilot 长度，只作压力测试鲁棒性读取，不做显著性结论。", "",
          "| seed | SC-off AUC | SC-on AUC | 差 (on − off) | KL q50 off / on | tail q50 off / on | 无偏 rel 中心 q50 off / on | config 差异键 |",
          "|---|---|---|---|---|---|---|---|"]
    curves = defaultdict(list)
    for seed, r in sorted(B["rows"].items()):
        a, b = r["runs"][r["sc_off"]], r["runs"][r["sc_on"]]
        L.append(f"| {seed} | {fmt(a['auc'], 4)} | {fmt(b['auc'], 4)} | {fmt(r['auc_diff_sc_minus_off'], 3)} | "
                 f"{fmt(a.get('kl_q_p_mean'), 3)} / {fmt(b.get('kl_q_p_mean'), 3)} | {fmt(a.get('tail_mass'), 3)} / "
                 f"{fmt(b.get('tail_mass'), 3)} | {fmt(a.get('rel_center_grad_unbiased'), 3)} / "
                 f"{fmt(b.get('rel_center_grad_unbiased'), 3)} | {', '.join(r['config_keys_differing'])} |")
        for rid, m in ((r["sc_off"], "tis_gae (SC off)"), (r["sc_on"], "tis_gae_sc")):
            if rid in runs:
                curves[m].append(runs[rid])
    if curves:
        plot_curves(curves, "Hopper L16 boundary check (exploratory, 2 seeds)", figdir / "boundary_l16.png")
        L += ["", "![](figures/boundary_l16.png)"]
    L.append("")
    return L


def section_supp_gates(runs) -> list[str]:
    fg, sg = rj("fresh_gate.json", SUPP), rj("stress_gate.json", SUPP)
    if not (fg or sg):
        return []
    L = ["## 6b. 补充任务：Swimmer-v5 与 FetchReach-v4（用户 2026-11-02 要求运行）", "",
         "同一配方、同一规则与 seeds（`configs/followup/supp/experiment_matrix.yaml`，在任何补充 run 之前写入）："
         "lr pilot → fresh gate → 压力 pilot（同一 lag 候选、KL 窗口与校准规则）→ 冻结 → 配对。Gaussian K = 1024 沿用冻结的 K 规则结果；"
         "激活规则只报告、不阻断。Swimmer 原为 Hopper 的预设后备，这里作为第三个任务追加运行；FetchReach 为 proposal 的可选迁移，"
         "原生稀疏奖励（每步 −1/0）、到达目标不结束、H = 50、不用 HER。", ""]
    lr = read_json(RESULTS / "pilot" / "lr_selection.json")["selection"] if (RESULTS / "pilot" / "lr_selection.json").exists() else {}
    for task in ("swimmer", "fetch"):
        if task in lr:
            L.append(f"- lr pilot {TASK_CN[task]}：" + "；".join(
                f"{algo}: " + ", ".join(f"{k}: {fmt(v['mean'], 4)}±{fmt(v['se'], 3)}" for k, v in x["table"].items())
                + f" → {x['chosen']:g}" for algo, x in lr[task].items()))
    if fg:
        L += ["", "| task | 规则 | PPO 最终（seed: 值） | PPO 通过 | 匹配 learner 门槛 | tis_gae | vtrace | δ |", "|---|---|---|---|---|---|---|---|"]
        for task, v in fg["tasks"].items():
            rule = f"成功率 ≥ {v['success_threshold']}" if v.get("rule") == "success_rate" else f"PPO ≥ {fmt(v['ppo_abs_threshold'], 3)}"
            ppo = v.get("ppo_success_final") or v["ppo_final"]
            cell = lambda a: (", ".join(f"{k}: {fmt(x, 3)}" for k, x in (v["algos"][a].get("success_final") or v["algos"][a]["final"]).items())  # noqa: E731
                              + f"（{'通过' if v['algos'][a]['passed'] else '未通过'}）") if a in v["algos"] else "—"
            L.append(f"| {TASK_CN[task]} | {rule} | " + ", ".join(f"{k}: {fmt(x, 3)}" for k, x in ppo.items())
                     + f" | {v['ppo_passed']} | {fmt(v['matched_threshold'], 3)} | {cell('tis_gae')} | {cell('vtrace')} | {fmt(v['delta_auc'], 3)} |")
        rv = RESULTS / "diagnostics" / "swimmer_fresh_gate_review.json"
        if rv.exists():
            R = read_json(rv)
            L += ["", "**Swimmer gate 复查**（`results/followup/diagnostics/swimmer_fresh_gate_review.json`）：", ""] + [
                f"- {x}" for x in R["findings_cn"]] + [f"- 决定：{R['decision_cn']}"]
    if sg:
        L += ["", "| task | lag | full-age updates | 已校准 | KL(q‖p) | tail mass | 无偏 rel 中心 |", "|---|---|---|---|---|---|---|"]
        for task, v in sg["tasks"].items():
            for lag, r in sorted(v["rows"].items(), key=lambda kv: int(kv[0])):
                L.append(f"| {TASK_CN[task]} | {lag} | {r['full_age_updates_by_seed']} | {r['calibrated']} | {fmt(r['kl_q_p_median'], 3)} | "
                         f"{fmt(r['tail_mass_median'], 3)} | {fmt(r.get('rel_center_grad_unbiased_median'), 3)} |")
            L.append(f"| {TASK_CN[task]} | **选择** {v['selected_lag']} | | | 窗口 {v['kl_window']} | 机制激活（只报告）: {v['mechanism_active']} | |")
    L.append("")
    return L


def frozen_table(D: dict) -> list[str]:
    L = ["| run / checkpoint | 实际 lag (full age) | 恒等式最大误差 | ‖mean A m‖ | ‖mean A m‖/‖g_base‖ | mean ‖A m‖ | "
         "cos(base, SC) | 一步 KL base / SC | KL(base 步 ‖ SC 步) |", "|---|---|---|---|---|---|---|---|---|"]
    for r in D.get("rows", []):
        L.append(f"| {r['run_dir'].split('/')[-1]} / {r['name']} | {r['realized_lag']} ({r.get('full_age', '—')}) | "
                 f"{fmt(r['identity_max_abs_err'], 2)} | {fmt(r['norm_mean_A_m'], 3)} | {fmt(r.get('rel_norm_mean_A_m'), 3)} | "
                 f"{fmt(r['mean_norm_A_m'], 3)} | {fmt(r['cos_base_sc'], 6)} | {fmt(r.get('base_step_kl'), 3)} / "
                 f"{fmt(r.get('sc_step_kl'), 3)} | {fmt(r.get('step_kl_base_vs_sc'), 3)} |")
    return L


CONF_BLOCKS = ("main", "vtrace_sc", "supp_main", "supp_fetch", "supp_vtrace")


def section_confirm(runs, M, figdir, tables, block, contrast, title, primary: bool, gate_dir=CONFIGS,
                    note=None) -> tuple[list[str], dict]:
    L = [title, ""] + ([note, ""] if note else [])
    fg = rj("fresh_gate.json", gate_dir) or {"tasks": {}}
    pre = rj("preregistration.json", gate_dir) or rj("preregistration_supp.json", gate_dir) or {}
    effects, pvals = {}, {}
    tasks = sorted({spec(r).get("task") for r in runs.values() if spec(r).get("block") == block})
    if not tasks:
        bl = {k: v for k, v in (pre.get("blocked_blocks") or {}).items() if k.startswith(f"{block}/")}
        if bl:
            why = " ".join(bl.values())
            if "fresh gate" in why:
                detail = ("原因是匹配 learner 未通过 fresh gate（门槛未改）；按 proposal 检查了 targets、bootstrap、动作概率、normalizer 与 "
                          "critic 校准，未发现可做定向修复的具体缺陷（`results/followup/diagnostics/swimmer_fresh_gate_review.json`），"
                          "因此未修复、未放行。这个任务上没有 SC 训练证据。")
            elif "KL window" in why:
                detail = ("原因是没有已校准的 lag 落在预注册 KL 窗口内（见 6b 压力表；窗口与 lag 候选未改）。"
                          "压力 checkpoints 的 SC-off 冻结诊断见第 7 节。这个任务上没有 SC 训练证据。")
            else:
                detail = ("对应机制证据见第 4 节逐轮分布、4b 边界检查与第 7 节冻结诊断。规则的依据只覆盖名义长度的前 20%（pilot），"
                          "全长未检验。")
            L += ["**确认块未运行**：冻结时按预先规定的规则阻断（不是失败 run，也不是事后放弃）。" + detail, ""] + [
                f"- {k}: {v}" for k, v in bl.items()] + [""]
        else:
            L += ["（未运行；见第 9 节失败/未执行清单。）", ""]
        return L, effects
    for task in tasks:
        rs = [r for r in runs.values() if spec(r).get("block") == block and spec(r).get("task") == task]
        by = defaultdict(dict)
        sums = defaultdict(dict)
        for r in rs:
            sp = spec(r)
            sm = summarize(r)
            sums[sp["method"]][sp["seed"]] = sm
            tables.append({"task": task, "block": block, "method": sp["method"], "seed": sp["seed"], "lag": sp["lag"],
                           "status": r["status"], **{k: sm[k] for k in ("undisc_auc", "disc_auc", "final_return",
                                                                        "return_at_10pct", "return_at_50pct",
                                                                        "det_final_return")}})
        delta = fg["tasks"].get(task, {}).get("delta_auc")
        a, b = contrast
        out = {}
        for metric in ("undisc_auc", "disc_auc", "final_return", "return_at_10pct", "return_at_50pct", "det_final_return"):
            ea = {s: v[metric] for s, v in sums[a].items()}
            eb = {s: v[metric] for s, v in sums[b].items()}
            out[metric] = paired(ea, eb, delta if metric == "undisc_auc" else None)
        effects[task] = out
        pvals[task] = out["undisc_auc"].get("sign_flip_p", float("nan"))
        lag = rs[0]["manifest"]["run"]["lag"] if rs and rs[0]["manifest"] else None
        e = out["undisc_auc"]
        fails = [f"{spec(r)['method']}/s{spec(r)['seed']}: {r['status']}" for r in rs if r["status"] != "complete"]
        L += [f"### {TASK_CN[task]}（lag {lag}；{b} vs {a}）", ""]
        if e.get("n_pairs"):
            L += [f"- 主指标 undiscounted AUC 配对差 ({a} − {b})：均值 **{fmt(e['mean'], 4)}**，中位数 {fmt(e['median'], 4)}，"
                  f"95% paired-t CI [{fmt(e['t_ci95'][0], 4)}, {fmt(e['t_ci95'][1], 4)}]，bootstrap "
                  f"[{fmt(e['bootstrap_ci95'][0], 4)}, {fmt(e['bootstrap_ci95'][1], 4)}]，精确 sign-flip p = "
                  f"{fmt(e['sign_flip_p'], 3)}，正/负 {e['n_pos']}/{e['n_neg']}，n = {e['n_pairs']}。",
                  f"- 判读：{verdict_cn(e)}。"]
            loo = leave_one_out({s: v["undisc_auc"] for s, v in sums[a].items()},
                                {s: v["undisc_auc"] for s, v in sums[b].items()})
            if loo:
                L.append(f"- 留一 seed 敏感性：均值范围 [{fmt(loo['loo_mean_min'], 4)}, {fmt(loo['loo_mean_max'], 4)}]，"
                         f"p 范围 [{fmt(loo['loo_p_min'], 3)}, {fmt(loo['loo_p_max'], 3)}]。")
        succ = {m: {spec(r)["seed"]: fin["learner"]["success_rate"] for r in rs if spec(r)["method"] == m
                    for fin in [e for e in r["evals"] if e["tag"] == "final"][-1:] if "success_rate" in fin["learner"]}
                for m in (a, b)}
        if succ[a] and succ[b]:
            es = paired(succ[a], succ[b], None)
            out["final_success_rate"] = es
            L.append(f"- 最终成功率（100 个 final 评估 episode）配对差：均值 {fmt(es['mean'], 3)}，95% t CI "
                     f"[{fmt(es['t_ci95'][0], 3)}, {fmt(es['t_ci95'][1], 3)}]，sign-flip p = {fmt(es['sign_flip_p'], 3)}；"
                     f"{b} " + ", ".join(f"{k}: {fmt(v, 2)}" for k, v in sorted(succ[b].items())) + f"；{a} "
                     + ", ".join(f"{k}: {fmt(v, 2)}" for k, v in sorted(succ[a].items())) + "。")
        if fails:
            L.append(f"- 失败/未完成：{fails}（不补 seed、不外推，配对中剔除并列出）")
        L += ["", "| 指标 | n | 均值差 | 95% t CI | p |", "|---|---|---|---|---|"]
        for metric, ee in out.items():
            if ee.get("n_pairs"):
                L.append(f"| {metric} | {ee['n_pairs']} | {fmt(ee['mean'], 4)} | [{fmt(ee['t_ci95'][0], 4)}, "
                         f"{fmt(ee['t_ci95'][1], 4)}] | {fmt(ee['sign_flip_p'], 3)} |")
        L += ["", "| seed | " + " | ".join(f"{m} AUC" for m in (b, a)) + " | 差 |", "|---|---|---|---|"]
        for s in sorted(set(sums[a]) | set(sums[b])):
            xa, xb = sums[a].get(s, {}).get("undisc_auc", float("nan")), sums[b].get(s, {}).get("undisc_auc", float("nan"))
            L.append(f"| {s} | {fmt(xb, 4)} | {fmt(xa, 4)} | {fmt(xa - xb, 4)} |")
        L.append("")
        byk = defaultdict(list)
        for r in rs:
            byk[spec(r)["method"]].append(r)
        fn = f"{block}_{task}"
        plot_curves(byk, f"{TASK_CN[task]} {block} (all seeds, stochastic eval)", figdir / f"curves_{fn}.png")
        plot_metric(byk, "kl_q_p_mean", f"{TASK_CN[task]} {block}: realized KL(q||p)", figdir / f"kl_{fn}.png", logy=True)
        plot_metric(byk, "center_grad_norm", f"{TASK_CN[task]} {block}: ||mean A_used m_w|| (applied for SC)",
                    figdir / f"center_{fn}.png", logy=True)
        L += [f"![](figures/curves_{fn}.png)", f"![](figures/kl_{fn}.png)", f"![](figures/center_{fn}.png)", ""]
    if primary and len([p for p in pvals.values() if math.isfinite(p)]) >= 1:
        adj = holm(pvals)
        L += ["Holm 校正（两个主任务的精确 sign-flip p）：" + ", ".join(f"{t}: p={fmt(pvals[t], 3)} → {fmt(adj[t], 3)}"
                                                       for t in pvals), ""]
        for t in effects:
            effects[t]["holm_p"] = adj.get(t)
    return L, effects


def section_mechanism(runs, M) -> list[str]:
    L = ["## 7. 机制诊断（冻结 buffer 与在线量）", ""]
    conf = [r for r in runs.values() if spec(r).get("block") in CONF_BLOCKS]
    frozen_label = "V-trace 探索性块（fu.vtrace_sc.*）"
    for fname, title in (("frozen_buffer_pilot_stress.json", "压力 pilot checkpoints（SC-off TIS+GAE）"),
                         ("frozen_buffer.json", f"{frozen_label}的 checkpoints"),
                         ("frozen_buffer_main.json", "TIS 主块（addendum，fu.main.*）的 checkpoints"),
                         ("frozen_buffer_supp_main_supp_fetch_supp_vtrace.json", "补充任务（Swimmer / FetchReach）的 checkpoints"),
                         ("frozen_buffer_pilot_stress_swimmer_fetch.json",
                          "补充任务压力 pilot checkpoints（SC-off TIS+GAE，Swimmer / FetchReach；确认块被阻断，只有这一层证据）")):
        p = RESULTS / "diagnostics" / fname
        if not p.exists():
            continue
        D = read_json(p)
        L += [f"**[训练诊断] 冻结 buffer：{title}**。同一 p、q、数据与实际 A_used 上验证原始梯度恒等式 "
              "g_base − g_SC = mean_t(A_used m_w(s_t))（m_w 逐状态独立计算；Gaussian 中心用 "
              f"K = {D.get('diag_k', '≥256')} 个新辅助样本，两侧共用）；再从保存的 Adam 状态各走一步，记录参数步长、相对当前策略的 KL，"
              "以及两个一步后策略之间的 KL（= SC 在单次更新中改变了多少）。", ""] + frozen_table(D) + [""]
    if conf:
        L += [f"**[训练] 已冻结 runs 的在线机制量**（full-age rounds 合并；tail mass 按该方法自身的 cap："
              "TIS cap 2，V-trace ρ̄ = 1；SC-off 分支同样计算中心但不施加）", "",
              "| block / task / method | rounds | KL(q‖p) q50 | tail q50 | rel 中心 q50 / q90 | 无偏 rel 中心 q50 / q90 | clip scale q50 | ESS(w)/N q50 |",
              "|---|---|---|---|---|---|---|---|"]
        keys = ("kl_q_p_mean", "tail_mass", "rel_center_grad", "rel_center_grad_unbiased", "grad_clip_scale", "ess_weight_frac")
        for key in sorted({(spec(r)["block"], spec(r)["task"], spec(r)["method"]) for r in conf}):
            x = round_stats([r for r in conf if (spec(r)["block"], spec(r)["task"], spec(r)["method"]) == key], keys)
            if not x:
                continue
            k, t, c, u, g, e = (x.get(n) for n in keys)
            L.append(f"| {' / '.join(key)} | {k[2] if k else 0} | {q2(k, 0)} | {q2(t, 0)} | {q2(c, 0)} / {q2(c, 1)} | "
                     f"{q2(u, 0)} / {q2(u, 1)} | {q2(g, 0)} | {q2(e, 0)} |")
        L.append("")
    cap2 = RESULTS / "diagnostics" / "lunar_cap2_tail.json"
    if cap2.exists():
        C2 = defaultdict(dict)
        for x in read_json(cap2)["rows"]:
            C2[x["run"]][x["checkpoint"]] = x
        L += ["**[训练诊断] LunarLander：cap 2 的 tail mass E_q[(ρ − 2)₊]**（事后分析，非预注册，不消耗环境步）。在保存的 batch 与 checkpoint 上精确求和；"
              "同为 lag 16，但 V-trace 的策略轨迹不同，对 TIS 只是间接证据。TIS 只有 pilot 长度（前 20%），其 checkpoint 的百分比相对 pilot 长度。每格为 tail / KL(q‖p) / max ρ。", "",
              "| run | 10% | 50% | 90% |", "|---|---|---|---|"]
        for run, v in C2.items():
            L.append(f"| {run} | " + " | ".join(
                f"{fmt(v[n]['tail_cap2'], 3)} / {fmt(v[n]['kl_q_p'], 3)} / {fmt(v[n]['max_rho'], 3)}" for n in ("diag_010", "diag_050", "diag_090")) + " |")
        L.append("")
    stage = RESULTS / "diagnostics" / "stage_residuals.json"
    if stage.exists():
        S = read_json(stage)
        L += ["**按 episode 阶段分箱的条件残差**（t 按 H/10 分箱；每个 run 取跨过 10%/50%/90% nominal steps 的那一批，"
              "按样本数合并；A_used 的箱均值是 E_q[A_used | stage] 的单批经验近似，不是条件真值；— 为无样本）", "",
              "| block / task / method / 进度 | " + " | ".join(f"bin {i}" for i in range(10)) + " | 样本数（bin 0…9） |",
              "|---|" + "---|" * 11]
        for key, v in S.items():
            L.append(f"| {key} | " + " | ".join("—" if x is None else fmt(x, 3) for x in v["A_used"])
                     + f" | {'/'.join(str(c) for c in v['count'])} |")
        L.append("")
    for fname, title in (("hopper_clone_pilot_stress.json", "压力 pilot（SC-off TIS+GAE，选定 lag）"),
                         ("hopper_clone.json", "TIS 主块（addendum，fu.main.*）"),
                         ("hopper_clone_vtrace_sc.json", "V-trace 探索性块（A_used = r + γ v_{t+1} − V，物理单位，不归一化）")):
        clone = RESULTS / "diagnostics" / fname
        if not clone.exists():
            continue
        C = read_json(clone)
        L += [f"**[训练诊断] Hopper 模拟器克隆：{title}**。用 episode seed + 记录动作精确重放到 prefix 状态（重放观测误差列出），"
              f"再在该轮 behaviour snapshot q 下做 {C['n_cont']} 条独立 continuation，估计漂移因子 E_q[A_used | s]"
              + ("（V-trace：A_used 即未加权系数 r + γ v_{t+1} − V，v 由训练器的 batch_vtrace_targets 沿 continuation 计算，不归一化）"
                 if any(r.get("algo") == "vtrace" for r in C["rows"]) else "（A_used 用该批 μ_B、σ_B 归一化）")
              + "。MC 估计，带标准误，不称 oracle。", "",
              "| run / checkpoint | prefix t | E_q[A_used\\|s] ± SE | 该批实际 A_used | \\|E\\|/SE | 重放误差 |", "|---|---|---|---|---|---|"]
        for r in C["rows"]:
            for x in r["rows"]:
                z = abs(x["E_A_used"]) / x["E_A_used_se"] if x["E_A_used_se"] > 0 else float("inf")
                L.append(f"| {r['run_dir'].split('/')[-1]} / {r['name']} | {x['t']} | {fmt(x['E_A_used'], 3)} ± "
                         f"{fmt(x['E_A_used_se'], 2)} | {fmt(x.get('batch_A_used_at_prefix'), 3)} | {fmt(z, 3)} | "
                         f"{fmt(x.get('replay_obs_max_err'), 2)} |")
        allz = [abs(x["E_A_used"]) / x["E_A_used_se"] for r in C["rows"] for x in r["rows"] if x["E_A_used_se"] > 0]
        if allz:
            from scipy import stats
            m = len(allz)
            zc, tc = stats.norm.ppf(1 - 0.025 / m), stats.t.ppf(1 - 0.025 / m, C["n_cont"] - 1)
            L += ["", f"{sum(z > 2 for z in allz)}/{m} 个 prefix 的 \\|E_q[A_used\\|s]\\| > 2 SE；"
                      f"本诊断 {sum(r.get('env_steps', 0) for r in C['rows'])} 个 transitions，写入该文件时全部克隆会话累计 "
                      f"{C.get('used_transitions_all_clone_sessions', C.get('used_transitions'))} 个"
                      f"（累计上限 {C['cap']}；原上限 {M['budget'].get('original_caps', M['budget'])['diag_clone_transitions']}）；"
                      f"对 {m} 个 prefix 做 Bonferroni（双侧 0.05）：正态临界值 {zc:.2f} 下 {sum(z > zc for z in allz)}/{m}，"
                      f"t_{C['n_cont'] - 1} 临界值 {tc:.2f} 下 {sum(z > tc for z in allz)}/{m}。"]
        L.append("")
    return L


def section_resources(M) -> tuple[list[str], dict]:
    st = budget_state(M, RESULTS)
    oc, ov = M["budget"].get("original_caps", M["budget"]), M["budget"].get("override")
    led = ledger(RESULTS)
    old = ledger(ROOT / "results")
    res = {"followup": {"train_transitions": st["train_total"], "eval_diag_transitions": st["eval_total"],
                        "overshoot_transitions": st["overshoot_total"], "gpu_reserved_hours": st["gpu_hours"],
                        "wall_seconds_sessions": led["total"]["wall_seconds"],
                        "cpu_seconds_sessions": led["total"]["cpu_seconds"],
                        "process_wall_seconds": led["total"].get("process_wall_seconds"),
                        "by_block": st["blocks"], "extra_sessions": st["extra"], "caps": M["budget"]},
           "previous_phase": {"train_transitions": old["total"]["train_transitions"],
                              "eval_transitions": old["total"]["eval_transitions"],
                              "gpu_hours": old["total"]["gpu_hours"], "wall_seconds": old["total"]["wall_seconds"]}}
    L = ["## 8. 资源", "",
         f"- 本阶段训练 transitions：**{st['train_total'] / 1e6:.2f}M** / 原上限 {oc['train_transitions'] / 1e6:.0f}M"
         + (f"（用户 {ov['date']}“{ov['user_instruction']}”后上限提高到 {M['budget']['train_transitions'] / 1e6:.0f}M）" if ov else "")
         + f"（其中 batch overshoot {st['overshoot_total'] / 1e6:.3f}M）",
         f"- 评估 + 诊断 transitions：**{st['eval_total'] / 1e6:.2f}M** / 原上限 {oc['eval_transitions'] / 1e6:.0f}M"
         + (f"（提高到 {M['budget']['eval_transitions'] / 1e6:.0f}M）" if ov else ""),
         f"- reserved-device GPU hours：**{st['gpu_hours']:.3f}** / 144（全部 learner 在 CPU 上，未占用 GPU）",
         f"- 各 run session wall 合计 {led['total']['wall_seconds'] / 3600:.2f} h，CPU {led['total']['cpu_seconds'] / 3600:.2f} h，"
         f"executor 进程 wall 合计 {(led['total'].get('process_wall_seconds') or 0) / 3600:.2f} h（最多 2 个并发 job）",
         f"- 旧阶段（另计）：train {old['total']['train_transitions'] / 1e6:.2f}M，eval {old['total']['eval_transitions'] / 1e6:.2f}M，"
         f"GPU {old['total']['gpu_hours']:.3f} h", "", "| block | runs | train (M) | nominal-equiv (M) | overshoot (M) | eval (M) | wall (h) |",
         "|---|---|---|---|---|---|---|"]
    for b, u in sorted(st["blocks"].items()):
        L.append(f"| {b} | {u['runs']} | {u['train'] / 1e6:.3f} | {u['nominal_equiv'] / 1e6:.3f} | {u['overshoot'] / 1e6:.3f} | "
                 f"{u['eval'] / 1e6:.3f} | {u['wall_seconds'] / 3600:.2f} |")
    for b, u in sorted(st["extra"].items()):
        L.append(f"| {b} (非 run 会话) | — | {u['train'] / 1e6:.3f} | — | — | {u['eval'] / 1e6:.3f} | {u['wall_seconds'] / 3600:.2f} |")
    ef = RESULTS / "resources" / "extra_sessions.jsonl"
    est = [x for x in (read_jsonl(ef) if ef.exists() else []) if x.get("estimated")]
    if est:
        tr, ev = sum(int(x["train_transitions"]) for x in est), sum(int(x["eval_transitions"]) for x in est)
        L += ["", f"其中 {len(est)} 项为**估计值**（`extra_sessions.jsonl` 中 `estimated: true`：未计量的 pytest 调用与直接 env.step，"
                  f"以及一次开发期 smoke；pytest 调用保守按全量套件计）：train {tr / 1e6:.3f}M、eval {ev / 1e6:.3f}M，已计入上面的总量。"]
        res["followup"]["estimated_entries"] = {"n": len(est), "train_transitions": tr, "eval_transitions": ev}
    L.append("")
    return L, res


def section_failures(runs) -> list[str]:
    L = ["## 9. 失败与未执行清单", ""]
    bad = [(k, r["status"], r["status_full"].get("message", "")[:200]) for k, r in runs.items() if r["status"] != "complete"]
    if bad:
        L += ["| run | 状态 | 信息 |", "|---|---|---|"] + [f"| {k} | {s} | {m} |" for k, s, m in bad]
    else:
        L.append("全部已启动 run 均为 complete。")
    pre = rj("preregistration.json") or {}
    blocks = {spec(r).get("block") for r in runs.values()}
    tasks = {spec(r).get("task") for r in runs.values()}
    if pre.get("blocked_blocks"):
        ran = "main" in blocks
        L += ["", "冻结时按预先规则阻断的确认块" + ("（规则判定保留；之后按用户 2026-11-02 指令经 addendum 运行，见第 5 节）" if ran else "")
              + "：", ""] + [f"- {k}: {v}" for k, v in pre["blocked_blocks"].items()]
    sp = rj("preregistration_supp.json", SUPP) or {}
    if sp.get("blocked_blocks"):
        L += ["", "补充任务中按预先规则未运行的块：", ""] + [f"- {k}: {v}" for k, v in sp["blocked_blocks"].items()]
    other = []
    if not blocks & {"fl_fresh", "fl_stale"}:
        other.append("FrozenLake fresh/stale 训练矩阵：tabular fresh gate 未通过，按规则未运行")
    if "swimmer" not in tasks:
        other.append("Swimmer-v5：未运行")
    if "fetch" not in tasks:
        other.append("FetchReach-v4（可选）：未运行")
    if other:
        L += ["", "其他未执行项：", ""] + [f"- {x}" for x in other]
    L.append("")
    return L


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", default=str(RESULTS / "report.md"))
    args = ap.parse_args()
    M = apply_budget_override(load_matrix())
    figdir = RESULTS / "figures"
    figdir.mkdir(parents=True, exist_ok=True)
    runs = runs_index()
    tables: list[dict] = []
    L = ["# Score centering 后续验证：FrozenLake / LunarLander / Hopper（补充：Swimmer / FetchReach）", "",
         "本报告由 `scripts/followup/build_report.py` 从 `results/followup/runs/*/eval.jsonl` 等原始文件独立生成。"
         "证据层级：**[数学]** 精确恒等式/测试；**[oracle]** 精确 DP 或合成计算；**[训练]** 神经网络或 tabular 训练结果；"
         "**[推测]** 未经专门实验检验的解释。主指标为随机策略评估的原生未折扣回报 AUC（按实际评估步插值至 N，除以 N），"
         "折扣回报另列。", "",
         "## 1. 范围与偏离", "",
         "- 本阶段合同：`configs/followup/experiment_matrix.yaml`（由 FOLLOWUP_PROPOSAL.md 改写；CLAUDE_NEXT.md 提到的 "
         "EXPERIMENT_MATRIX.yaml 与 MATH_NOTES.md 未随任务提供）。审计：`results/followup/audit_before_followup.md`。",
         "- 冻结文件：`configs/followup/preregistration*.json`、`run_manifest*.json`（含 sha256）。",
         "- 2026-11-02 用户指令“没跑的跑完”“预算无所谓”之后的追加（均在相应 run 启动前冻结，原冻结文件未改）："
         "`configs/followup/addendum_user_unblock.json`（被激活规则阻断的 TIS 主块、gate 未过的 FrozenLake 矩阵）、"
         "`configs/followup/budget_override.json`（提高 transition 上限）、`configs/followup/supp/`（补充任务 Swimmer-v5 与 "
         "FetchReach-v4 的完整流程与冻结）。", ""]
    at = RESULTS / "audit_tests.json"
    if at.exists():
        A = read_json(at)
        L += ["## 2. 测试", ""] + [f"- {k}: `{v['summary']}`" for k, v in A.items() if k.endswith("_suite")] + [""]
    L += section_frozenlake(runs, M, figdir, tables)
    L += section_pilots(runs, M)
    L += section_boundary(runs, figdir)
    add = rj("addendum_user_unblock.json")
    note = None
    if add:
        note = ("**本块经 addendum 运行**（`configs/followup/addendum_user_unblock.json`，冻结于任何 run 之前）：预注册激活规则在两个任务上"
                "都判为未激活，该判定保留；用户 2026-11-02 指令“没跑的跑完”之后，按原冻结的 lag、seeds 200–209、配置、端点与分析计划运行。"
                "运行与否的决定是在看到 SC-off 机制趋势和 Hopper L16 边界检查之后做出的（不是选定 lag 上的 SC 结果），"
                "因此“确认性”带此限定。")
    sec, eff_main = section_confirm(runs, M, figdir, tables, "main", ("tis_gae_sc", "tis_gae"),
                                    "## 5. 主比较：TIS+GAE ± SC（10 对 seeds，确认性设计）", True, note=note)
    L += sec
    sec, eff_vt = section_confirm(runs, M, figdir, tables, "vtrace_sc", ("vtrace_sc", "vtrace"),
                                  "## 6. 次要比较：V-trace ± actor-only SC（5 对 seeds，探索性）", False)
    L += sec
    L += section_supp_gates(runs)
    eff_supp = {}
    for blk, con, title in (("supp_main", ("tis_gae_sc", "tis_gae"), "### 6c. 补充：Swimmer-v5 TIS+GAE ± SC（10 对 seeds，补充复制，不与主任务做 Holm）"),
                            ("supp_fetch", ("tis_gae_sc", "tis_gae"), "### 6d. 补充：FetchReach-v4 TIS+GAE ± SC（5 对 seeds，探索性）"),
                            ("supp_vtrace", ("vtrace_sc", "vtrace"), "### 6e. 补充：Swimmer-v5 V-trace ± actor-only SC（5 对 seeds，探索性）")):
        if any(spec(r).get("block") == blk for r in runs.values()) or (rj("preregistration_supp.json", SUPP) or {}).get("blocked_blocks"):
            sec, eff_supp[blk] = section_confirm(runs, M, figdir, tables, blk, con, title, False, gate_dir=SUPP)
            L += sec
    effs = {f"{t}/main undisc_auc": e["undisc_auc"] for t, e in eff_main.items()}
    effs.update({f"{t}/vtrace undisc_auc": e["undisc_auc"] for t, e in eff_vt.items()})
    for blk, ee in eff_supp.items():
        effs.update({f"{t}/{blk} undisc_auc": e["undisc_auc"] for t, e in ee.items()})
    plot_paired(effs, figdir / "paired_effects.png")
    if effs:
        L += ["![](figures/paired_effects.png)", ""]
    L += section_mechanism(runs, M)
    sec, res = section_resources(M)
    L += sec
    L += section_failures(runs)
    notes = RESULTS / "analysis_notes.md"
    if notes.exists():
        L += ["## 10. 解读与结论", "", notes.read_text()]
    Path(args.output).write_text("\n".join(L) + "\n")
    write_json(RESULTS / "resources.json", res)
    (RESULTS / "tables").mkdir(exist_ok=True)
    write_json(RESULTS / "tables" / "per_seed.json", tables)
    write_json(RESULTS / "tables" / "paired_effects.json", {"main": eff_main, "vtrace_sc": eff_vt, **eff_supp})
    print(f"wrote {args.output} ({len(runs)} runs)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
