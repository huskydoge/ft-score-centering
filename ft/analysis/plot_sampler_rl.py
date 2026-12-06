"""Figures and table for the report's sampler-side mismatch section (writings/main.tex, sec:probes).

Probe numbers are copied from outputs/fbt_rl/nanochat/mismatch/RESULTS.md (long prompts, 16
batches); RL numbers are read from the summary.json files that summarize_sampler_rl.py writes.
Style follows paper/figures.ipynb: LaTeX text, Okabe-Ito colours.

    python -m ft.analysis.plot_sampler_rl
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("pgf")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
FIGURES = ROOT / "paper" / "out"
RL = ROOT / "outputs" / "fbt_rl" / "nanochat"

W = 17.19 / 2.54  # \textwidth in inches
plt.rcParams.update({
    "pgf.texsystem": "pdflatex", "pgf.rcfonts": False, "text.usetex": False,
    "font.family": "serif",
    "pgf.preamble": r"\usepackage[T1]{fontenc}\usepackage{XCharter}\usepackage{amsmath}\usepackage{xcolor}",
    "font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9,
    "xtick.labelsize": 8.5, "ytick.labelsize": 8.5,
    "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "xtick.major.size": 2.5,
    "xtick.direction": "out", "ytick.left": False,
    "axes.titlelocation": "left", "axes.titlepad": 5,
})
# The team's colours for none, SC and TIS; SC+TIS a darker reddish purple that keeps 3:1 contrast.
C = {"none": "#777777", "SC": "#0072B2", "TIS": "#D55E00", "SC+TIS": "#B05A93", "on-policy": "#000000"}
GRID, RULE, MUTED = "#dddddd", "#9a9a9a", "#8a8a8a"

# (label, realistic, KL, SC gain, SE, TIS gain, SE): the settings the text discusses. The rest
# (temperature 1.2, per-tensor formats, a 4-bit cache, 8-bit fed-back state) show no SC gain.
PROBES = [
    ("Reuse, 2 epochs", True, "0.006", 0.53, 0.37, 0.39, 0.76),
    ("Reuse, 4 epochs", True, "0.042", 1.70, 0.35, 2.36, 0.61),
    ("Temperature 0.8", True, "0.001", -0.08, 0.12, 0.00, 0.13),
    ("Top-40 sampling", True, "0.000", 0.03, 0.03, -0.01, 0.02),
    ("8-bit weights", True, "0.002", 0.16, 0.18, 0.02, 0.14),
    ("+ activations, KV cache", False, "0.011", 0.00, 0.13, -0.26, 0.34),
    ("fp8 weights", False, "0.108", -0.04, 0.07, -0.40, 0.13),
    (r"Weight noise $0.002$", True, "0.003", 0.02, 0.05, -0.03, 0.11),
    (r"Weight noise $0.005$", False, "0.040", 0.19, 0.09, -0.08, 0.24),
]

# RL settings: (label, level, run prefix, batch directory, on-policy run name, KL shown in the table)
SETTINGS = [
    ("8-bit weights", "mild", "int8", "rl-sampler", "onpolicy-none", "0.002"),
    ("+ activations, KV cache", "strong", "w8a8kv8", "rl-sampler-strong", "onpolicy-none", "0.009"),
    (r"reuse, lr $2{\times}10^{-6}$", "mild", "reuse4", "rl-sampler", "onpolicy-none", "0.002"),
    (r"reuse, lr $5{\times}10^{-6}$", "strong", "reuse4-lr5e-6", "rl-sampler-strong", "onpolicy-lr5e-6-none", "0.007"),
]
CORRECTIONS = [("none", "none"), ("TIS", "tis"), ("SC", "sc"), ("SC+TIS", "sctis")]


def load_rl() -> dict:
    runs = {}
    for directory in ("rl-sampler", "rl-sampler-strong"):
        for name, seeds in json.loads((RL / directory / "summary.json").read_text()).items():
            runs[(directory, name)] = {int(s): row for s, row in seeds.items()}
    return runs


def accuracy(runs, directory, name) -> list[float]:
    key = (directory, name) if (directory, name) in runs else ("rl-sampler", name)
    return [runs[key][s]["sampled"] for s in (0, 1)]


def fig_probes():
    """Half-width: SC and TIS gains (+-2 SE) per setting in one panel, KL beside the labels."""
    fig = plt.figure(figsize=(W * 0.49, 2.05))
    left, bottom, top, right = 0.50, 0.19, 0.89, 0.98
    a = fig.add_axes([left, bottom, right - left, top - bottom])
    lab = fig.add_axes([0.0, bottom, left - 0.02, top - bottom])
    ys = [i for i in range(len(PROBES))]
    ytop, ybot = -0.6, len(PROBES) - 0.4
    for ax in (a, lab):
        ax.set_ylim(ybot, ytop)
    lab.set_xlim(0, 1); lab.axis("off")
    lab.set_title("Added mismatch", loc="left", pad=5, fontsize=8.5)
    lab.set_title("KL", loc="right", pad=5, fontsize=8.5)
    for y, r in zip(ys, PROBES):
        color = "black" if r[1] else MUTED
        lab.text(0.0, y, r[0] + ("" if r[1] else r"$^\dagger$"), ha="left", va="center", color=color, fontsize=8)
        lab.text(1.0, y, r[2], ha="right", va="center", color=color, fontsize=8)
    a.set_xlim(-1.3, 3.7); a.patch.set_alpha(0); a.set_yticks([])
    a.set_xticks([-1, 0, 1, 2, 3]); a.set_xticklabels(["$-1$", "0", "1", "2", "3"])
    a.set_xlabel("bias reduction", labelpad=2, fontsize=8.5)
    a.set_title(r"Gain: \textcolor[HTML]{0072B2}{SC} \enspace \textcolor[HTML]{D55E00}{TIS}", pad=5, fontsize=8.5)
    for x in (-1, 1, 2, 3):
        a.axvline(x, color=GRID, lw=0.6, zorder=0)
    a.axvline(0, color="#999999", lw=0.7, zorder=1)
    for y, r in zip(ys, PROBES):
        for dy, (value, se), col in ((-0.17, r[3:5], C["SC"]), (0.17, r[5:7], C["TIS"])):
            a.plot([value - 2 * se, value + 2 * se], [y + dy, y + dy], color=col, lw=0.9, zorder=2)
            a.plot([value], [y + dy], "o", ms=3.6, mfc=col if abs(value) >= 2 * se else "white",
                   mec=col, mew=0.9, zorder=3)
    fig.add_artist(Line2D([0.0, right], [top, top], color="black", lw=1.0))
    fig.savefig(FIGURES / "fig_sampler_probes.pdf")
    plt.close(fig)


def fig_rl(runs):
    panels = [
        ("Cost of the mismatch", "on-policy", lambda s: (s[4], s[2] + "-none")),
        ("SC vs.\\ none", "SC", lambda s: (s[2] + "-sc", s[2] + "-none")),
        ("SC+TIS vs.\\ TIS", "SC+TIS", lambda s: (s[2] + "-sctis", s[2] + "-tis")),
        ("TIS vs.\\ none", "TIS", lambda s: (s[2] + "-tis", s[2] + "-none")),
    ]
    # Typical gap between the two seeds of one configuration: the noise level of a single contrast.
    gaps = []
    for (directory, name), seeds in runs.items():
        if len(seeds) == 2:
            gaps.append(abs(seeds[0]["sampled"] - seeds[1]["sampled"]))
    noise = 100 * sum(gaps) / len(gaps)
    ys = [0.0, 1.0, 2.4, 3.4]
    ytop, ybot = -0.75, 4.05
    fig = plt.figure(figsize=(W, 1.7))
    left, bottom, top = 0.215, 0.235, 0.84
    widths, gap = [0.172, 0.172, 0.172, 0.172], 0.025
    axes, x0 = [], left
    for w in widths:
        axes.append(fig.add_axes([x0, bottom, w, top - bottom])); x0 += w + gap
    lab = fig.add_axes([0.0, bottom, left - 0.01, top - bottom])
    lab.set_xlim(0, 1); lab.set_ylim(ybot, ytop); lab.axis("off")
    lab.set_title("RL setting", loc="left", pad=5)
    for yr, s in zip(ys, SETTINGS):
        lab.text(0.0, yr, s[0], ha="left", va="center")
    for a, (title, key, pair) in zip(axes, panels):
        a.set_ylim(ybot, ytop); a.set_xlim(-12.5, 9); a.patch.set_alpha(0)
        a.set_xticks([-10, -5, 0, 5]); a.set_xticklabels(["$-10$", "$-5$", "0", "$+5$"]); a.set_yticks([])
        a.set_xlabel("points", labelpad=2); a.set_title(title, pad=5)
        a.axvspan(-noise, noise, color="#ececec", lw=0, zorder=0)
        for x in (-10, -5, 5):
            a.axvline(x, color=GRID, lw=0.6, zorder=0)
        a.axvline(0, color="#999999", lw=0.7, zorder=1)
        for yr, s in zip(ys, SETTINGS):
            treated, base = pair(s)
            hi, lo = accuracy(runs, s[3], treated), accuracy(runs, s[3], base)
            d = [100 * (h - l) for h, l in zip(hi, lo)]
            col = C[key]
            a.plot([min(d), max(d)], [yr, yr], color=col, lw=0.9, zorder=2)
            a.plot([d[0]], [yr], "o", ms=3.3, mfc=col, mec=col, mew=0.5, zorder=4, clip_on=False)
            a.plot([d[1]], [yr], "o", ms=6.2, mfc="white", mec=col, mew=1.0, zorder=3, clip_on=False)

    def yfig(s):
        return bottom + (top - bottom) * (ybot - s) / (ybot - ytop)
    xend = x0 - gap
    fig.add_artist(Line2D([0.0, xend], [top, top], color="black", lw=1.0))
    fig.add_artist(Line2D([0.0, xend], [yfig(1.7), yfig(1.7)], color=RULE, lw=0.5))
    kx, ky = 0.012, 0.075
    fig.add_artist(Line2D([kx], [ky + 0.02], marker="o", ms=3.3, mfc="#333333", mec="#333333", ls=""))
    fig.text(kx + 0.014, ky, "seed 0", va="baseline")
    fig.add_artist(Line2D([kx + 0.085], [ky + 0.02], marker="o", ms=6.2, mfc="white", mec="#333333", mew=1.0, ls=""))
    fig.text(kx + 0.101, ky, "seed 1", va="baseline")
    fig.savefig(FIGURES / "fig_sampler_rl.pdf")
    plt.close(fig)
    return noise


def table_rows(runs) -> str:
    """LaTeX body rows of the RL table: mean held-out accuracy over two seeds, in percent."""
    lines = []
    for label, key in [("On-policy", None)] + CORRECTIONS:
        cells = []
        for s in SETTINGS:
            name = s[4] if key is None else f"{s[2]}-{key}"
            cells.append(f"{100 * sum(accuracy(runs, s[3], name)) / 2:.1f}")
        lines.append(f"{label} & " + " & ".join(cells) + r" \\")
    return "\n".join(lines)


def main() -> None:
    runs = load_rl()
    fig_probes()
    noise = fig_rl(runs)
    print(f"seed gap (band half-width): {noise:.2f} points")
    print(table_rows(runs))


if __name__ == "__main__":
    main()
