"""Generate publication-grade vector figures from archived VoD and R2 diagnostic results."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results"
R2_EXP = ROOT / "results" / "round2"
OUT_DIR = ROOT / "outputs" / "reproduction" / "paper_figures_en"
OUT_DIR.mkdir(parents=True, exist_ok=False)


def load_data():
    csv_rows = {}
    with open(RESULTS / "vod_summary.csv", "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            csv_rows[(row["condition"], row["mode"])] = row

    paired = {}
    for cond in ("clean", "outlier01", "outlier05"):
        with open(RESULTS / f"{cond}_paired.json", "r", encoding="utf-8") as f:
            paired[cond] = json.load(f)["all"]

    pos_budget = json.loads((R2_EXP / "positive_budget_results.json").read_text(encoding="utf-8"))
    three_seed = {}
    with open(R2_EXP / "three_seed_paired.csv", "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            three_seed[(int(row["seed"]), row["mode"])] = row
    return csv_rows, paired, pos_budget, three_seed


def pick_cjk_font() -> str:
    candidates = [
        "Microsoft YaHei",
        "SimHei",
        "Noto Sans CJK SC",
        "Source Han Sans SC",
        "FandolHei",
        "DengXian",
        "STHeiti",
    ]
    available = {f.name for f in font_manager.fontManager.ttflist}
    for name in candidates:
        if name in available:
            return name
    return "DejaVu Sans"


def apply_style(is_zh: bool) -> None:
    plt.rcParams.update({
        "font.size": 8.0,
        "axes.titlesize": 8.4,
        "axes.labelsize": 8.0,
        "xtick.labelsize": 7.4,
        "ytick.labelsize": 7.4,
        "legend.fontsize": 7.3,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.7,
        "grid.linewidth": 0.45,
        "grid.color": "#d6dce2",
    })
    if is_zh:
        cjk = pick_cjk_font()
        plt.rcParams["font.family"] = [cjk, "DejaVu Sans"]
        plt.rcParams["axes.unicode_minus"] = False
    else:
        plt.rcParams["font.family"] = ["Times New Roman", "DejaVu Serif", "serif"]
        plt.rcParams["mathtext.fontset"] = "stix"


def make_vod_figure(lang: str, csv_rows, paired) -> None:
    is_zh = lang == "zh"
    apply_style(is_zh)

    conds = ["clean", "outlier01", "outlier05"]
    xs = [0, 1, 5]
    xlabels = ["0%", "1%", "5%"]

    series = [
        ("A_open", "Host" if not is_zh else "Host（无多普勒）", "#64748b", "--", "s"),
        ("C1_cl", "Clip-KF", "#d97706", "-.", "^"),
        ("C2_cl", "Huber IRLS", "#059669", "-", "D"),
        ("T3b_rad", "Radial", "#0284c7", "--", "o"),
        ("T3b_full", "Full", "#b91c1c", "-", "o"),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(7.16, 2.48))
    plt.subplots_adjust(left=0.068, right=0.988, bottom=0.19, top=0.78, wspace=0.29)

    handles = []
    labels = []

    for mode, label, color, ls, marker in series:
        rmse = [float(csv_rows[(c, mode)]["rmse"]) for c in conds]
        nll = [float(paired[c][mode]["nll"]) for c in conds]
        cov = [100.0 * float(csv_rows[(c, mode)]["coverage95"]) for c in conds]

        ms = 4.6 if mode == "T3b_full" else 3.8
        lw = 1.65 if mode == "T3b_full" else 1.25
        zo = 5 if mode == "T3b_full" else (4 if mode == "T3b_rad" else 3)

        h, = axes[0].plot(xs, rmse, color=color, linestyle=ls, marker=marker,
                            markersize=ms, linewidth=lw, zorder=zo, label=label)
        axes[1].plot(xs, nll, color=color, linestyle=ls, marker=marker,
                     markersize=ms, linewidth=lw, zorder=zo)
        axes[2].plot(xs, cov, color=color, linestyle=ls, marker=marker,
                     markersize=ms, linewidth=lw, zorder=zo)
        handles.append(h)
        labels.append(label)

    gauss_note = (
        "Unclipped Gaussian:\n3.46 / 9.66 / 15.10 m/s"
        if not is_zh else
        "未截断 Gaussian:\n3.46 / 9.66 / 15.10 m/s"
    )
    axes[0].text(
        0.04, 0.94, gauss_note,
        transform=axes[0].transAxes,
        va="top", ha="left",
        fontsize=6.4, color="#7f1d1d",
        bbox=dict(boxstyle="round,pad=0.24", facecolor="#fef2f2", edgecolor="#fecaca", linewidth=0.6),
    )

    axes[1].annotate(
        "Full: lowest NLL" if not is_zh else "Full: 三工况最低",
        xy=(1.0, float(paired["outlier01"]["T3b_full"]["nll"])),
        xytext=(1.75, 2.13),
        fontsize=6.3, color="#991b1b", fontweight="bold",
        ha="center", va="center",
        arrowprops=dict(arrowstyle="->", color="#991b1b", lw=0.7),
    )

    axes[2].axhline(95.0, color="#1f2937", linestyle=":", linewidth=1.0, zorder=1)
    axes[2].text(5.12, 94.3, "95%", va="top", ha="right", fontsize=6.6, color="#1f2937")

    if is_zh:
        titles = ["(a) 速度 RMSE（各自匹配）", "(b) 共同样本配对 NLL", "(c) 经验 95% 椭圆覆盖率"]
        ylabels = ["RMSE (m/s)", "NLL (nats/sample)", "覆盖率 (%)"]
        xlabel = "注入多普勒离群率"
    else:
        titles = ["(a) Velocity RMSE (own matches)", "(b) Common-sample paired NLL", "(c) Empirical 95% coverage"]
        ylabels = ["RMSE (m/s)", "NLL (nats/sample)", "Coverage (%)"]
        xlabel = "Injected Doppler outlier rate"

    ylims = [(0.66, 1.85), (2.06, 3.50), (74.0, 102.0)]
    for ax, title, ylabel, ylim in zip(axes, titles, ylabels, ylims):
        ax.set_title(title, pad=6, fontweight="bold")
        ax.set_ylabel(ylabel, labelpad=2.5)
        ax.set_xlabel(xlabel, labelpad=3)
        ax.set_xticks(xs)
        ax.set_xticklabels(xlabels)
        ax.set_xlim(-0.35, 5.35)
        ax.set_ylim(*ylim)
        ax.grid(True, linestyle="-", alpha=0.8)

    fig.legend(
        handles, labels,
        loc="upper center",
        bbox_to_anchor=(0.525, 0.99),
        ncol=5,
        frameon=False,
        handlelength=2.1,
        columnspacing=1.25,
    )

    out_pdf = OUT_DIR / f"fig_vod_results_{lang}.pdf"
    fig.savefig(out_pdf, format="pdf")
    plt.close(fig)
    print(f"Wrote {out_pdf} ({out_pdf.stat().st_size} bytes)")


def make_r2_diagnostics_figure(lang: str, pos_budget, three_seed) -> None:
    is_zh = lang == "zh"
    apply_style(is_zh)

    fig, axes = plt.subplots(1, 2, figsize=(7.16, 2.55))
    plt.subplots_adjust(left=0.072, right=0.985, bottom=0.19, top=0.80, wspace=0.25)

    # Panel (a): Positive-budget R > 0 valid cells along weak lateral axis (90 deg)
    pos_cells = [c for c in pos_budget if c["optimization"]["positive"]]
    pos_labels = [f"{int(c['D_deg'])}°, {int(c['clip_sigma'])}σ" for c in pos_cells]
    prior_vals = [1.5 for _ in pos_cells]
    bound_vals = [c["risk_bound"][1][1] for c in pos_cells]
    emp_vals = [c["empirical_mse"][1][1] for c in pos_cells]

    x_a = np.arange(len(pos_cells))
    w = 0.26
    lbl_prior = "Prior MSE" if not is_zh else "先验 MSE"
    lbl_bound = "Risk bound" if not is_zh else "理论风险上界"
    lbl_emp = "Empirical MSE" if not is_zh else "经验 MSE"

    b1 = axes[0].bar(x_a - w, prior_vals, w, color="#94a3b8", edgecolor="#475569", linewidth=0.5, label=lbl_prior)
    b2 = axes[0].bar(x_a, bound_vals, w, color="#0284c7", edgecolor="#0369a1", linewidth=0.5, label=lbl_bound)
    b3 = axes[0].bar(x_a + w, emp_vals, w, color="#b91c1c", edgecolor="#7f1d1d", linewidth=0.5, label=lbl_emp)

    for bars in (b2, b3):
        for rect in bars:
            h = rect.get_height()
            axes[0].text(
                rect.get_x() + rect.get_width() / 2, h + 0.028,
                f"{h:.2f}", ha="center", va="bottom", fontsize=5.8, color="#1e293b",
            )

    note_a = (
        "5/9 cells return $f_{\\mathrm{num}} = 0$\n(see Table VIII)"
        if not is_zh else
        "其余 5/9 组返回 $f_{\\mathrm{num}} = 0$\n（完整结果见表 VIII）"
    )
    axes[0].text(
        0.98, 0.045, note_a,
        transform=axes[0].transAxes,
        va="bottom", ha="right",
        fontsize=6.0, color="#334155",
        bbox=dict(boxstyle="round,pad=0.22", facecolor="#f8fafc", edgecolor="#cbd5e1", linewidth=0.55),
    )

    axes[0].set_title(
        "(a) Valid R > 0 single-step lateral MSE (90°)"
        if not is_zh else
        "(a) 合法正 R 单步横向 MSE（90°）",
        pad=6, fontweight="bold",
    )
    axes[0].set_ylabel("MSE ((m/s)²)" if not is_zh else "均方误差 ((m/s)²)", labelpad=2.5)
    axes[0].set_xlabel("Sector span D, clip zσ" if not is_zh else "扇角 D 与截断半宽 zσ", labelpad=3)
    axes[0].set_xticks(x_a)
    axes[0].set_xticklabels(pos_labels)
    axes[0].set_ylim(0.0, 1.88)
    axes[0].grid(True, axis="y", linestyle="-", alpha=0.8)
    axes[0].set_axisbelow(True)
    axes[0].legend(loc="upper center", bbox_to_anchor=(0.5, 1.015), ncol=3, frameon=False, fontsize=6.5, columnspacing=0.9, handletextpad=0.35)

    # Panel (b): Three-seed 5% VoD replicates (3-method common cohort N=1,952)
    seeds = [20261225, 20261226, 20261227]
    seed_labels = [str(s) for s in seeds]
    x_b = np.arange(len(seeds))
    modes = [
        ("T3b_full", "Full", "#b91c1c", "#7f1d1d"),
        ("T3b_rad", "Radial", "#0284c7", "#0369a1"),
        ("C2_cl", "Huber IRLS", "#059669", "#065f46"),
    ]
    for idx, (m_code, m_lbl, fc, ec) in enumerate(modes):
        vals = [float(three_seed[(s, m_code)]["rmse"]) for s in seeds]
        bars = axes[1].bar(x_b + (idx - 1) * w, vals, w, color=fc, edgecolor=ec, linewidth=0.5, label=m_lbl)
        for rect in bars:
            h = rect.get_height()
            axes[1].text(
                rect.get_x() + rect.get_width() / 2, h + 0.022,
                f"{h:.3f}", ha="center", va="bottom", fontsize=5.8, color="#1e293b",
            )

    axes[1].set_title(
        "(b) VoD 5% 3-seed replicates (N = 1,952)"
        if not is_zh else
        "(b) VoD 5% 三种子复现（N = 1,952）",
        pad=6, fontweight="bold",
    )
    axes[1].set_ylabel("Velocity RMSE (m/s)" if not is_zh else "速度 RMSE (m/s)", labelpad=2.5)
    axes[1].set_xlabel("Random seed (angle split + 5% impulses)" if not is_zh else "随机种子（拆分与 5% 脉冲同步）", labelpad=3)
    axes[1].set_xticks(x_b)
    axes[1].set_xticklabels(seed_labels)
    axes[1].set_ylim(0.55, 1.50)
    axes[1].grid(True, axis="y", linestyle="-", alpha=0.8)
    axes[1].set_axisbelow(True)
    axes[1].legend(loc="upper center", bbox_to_anchor=(0.5, 1.015), ncol=3, frameon=False, fontsize=6.5, columnspacing=1.0, handletextpad=0.35)

    out_pdf = OUT_DIR / f"fig_diagnostics_{lang}.pdf"
    fig.savefig(out_pdf, format="pdf")
    plt.close(fig)
    print(f"Wrote {out_pdf} ({out_pdf.stat().st_size} bytes)")


def main() -> None:
    csv_rows, paired, pos_budget, three_seed = load_data()
    make_vod_figure("en", csv_rows, paired)
    make_vod_figure("zh", csv_rows, paired)
    make_r2_diagnostics_figure("en", pos_budget, three_seed)
    make_r2_diagnostics_figure("zh", pos_budget, three_seed)


if __name__ == "__main__":
    main()
