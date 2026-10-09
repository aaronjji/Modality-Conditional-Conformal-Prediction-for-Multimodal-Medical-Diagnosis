# -*- coding: utf-8 -*-
"""
fig_09_ablation_strip.py -- three things a sceptic will ask, answered small.

Left: does it only work at alpha = 0.1? MC2 tracks the target wherever the
target is put; marginal CP stays pinned at 1.000 in the longer-trained regime.

Middle: what does the tau fallback do? Exactly what it is documented to do --
while tau is below the cell's size MC2 runs per-pattern; once tau exceeds it,
MC2 collapses onto marginal CP's numbers by construction. Nothing is hidden in
that switch.

Right: is the effect score-specific? Under LAC the advantage is large in both
regimes. Under APS it is regime-dependent and at 25 epochs it reverses. We
report that rather than scoping it away.

Reads the ablation summary CSVs. Runs no experiment.
"""
from __future__ import annotations
import os
import sys

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "results")
sys.path.insert(0, HERE)
import poster_style as ps  # noqa

RATE = 0.5


def panel_alpha(ax):
    d = pd.read_csv(os.path.join(RES, "alpha_sweep_ablation_summary.csv"))
    alphas = sorted(d["alpha"].unique())
    ax.plot(alphas, [1 - a for a in alphas], color=ps.INK2, linestyle=(0, (2, 3)),
            linewidth=2.2, zorder=3)
    ax.text(0.125, 0.876, "the moving target, 1 − α", fontsize=13,
            color=ps.INK2, rotation=-32, ha="center", va="top", zorder=4)

    for epochs, ls, marker in ((25, "-", "o"), (200, (0, (5, 3)), "s")):
        e = d[d["epochs"] == epochs].sort_values("alpha")
        ax.plot(e["alpha"], e["marginal_coverage_mean"], color=ps.ORANGE, linestyle=ls,
                marker=marker, markersize=9, linewidth=2.6, zorder=5,
                markeredgecolor=ps.SURFACE, markeredgewidth=1.6)
        ax.plot(e["alpha"], e["mc2_coverage_mean"], color=ps.BLUE, linestyle=ls,
                marker=marker, markersize=9, linewidth=2.6, zorder=5,
                markeredgecolor=ps.SURFACE, markeredgewidth=1.6)

    ax.text(0.105, 1.008, "marginal CP, 200 epochs — pinned at 1.000",
            fontsize=13, color=ps.ORANGE, ha="center", va="bottom", zorder=6)
    ax.set_xticks(alphas)
    ax.set_xlabel("target miscoverage  α")
    ax.set_ylabel("coverage, image-missing cell")
    ax.set_ylim(0.76, 1.055)
    ax.set_title("MC² tracks the target wherever it is set", loc="left",
                 fontsize=15.5, pad=12)


def panel_tau(ax):
    d = pd.read_csv(os.path.join(RES, "min_group_size_ablation_summary.csv"))
    n_cell = float(d["n_cal_tabonly_mean"].iloc[0])
    taus = sorted(d["min_group_size"].unique())
    x = np.arange(len(taus))

    ax.axvspan(x[taus.index(75)] - 0.5, x[-1] + 0.5, facecolor="#F1F1F1",
               edgecolor="none", zorder=0)
    for epochs, ls, marker in ((25, "-", "o"), (200, (0, (5, 3)), "s")):
        e = d[d["epochs"] == epochs].set_index("min_group_size").loc[taus]
        ax.plot(x, e["mc2_actionable_mean"], color=ps.BLUE, linestyle=ls, marker=marker,
                markersize=9, linewidth=2.6, zorder=5, markeredgecolor=ps.SURFACE,
                markeredgewidth=1.6)
        ax.plot(x, e["marginal_actionable_mean"], color=ps.ORANGE, linestyle=ls,
                linewidth=2.2, alpha=0.85, zorder=4)

    ax.axvline(x[taus.index(50)] - 0.5, color=ps.INK, linewidth=2.0,
               linestyle=(0, (1, 2)), zorder=6)
    ax.text(x[taus.index(50)] - 0.66, 0.335, f"the cell holds\nn ≈ {n_cell:.0f} points",
            fontsize=13, color=ps.INK, ha="right", va="top", linespacing=1.3, zorder=7)
    ax.text(x[-1] + 0.4, 0.335, "past it, MC² is\nmarginal CP,\nby construction",
            fontsize=13, color=ps.INK2, ha="right", va="top", linespacing=1.3, zorder=7)
    ax.set_xticks(x)
    ax.set_xticklabels([str(t) for t in taus])
    ax.set_xlim(-0.5, len(taus) - 0.5)
    ax.set_ylim(-0.02, 0.36)
    ax.set_xlabel("fallback threshold  τ  (minimum cell size)")
    ax.set_ylabel("actionable rate, image-missing cell")
    ax.set_title("The fallback collapses cleanly, and says so", loc="left",
                 fontsize=15.5, pad=12)


def panel_score(ax):
    arms = [("epoch25_lac", "LAC\n25 ep"), ("epoch200_lac", "LAC\n200 ep"),
            ("epoch25_aps", "APS\n25 ep"), ("epoch200_aps", "APS\n200 ep")]
    width = 0.36
    for mi, (method, color) in enumerate((("marginal", ps.ORANGE), ("mc2", ps.BLUE))):
        xs, vals, covs = [], [], []
        for c, (folder, _) in enumerate(arms):
            d = pd.read_csv(os.path.join(RES, folder, "coverage_sweep_summary.csv"))
            r = d[(d["rate"] == RATE) & (d["group"] == "tab_only")
                  & (d["method"] == method)].iloc[0]
            xs.append(c + (mi - 0.5) * width)
            vals.append(float(r["actionable_rate_mean"]))
            covs.append(float(r["coverage_mean"]))
        ax.bar(xs, vals, width * 0.92, color=color, edgecolor=ps.SURFACE,
               linewidth=1.8, zorder=3)
        for x, v, cov in zip(xs, vals, covs):
            ax.text(x, v + 0.008, f"{v:.2f}", ha="center", va="bottom", fontsize=13,
                    color=ps.INK, fontweight="semibold", zorder=5)

    ax.axvspan(1.5, 2.5, facecolor="#F4F4F4", edgecolor="none", zorder=0)
    ax.annotate("APS at 25 epochs is the one\narm where marginal CP wins.\n"
                "Reported, not scoped away.",
                xy=(1.82, 0.215), xytext=(2.15, 0.395), fontsize=13, color=ps.CRITICAL,
                ha="center", va="top", linespacing=1.35, zorder=6,
                arrowprops=dict(arrowstyle="-|>", color=ps.CRITICAL, linewidth=1.8,
                                shrinkB=6))
    ax.set_xticks(range(len(arms)))
    ax.set_xticklabels([lab for _, lab in arms], fontsize=14, linespacing=1.3)
    ax.tick_params(axis="x", length=0, pad=8, labelcolor=ps.INK)
    ax.set_ylim(0, 0.41)
    ax.set_ylabel("actionable rate, image-missing cell")
    ax.set_title("The gain is LAC-specific", loc="left", fontsize=15.5, pad=12)


def main():
    ps.apply(base=15)
    fig, axes = plt.subplots(1, 3, figsize=(18.0, 5.8))
    panel_alpha(axes[0])
    panel_tau(axes[1])
    panel_score(axes[2])
    for ax in axes:
        ax.grid(alpha=0.5)
        ax.set_axisbelow(True)

    handles = [
        Line2D([], [], color=ps.ORANGE, linewidth=3, marker="o", markersize=9,
               markeredgecolor=ps.SURFACE, label="Marginal split CP"),
        Line2D([], [], color=ps.BLUE, linewidth=3, marker="s", markersize=9,
               markeredgecolor=ps.SURFACE, label="MC² (ours)"),
        Line2D([], [], color=ps.INK2, linewidth=2.4, linestyle="-",
               label="25 epochs (early-stopped)"),
        Line2D([], [], color=ps.INK2, linewidth=2.4, linestyle=(0, (5, 3)),
               label="200 epochs (longer-trained)"),
    ]
    hx = ps.header_x(fig, axes[0])
    fig.legend(handles=handles, loc="upper right", bbox_to_anchor=(1.0, 1.155),
               ncol=2, fontsize=14, columnspacing=2.0, handlelength=2.4)
    fig.text(hx, 1.155, "Three questions a sceptic asks, answered on CBIS-DDSM",
             fontsize=21, fontweight="bold", color=ps.INK, va="top")
    fig.text(hx, 1.085, "Image-missing cell · 30 seeds · test-time image-missingness "
                           "0.5 · α = 0.1 outside the left panel",
             fontsize=13.5, color=ps.INK2, va="top")
    fig.subplots_adjust(wspace=0.26)
    ps.save(fig, "09_ablation_strip")


if __name__ == "__main__":
    main()
