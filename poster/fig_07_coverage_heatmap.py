# -*- coding: utf-8 -*-
"""
fig_07_coverage_heatmap.py -- every pattern, every run, one tile.

The paper spends a paragraph saying that the other two availability patterns
are fine and only the image-missing one misbehaves. A heatmap of signed
deviation from target says it at a glance: one row lights up under marginal
calibration, the whole MC2 block sits neutral.

Both ends of the scale are failures, for opposite reasons -- red is coverage
the guarantee does not have, blue is a set so wide it says nothing. Neutral is
the only good colour here.

Reads results/*/coverage_sweep_summary.csv at rate = 0.5. Runs no experiment.
"""
from __future__ import annotations
import os
import sys

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.patches import Rectangle

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "results")
sys.path.insert(0, HERE)
import poster_style as ps  # noqa

RATE, TARGET = 0.5, 0.90
RUNS = [("epoch25_lac", "CBIS-DDSM\n25 ep"), ("epoch200_lac", "CBIS-DDSM\n200 ep"),
        ("ol3i_epoch20_lac", "OL3I\n20 ep"), ("ol3i_epoch200_lac", "OL3I\n200 ep")]
GROUPS = [("both", "both modalities"), ("img_only", "image only"),
          ("tab_only", "tabular only\n(the scan is gone)")]
METHODS = [("marginal", "MARGINAL SPLIT CP"), ("mc2", "MC²  (ours)")]
VLIM = 0.18


def main():
    ps.apply(base=15)
    cmap = LinearSegmentedColormap.from_list(
        "dev", [ps.ORANGE, "#E0B5AB", "#FFFFFF", "#A9C0D6", ps.BLUE])
    norm = TwoSlopeNorm(vmin=-VLIM, vcenter=0.0, vmax=VLIM)

    cov = np.full((len(GROUPS), len(METHODS) * len(RUNS)), np.nan)
    for c, (folder, _) in enumerate(RUNS):
        d = pd.read_csv(os.path.join(RES, folder, "coverage_sweep_summary.csv"))
        d = d[d["rate"] == RATE]
        for mi, (method, _) in enumerate(METHODS):
            for r, (grp, _) in enumerate(GROUPS):
                row = d[(d["method"] == method) & (d["group"] == grp)]
                if len(row):
                    cov[r, mi * len(RUNS) + c] = float(row.iloc[0]["coverage_mean"])

    fig, ax = plt.subplots(figsize=(15.5, 5.6))
    ax.imshow(cov - TARGET, cmap=cmap, norm=norm, aspect="auto", zorder=2,
              extent=(-0.5, cov.shape[1] - 0.5, cov.shape[0] - 0.5, -0.5))

    for r in range(cov.shape[0]):
        for c in range(cov.shape[1]):
            v = cov[r, c]
            dev = v - TARGET
            strong = abs(dev) > 0.085
            ax.text(c, r - 0.10, f"{v:.3f}", ha="center", va="center", fontsize=16,
                    fontweight="bold" if strong else "normal",
                    color=ps.SURFACE if strong else ps.INK, zorder=4)
            ax.text(c, r + 0.21, f"{dev:+.3f}", ha="center", va="center", fontsize=12.5,
                    color="#F2E7E3" if strong else ps.INK2, zorder=4)
            ax.add_patch(Rectangle((c - 0.5, r - 0.5), 1, 1, facecolor="none",
                                   edgecolor=ps.SURFACE, linewidth=2.2, zorder=3))

    ax.axvline(len(RUNS) - 0.5, color=ps.INK, linewidth=4.0, zorder=5)
    for mi, (_, label) in enumerate(METHODS):
        ax.text(mi * len(RUNS) + (len(RUNS) - 1) / 2, -0.95, label, ha="center",
                va="center", fontsize=17, fontweight="bold",
                color=ps.ORANGE if mi == 0 else ps.BLUE)

    ax.set_xticks(range(cov.shape[1]))
    ax.set_xticklabels([lab for _ in METHODS for _, lab in RUNS], fontsize=14,
                       linespacing=1.35)
    ax.set_yticks(range(len(GROUPS)))
    ax.set_yticklabels([lab for _, lab in GROUPS], fontsize=15.5, linespacing=1.35)
    ax.tick_params(length=0, pad=10, labelcolor=ps.INK)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_ylim(len(GROUPS) - 0.5, -1.35)

    cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), ax=ax,
                      fraction=0.030, pad=0.015, ticks=[-0.15, -0.075, 0, 0.075, 0.15])
    cb.ax.set_yticklabels(["−0.15", "−0.075", "on target", "+0.075", "+0.15"],
                          fontsize=13)
    cb.outline.set_visible(False)
    cb.ax.tick_params(length=0, labelcolor=ps.INK2)
    cb.set_label("coverage − 0.90", fontsize=14, color=ps.INK2, labelpad=10)
    cb.ax.text(0.5, 1.045, "sets so wide\nthey say nothing", transform=cb.ax.transAxes,
               ha="center", va="bottom", fontsize=12.5, color=ps.BLUE, linespacing=1.3)
    cb.ax.text(0.5, -0.24, "coverage the guarantee\ndoes not have",
               transform=cb.ax.transAxes, ha="center", va="top", fontsize=12.5,
               color=ps.CRITICAL, linespacing=1.3)

    hx = ps.header_x(fig, ax)
    fig.text(hx, 1.155, "Only one row misbehaves — and only on the left",
             fontsize=23, fontweight="bold", color=ps.INK, va="top")
    fig.text(hx, 1.075, "Coverage per availability pattern · test-time image-missingness "
                           "0.5 · LAC, α = 0.1 · 30 seeds\nMarginal CP swings from +0.100 "
                           "(vacuous) to −0.172 (broken); every MC² cell is within 0.045 "
                           "of target",
             fontsize=14, color=ps.INK2, va="top", linespacing=1.45)
    ps.save(fig, "07_coverage_heatmap")


if __name__ == "__main__":
    main()
