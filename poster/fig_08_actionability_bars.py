# -*- coding: utf-8 -*-
"""
fig_08_actionability_bars.py -- actionability, with the coverage that bought it.

Fixing the predictor is the obvious alternative to fixing the guarantee, so the
imputation baseline (mean-impute the absent embedding, then one marginal
threshold) is shown beside the other two. It recovers less actionability than
MC2 and still carries no per-pattern guarantee.

Every bar is captioned with the coverage it was bought at, because an
actionability bar on its own is a trap: OL3I's marginal CP is the tallest bar
on the figure and its sets miss the truth 27% of the time.

Reads results/*/coverage_sweep_summary.csv at rate = 0.5, image-missing
subgroup. Runs no experiment.
"""
from __future__ import annotations
import os
import sys

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "results")
sys.path.insert(0, HERE)
import poster_style as ps  # noqa

RATE, TARGET = 0.5, 0.90
RUNS = [("epoch25_lac", "CBIS-DDSM\n25 epochs"), ("epoch200_lac", "CBIS-DDSM\n200 epochs"),
        ("ol3i_epoch20_lac", "OL3I\n20 epochs"), ("ol3i_epoch200_lac", "OL3I\n200 epochs")]
METHODS = [("marginal", ps.ORANGE, "Marginal split CP"),
           ("imputation_marginal", ps.AQUA, "Imputation + marginal CP"),
           ("mc2", ps.BLUE, "MC² (ours)")]


def main():
    ps.apply(base=16)
    fig, ax = plt.subplots(figsize=(14.5, 7.0))

    width = 0.26
    for mi, (method, color, label) in enumerate(METHODS):
        xs, vals, errs, covs = [], [], [], []
        for c, (folder, _) in enumerate(RUNS):
            d = pd.read_csv(os.path.join(RES, folder, "coverage_sweep_summary.csv"))
            row = d[(d["rate"] == RATE) & (d["group"] == "tab_only")
                    & (d["method"] == method)]
            if not len(row):
                continue
            r = row.iloc[0]
            xs.append(c + (mi - 1) * width)
            vals.append(float(r["actionable_rate_mean"]))
            errs.append(float(r["actionable_rate_std"]))
            covs.append(float(r["coverage_mean"]))

        ax.bar(xs, vals, width * 0.9, color=color, edgecolor=ps.SURFACE, linewidth=2.0,
               label=label, zorder=3)
        ax.errorbar(xs, vals, yerr=errs, fmt="none", ecolor=ps.INK2, elinewidth=1.8,
                    capsize=6, alpha=0.55, zorder=4)
        for x, v, cov in zip(xs, vals, covs):
            broken = cov < TARGET - 0.005
            ax.text(x, v + 0.055, f"{v:.3f}", ha="center", va="bottom", fontsize=14.5,
                    color=ps.INK, fontweight="semibold", zorder=5)
            ax.text(x, v + 0.018, f"cov {cov:.3f}" + ("  ×" if broken else ""),
                    ha="center", va="bottom", fontsize=12.5, zorder=5,
                    color=ps.CRITICAL if broken else ps.MUTED,
                    fontweight="bold" if broken else "normal")

    ax.annotate("the tallest bar on the figure —\n"
                "and its sets miss the truth 27% of the time",
                xy=(3 - width, 0.905), xytext=(1.95, 1.21), fontsize=14.5,
                color=ps.CRITICAL, fontweight="semibold", ha="center", va="top",
                linespacing=1.35, zorder=6,
                arrowprops=dict(arrowstyle="-|>", color=ps.CRITICAL, linewidth=2.0,
                                connectionstyle="arc3,rad=-0.22", shrinkB=10))
    ax.annotate("nothing at all:\nevery set keeps both labels",
                xy=(1 - width, 0.0), xytext=(0.14, 0.60), fontsize=14,
                color=ps.INK2, ha="left", va="bottom", linespacing=1.35, zorder=6,
                arrowprops=dict(arrowstyle="-|>", color=ps.INK2, linewidth=1.8,
                                connectionstyle="arc3,rad=0.25", shrinkB=6))

    ax.set_xticks(range(len(RUNS)))
    ax.set_xticklabels([lab for _, lab in RUNS], fontsize=16, linespacing=1.35)
    ax.tick_params(axis="x", length=0, pad=12, labelcolor=ps.INK)
    ax.set_ylim(0, 1.30)
    ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_ylabel("actionable rate on the image-missing subgroup")
    ax.grid(axis="y", alpha=0.55)
    ax.set_axisbelow(True)
    ax.legend(loc="upper left", bbox_to_anchor=(0.005, 0.99), fontsize=15,
              labelspacing=0.5)

    hx = ps.header_x(fig, ax)
    fig.text(hx, 1.105, "Confident calls are only worth having if the coverage "
                           "behind them is real",
             fontsize=22, fontweight="bold", color=ps.INK, va="top")
    fig.text(hx, 1.040, "Image-missing subgroup · LAC, α = 0.1 · mean ± 1 s.d. over 30 "
                           "seeds · × = coverage below 0.90 · imputation run on CBIS only",
             fontsize=14, color=ps.INK2, va="top")
    ps.save(fig, "08_actionability_bars")


if __name__ == "__main__":
    main()
