# -*- coding: utf-8 -*-
"""
fig_p2_two_faces.py -- the headline poster figure: both failure faces in one plane.

Table 1 states the two faces in numbers; a reader has to hold four rows in their
head to see that they are opposite failures of the same guarantee. Plotting
coverage against actionability makes it one picture: marginal CP lands in a
different bad corner on each dataset, and MC2 pulls every arm onto the target
line. Filled marks = longer-trained (200 ep), open marks = early-stopped, so the
regime is a second visual channel instead of a fifth label.

Reads results/*/coverage_sweep_summary.csv at rate=0.5 (the column Table 1
reports). Runs no experiment.
"""
from __future__ import annotations
import os
import sys

import pandas as pd
from scipy import stats
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "results")
sys.path.insert(0, HERE)
import poster_style as ps  # noqa

RATE, TARGET = 0.5, 0.90
HALO = [pe.withStroke(linewidth=4, foreground=ps.SURFACE)]

ARMS = [
    ("epoch200_lac", "CBIS-DDSM", True),
    ("epoch25_lac", "CBIS-DDSM", False),
    ("ol3i_epoch200_lac", "OL3I", True),
    ("ol3i_epoch20_lac", "OL3I", False),
]


def get(folder, method):
    d = pd.read_csv(os.path.join(RES, folder, "coverage_sweep_summary.csv"))
    d = d[(d["group"] == "tab_only") & (d["rate"] == RATE) & (d["method"] == method)]
    return d.iloc[0]


def ci95(r, col):
    """95% CI half-width of the seed mean: t(n-1) * sd / sqrt(n)."""
    n = int(r["n_seeds"])
    return stats.t.ppf(0.975, n - 1) * r[col] / n ** 0.5


def mark(ax, r, kind, filled, label=None, size=17):
    st = ps.METHOD[kind]
    ax.errorbar(r["coverage_mean"], r["actionable_rate_mean"],
                xerr=ci95(r, "coverage_std"), yerr=ci95(r, "actionable_rate_std"), fmt="none",
                ecolor=st["color"], elinewidth=1.6, alpha=0.4, zorder=3)
    ax.plot(r["coverage_mean"], r["actionable_rate_mean"], marker=st["marker"],
            markersize=size, linestyle="none", zorder=5, label=label,
            color=st["color"] if filled else ps.SURFACE,
            markeredgecolor=st["color"] if not filled else ps.SURFACE,
            markerfacecolor=st["color"] if filled else ps.SURFACE,
            markeredgewidth=2.6)


def main():
    ps.apply(base=16)
    fig, ax = plt.subplots(figsize=(11.0, 7.6))

    # --- the two ways of being useless, as regions ---------------------------
    ax.axvspan(0.0, TARGET, facecolor="#F4F4F4", edgecolor="none", zorder=0)
    ax.axhspan(-0.02, 0.06, facecolor="#EAEAEA", edgecolor="none", zorder=0)
    ax.axvline(TARGET, color=ps.INK2, linestyle=(0, (5, 4)), linewidth=2.0, zorder=2)
    ax.text(TARGET - 0.004, 0.985, "target  1 − α = 0.90", rotation=90,
            ha="right", va="top", fontsize=15, color=ps.INK2,
            fontweight="semibold", path_effects=HALO)
    ax.text(0.624, 0.30, "BELOW TARGET\nmild at 20 ep (0.889),\nsevere at 200 ep (0.728)",
            ha="left", va="top", fontsize=15, color=ps.INK2,
            fontweight="semibold", linespacing=1.35)
    ax.text(0.624, 0.012, "vacuous: no confident call, ever", ha="left", va="bottom",
            fontsize=14, color=ps.INK2)

    # --- arms ----------------------------------------------------------------
    for i, (folder, _ds, filled) in enumerate(ARMS):
        m, c = get(folder, "marginal"), get(folder, "mc2")
        mark(ax, m, "marginal", filled, label=ps.METHOD["marginal"]["label"] if i == 0 else None)
        mark(ax, c, "mc2", filled, label=ps.METHOD["mc2"]["label"] if i == 0 else None)
        ax.annotate("", xy=(c["coverage_mean"], c["actionable_rate_mean"]),
                    xytext=(m["coverage_mean"], m["actionable_rate_mean"]),
                    arrowprops=dict(arrowstyle="-|>,head_width=0.32,head_length=0.65",
                                    color=ps.INK2, alpha=0.45, linewidth=2.0,
                                    shrinkA=15, shrinkB=15,
                                    connectionstyle="arc3,rad=0.15"), zorder=4)

    imp = get("epoch200_lac", "imputation_marginal")
    mark(ax, imp, "imputation_marginal", True, size=15)

    # --- direct labels (leaders where the point sits in traffic) -------------
    def tag(text, xy, xytext, ha="left", va="bottom", color=ps.INK, size=15,
            weight="semibold", leader=None):
        ax.annotate(text, xy=xy, xytext=xytext, ha=ha, va=va, fontsize=size,
                    color=color, fontweight=weight, linespacing=1.3, zorder=7,
                    path_effects=HALO,
                    arrowprops=None if leader is None else
                    dict(arrowstyle="-", color=leader, linewidth=1.5,
                         shrinkB=11, alpha=0.8))

    tag("OL3I  ·  200 ep", (0.728, 0.892), (0.695, 0.935))
    tag("OL3I  ·  20 ep", (0.889, 0.534), (0.881, 0.487), ha="right", va="top")
    tag("CBIS-DDSM  ·  25 ep", (0.958, 0.135), (0.950, 0.128), ha="right", va="center")
    tag("CBIS-DDSM  ·  200 ep", (1.000, 0.000), (0.996, 0.052), ha="right", va="bottom")
    tag("Imputation + marginal CP\n(CBIS, 200 ep)", (0.987, 0.036), (1.034, 0.23),
        ha="right", va="bottom", color=ps.INK2, size=14, weight="normal", leader=ps.AQUA)

    # --- the two diagnoses ---------------------------------------------------
    ax.text(0.726, 0.80, "informative but INVALID\nconfident on 89% of cases,\n"
                         "truth missed 27% of the time",
            fontsize=15.5, color=ps.CRITICAL, ha="left", va="top",
            fontweight="semibold", linespacing=1.35, path_effects=HALO)
    ax.text(0.928, 0.72, "valid but UNINFORMATIVE\ncoverage 1.000 — bought by\n"
                         "returning {benign, malignant}\nfor every single patient",
            fontsize=15.5, color=ps.INK2, ha="left", va="top",
            fontweight="semibold", linespacing=1.35, path_effects=HALO)

    LANE = 1.050
    ax.plot([1.008, LANE, LANE, 1.030], [0.490, 0.490, 0.000, 0.000],
            color=ps.INK2, linewidth=1.5, alpha=0.8, zorder=6,
            solid_joinstyle="round", clip_on=False)
    ax.annotate("", xy=(1.000, 0.000), xytext=(1.032, 0.000),
                arrowprops=dict(arrowstyle="-|>,head_width=0.3,head_length=0.6",
                                color=ps.INK2, alpha=0.8, linewidth=1.5,
                                shrinkA=0, shrinkB=12), zorder=6)

    ax.set_xlim(0.618, 1.064)
    ax.set_xticks([0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95, 1.00])
    ax.set_ylim(-0.02, 1.0)
    ax.set_xlabel("empirical coverage on the image-missing subgroup")
    ax.set_ylabel("actionable rate  (confident single-class calls)")
    pos = ax.get_position()
    lx = (ps.header_x(fig, ax) - pos.x0) / pos.width
    ax.text(lx, 1.105, "Marginal CP fails in opposite directions.\n"
                      "MC² lands on target in every arm.",
            transform=ax.transAxes, fontsize=21, fontweight="bold", color=ps.INK,
            va="bottom", linespacing=1.25)
    ax.text(lx, 1.028, "Image-missing subgroup · LAC, α = 0.1 · mean ± 95% CI over 30 "
                      "seeds · each arrow joins one dataset-regime pair",
            transform=ax.transAxes, fontsize=13.5, color=ps.INK2, va="bottom")
    ax.grid(alpha=0.6)
    ax.set_axisbelow(True)

    leg = ax.legend(loc="upper left", bbox_to_anchor=(0.012, 0.66), fontsize=15,
                    handletextpad=0.4, labelspacing=0.55)
    leg.set_zorder(8)
    ax.text(0.022, 0.425, "filled = 200 epochs   ·   open = early-stopped",
            transform=ax.transAxes, fontsize=13.5, color=ps.INK2)
    ps.save(fig, "04_quadrant")


if __name__ == "__main__":
    main()
