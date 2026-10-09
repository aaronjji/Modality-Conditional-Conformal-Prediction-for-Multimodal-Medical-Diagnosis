# -*- coding: utf-8 -*-
"""
fig_p3_mechanism.py -- why one threshold cannot serve two cells.

The paper argues the mechanism in prose (Sect. "Prevalence, not redundancy"):
a pooled LAC threshold drifts above or below the image-missing cell's own score
ceiling depending on prevalence. That argument is a statement about two
empirical CDFs and where 1-alpha is read off them, so it is drawn as exactly
that. The middle panel is the controlled swap -- same data, model, encoder and
split as the left panel, only the positive rate changed.

Data: poster/case_data.npz (one representative seed; Table 1 quotes 30-seed
means). Build it with `python poster/dump_case_data.py`.
"""
from __future__ import annotations
import os
import sys

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from matplotlib.lines import Line2D

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import poster_style as ps  # noqa

TARGET = 0.90
HALO = [pe.withStroke(linewidth=4.5, foreground=ps.SURFACE)]

PANELS = [
    ("cbis", "CBIS-DDSM  ·  40.8% positive",
     "pooled threshold sits ABOVE the ceiling",
     "every set becomes {benign, malignant}\ncoverage 1.000  ·  actionable 0.000"),
    ("cbis_rare", "the same CBIS-DDSM at 4.4% positive",
     "pooled threshold drops BELOW the ceiling",
     "the truth falls outside the set\ncoverage 0.747  ·  15 pp short"),
    ("ol3i", "OL3I  ·  4.4% positive",
     "pooled threshold drops BELOW the ceiling",
     "the truth falls outside the set\ncoverage 0.728  ·  17 pp short"),
]


def ecdf(x):
    x = np.sort(np.asarray(x, dtype=float))
    return np.r_[0.0, x, 1.0], np.r_[0.0, np.arange(1, len(x) + 1) / len(x), 1.0]


def main():
    ps.apply(base=15)
    d = np.load(os.path.join(HERE, "case_data.npz"), allow_pickle=True)
    fig, axes = plt.subplots(1, 3, figsize=(17.0, 6.0), sharey=True)

    for ax, (key, title, verdict, consequence) in zip(axes, PANELS):
        s = d[f"{key}/cal_scores"]
        g = d[f"{key}/cal_groups"]
        q_pool, q_tab = float(d[f"{key}/q_pooled"]), float(d[f"{key}/q_tab_only"])
        s_tab = s[g == "tab_only"]

        x, y = ecdf(s)
        ax.step(x, y, where="post", color=ps.ORANGE, linewidth=3.0, zorder=4)
        x2, y2 = ecdf(s_tab)
        ax.step(x2, y2, where="post", color=ps.BLUE, linewidth=3.0, linestyle="--", zorder=5)

        ax.axhline(TARGET, color=ps.INK2, linestyle=(0, (2, 3)), linewidth=1.8, zorder=3)
        ax.text(-0.01, TARGET + 0.02, "1 − α = 0.90", fontsize=13.5, color=ps.INK2,
                va="bottom", ha="left", path_effects=HALO, zorder=6)

        for q, color, marker, name, ty in ((q_pool, ps.ORANGE, "o", "q̂ pooled", 0.855),
                                           (q_tab, ps.BLUE, "s", "q̂ img-missing", 0.745)):
            ax.plot([q, q], [0, TARGET], color=color, linewidth=2.0, linestyle=":", zorder=4)
            ax.plot([q], [TARGET], marker=marker, markersize=15, color=color,
                    markeredgecolor=ps.SURFACE, markeredgewidth=2.4, zorder=7)
            ha = "right" if q > 0.88 else ("left" if q < 0.12 else "center")
            ax.text(q, ty, f"{name}\n{q:.2f}", ha=ha, va="top", fontsize=14,
                    color=color, fontweight="semibold", linespacing=1.2,
                    path_effects=HALO, zorder=8)

        lo, hi = sorted((q_pool, q_tab))
        ax.annotate("", xy=(hi, 0.58), xytext=(lo, 0.58),
                    arrowprops=dict(arrowstyle="<|-|>,head_width=0.3,head_length=0.6",
                                    color=ps.CRITICAL, linewidth=2.4), zorder=8)
        ax.text((lo + hi) / 2, 0.605, f"Δ = {hi - lo:.2f}", ha="center", va="bottom",
                fontsize=17, color=ps.CRITICAL, fontweight="bold",
                path_effects=HALO, zorder=9)

        ax.set_title(f"{title}\nimage-missing cell: n = {len(s_tab)}", loc="left",
                     fontsize=16, pad=30, linespacing=1.4)
        ax.text(0, 1.015, verdict, transform=ax.transAxes, fontsize=14.5,
                color=ps.CRITICAL, fontweight="semibold", va="bottom")
        ax.text(0.97, 0.035, consequence, transform=ax.transAxes, fontsize=14.5,
                color=ps.INK2, ha="right", va="bottom", linespacing=1.35,
                path_effects=HALO, zorder=9)
        ax.set_xlim(-0.02, 1.02)
        ax.set_ylim(0, 1.02)
        ax.set_xlabel("LAC non-conformity score   s = 1 − p̂(true class)")
        ax.grid(alpha=0.55)
        ax.set_axisbelow(True)

    axes[0].set_ylabel("fraction of calibration\npoints with score ≤ s")
    handles = [
        Line2D([], [], color=ps.ORANGE, linewidth=3.0, marker="o", markersize=12,
               markeredgecolor=ps.SURFACE, markeredgewidth=2.0,
               label="pooled calibration scores — what marginal CP reads"),
        Line2D([], [], color=ps.BLUE, linewidth=3.0, linestyle="--", marker="s",
               markersize=12, markeredgecolor=ps.SURFACE, markeredgewidth=2.0,
               label="the image-missing cell alone — what MC² reads"),
    ]
    hx = ps.header_x(fig, axes[0])
    fig.legend(handles=handles, loc="upper right", bbox_to_anchor=(1.0, 1.25),
               ncol=1, fontsize=14.5, labelspacing=0.5, handlelength=2.6)
    fig.text(hx, 1.20, "One threshold, two populations: the pooled quantile lands\n"
                          "on the wrong side of the image-missing cell",
             fontsize=22, fontweight="bold", color=ps.INK, va="top", linespacing=1.3)
    fig.text(hx, 1.085, "Middle panel changes only the positive rate — same data, "
                           "model and split · one seed; Table 1 reports 30-seed means",
             fontsize=14, color=ps.INK2, va="top")
    fig.subplots_adjust(wspace=0.09)
    ps.save(fig, "03b_mechanism_ecdf")


if __name__ == "__main__":
    main()
