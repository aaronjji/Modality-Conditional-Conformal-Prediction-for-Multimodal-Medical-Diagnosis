# -*- coding: utf-8 -*-
"""
fig_03_mechanism.py -- the mechanism behind the two faces, in two panels.

Sect. 5.4 argues in prose that class prevalence decides which side of the
image-missing cell the pooled threshold lands on. That is a claim about two
score densities and one vertical line, so it is drawn as exactly that.

Both panels are CBIS-DDSM; the right panel only changes the positive rate
(patients down-sampled, never duplicated), holding everything else fixed.
(The pipeline is rerun on the down-sampled data, so model and split are not
literally shared.)
High prevalence pushes the pooled threshold PAST the cell's own q-hat, so nothing
is ever excluded and the sets go vacuous. Low prevalence drags it BELOW the
cell's own q-hat, so part of the cell's own mass falls outside the set and coverage
breaks. OL3I at 4.4% reproduces the right-hand panel.

The cell's q-hat = its own 1-alpha quantile: the threshold that cell needs.

Data: poster/case_data.npz  (python poster/dump_case_data.py)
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

HALO = [pe.withStroke(linewidth=4.5, foreground=ps.SURFACE)]
BINS = np.linspace(0, 1, 33)

PANELS = [
    dict(key="cbis", title="HIGH PREVALENCE  ·  40.8% positive",
         verdict="pooled threshold lands PAST the cell's own q̂",
         consequence="nothing is ever excluded: every set keeps both labels\n"
                     "coverage 1.000  ·  actionable 0.000",
         face="valid but uninformative"),
    dict(key="cbis_rare", title="LOW PREVALENCE  ·  CBIS-DDSM down-sampled to 4.4%",
         verdict="pooled threshold falls SHORT of the cell's own q̂",
         consequence="part of the cell's own mass is cut off: the truth escapes\n"
                     "coverage 0.747  ·  actionable 0.756",
         face="informative but invalid"),
]


def main():
    ps.apply(base=16)
    d = np.load(os.path.join(HERE, "case_data.npz"), allow_pickle=True)
    fig, axes = plt.subplots(1, 2, figsize=(16.5, 7.0))

    for ax, cfg in zip(axes, PANELS):
        key = cfg["key"]
        s, g = d[f"{key}/cal_scores"], d[f"{key}/cal_groups"]
        q_pool, q_cell = float(d[f"{key}/q_pooled"]), float(d[f"{key}/q_tab_only"])
        complete, missing = s[g == "both"], s[g == "tab_only"]

        ax.hist(complete, bins=BINS, density=True, color=ps.ORANGE, alpha=0.30,
                edgecolor=ps.ORANGE, linewidth=1.6, zorder=2)
        ax.hist(missing, bins=BINS, density=True, color=ps.BLUE, alpha=0.38,
                edgecolor=ps.BLUE, linewidth=2.0, zorder=3)

        # the complete-modality spike at s = 0 is ~10x everything else; clipping the
        # axis to the interesting range and saying so beats a figure of empty air
        h_m, _ = np.histogram(missing, bins=BINS, density=True)
        h_c, _ = np.histogram(complete, bins=BINS, density=True)
        top = max(h_m.max(), 1e-9) * 1.75
        ax.set_ylim(0, top)
        clipped = np.where(h_c > top)[0]
        for b in clipped:
            xmid = (BINS[b] + BINS[b + 1]) / 2
            ax.plot([xmid], [top * 0.955], marker="^", markersize=13, color=ps.ORANGE,
                    markeredgecolor=ps.SURFACE, markeredgewidth=1.6, zorder=6)
        if len(clipped):
            share = np.mean((complete >= BINS[clipped[0]]) & (complete <= BINS[clipped[-1] + 1]))
            ax.text(BINS[clipped[-1] + 1] + 0.02, top * 0.95,
                    f"{share:.0%} of complete-modality\nscores pile up here, off scale",
                    fontsize=13, color=ps.ORANGE, va="top", linespacing=1.3, zorder=8,
                    path_effects=HALO)

        ax.axvline(q_pool, color=ps.ORANGE, linewidth=3.4, zorder=6)
        ax.text(q_pool + (-0.012 if q_pool > 0.5 else 0.012), top * 0.995, f"pooled q̂\n{q_pool:.3f}", fontsize=15,
                color=ps.ORANGE, fontweight="bold", va="top", linespacing=1.3,
                ha="right" if q_pool > 0.5 else "left", zorder=8,
                path_effects=HALO)
        ax.axvline(q_cell, color=ps.BLUE, linewidth=3.0, linestyle=(0, (5, 3)), zorder=6)
        ax.text(q_cell + (-0.012 if q_cell > q_pool else 0.012), top * 0.80, f"the cell's own q̂\n{q_cell:.3f}", fontsize=15,
                color=ps.BLUE, fontweight="bold", va="top", linespacing=1.3,
                ha="right" if q_cell > q_pool else "left", zorder=8,
                path_effects=HALO)

        # the shift itself
        ax.annotate("", xy=(q_pool, top * 0.48), xytext=(q_cell, top * 0.48),
                    arrowprops=dict(arrowstyle="-|>,head_width=0.4,head_length=0.8",
                                    color=ps.CRITICAL, linewidth=3.0), zorder=7)
        ax.text((q_pool + q_cell) / 2, top * 0.505,
                f"threshold sits {abs(q_pool - q_cell):.2f} "
                f"{'above' if q_pool > q_cell else 'below'}\nwhere this cell needs it",
                ha="center", va="bottom", fontsize=15, color=ps.CRITICAL,
                fontweight="bold", linespacing=1.3, zorder=8, path_effects=HALO)

        ax.set_title(cfg["title"], loc="left", fontsize=16, pad=40)
        ax.text(0, 1.015, cfg["verdict"], transform=ax.transAxes, fontsize=15,
                color=ps.CRITICAL, fontweight="semibold", va="bottom")
        ax.text(0.5, -0.205, cfg["face"].upper(), transform=ax.transAxes,
                fontsize=15.5, color=ps.CRITICAL, ha="center", va="top",
                fontweight="bold")
        ax.text(0.5, -0.285, cfg["consequence"], transform=ax.transAxes, fontsize=14.5,
                color=ps.INK, ha="center", va="top", linespacing=1.4)

        ax.set_xlim(0, 1)
        ax.set_yticks([])
        ax.set_xlabel("non-conformity score   s = 1 − p̂(true class)")
        ax.grid(axis="x", alpha=0.5)
        ax.set_axisbelow(True)
        ax.spines["left"].set_visible(False)

    axes[0].set_ylabel("share of calibration scores")
    handles = [
        Line2D([], [], color=ps.ORANGE, linewidth=10, alpha=0.5,
               label="complete-modality scores — these dominate the pool"),
        Line2D([], [], color=ps.BLUE, linewidth=10, alpha=0.55,
               label="image-missing cell — a different distribution entirely"),
    ]
    hx = ps.header_x(fig, axes[0])
    fig.legend(handles=handles, loc="upper right", bbox_to_anchor=(1.0, 1.20),
               fontsize=14.5, labelspacing=0.5, handlelength=1.6)
    fig.text(hx, 1.145, "Prevalence decides which side of the cell the pooled\n"
                           "threshold lands on \u2014 and that decides the failure",
             fontsize=22, fontweight="bold", color=ps.INK, va="top", linespacing=1.3)
    fig.text(hx, 1.035, "Both panels: CBIS-DDSM, only the positive rate changes, holding "
                           "everything else fixed \u00b7 one seed; coverage figures are 30-seed means",
             fontsize=14, color=ps.INK2, va="top")
    fig.subplots_adjust(wspace=0.10)
    ps.save(fig, "03_mechanism")


if __name__ == "__main__":
    main()
