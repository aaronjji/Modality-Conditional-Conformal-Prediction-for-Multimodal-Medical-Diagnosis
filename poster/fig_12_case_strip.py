# -*- coding: utf-8 -*-
"""
fig_p5_case_strip.py -- what the failure looks like one patient at a time.

Coverage numbers are population statements; a poster reader wants to see the
object the clinician actually receives. This walks real image-missing OL3I test
patients and prints the prediction set each method hands back, split by true
label -- because the shortfall is not spread evenly: marginal CP misses the
patients who have the disease most often.

Patients are sampled at even quantiles of the model's p(IHD) within each true
class, so the strip is a systematic sample of the subgroup, not a hand-picked
one. One representative seed; per-class coverage quoted from the 30-seed runs.

Data: poster/case_data.npz  (python poster/dump_case_data.py)
"""
from __future__ import annotations
import os
import sys

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import poster_style as ps  # noqa

N_COL = 12
SET_LABEL = {(1, 0): "{no IHD}", (0, 1): "{IHD}", (1, 1): "{both}", (0, 0): "{ }"}

# 30-seed per-class coverage on the image-missing subgroup (paper, Limitations)
PANELS = [
    (0, "true label:  no IHD", "marginal 0.726   ·   MC² 0.910"),
    (1, "true label:  IHD within 1 year", "marginal 0.650   ·   MC² 0.826"),
]


def chip(ax, x, y, w, h, text, fill, edge, textcolor, miss=False):
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h,
                                boxstyle="square,pad=0",
                                linewidth=2.4 if miss else 1.4,
                                facecolor=fill, edgecolor=edge, zorder=3))
    ax.text(x, y, text, ha="center", va="center", fontsize=12.5, zorder=4,
            color=textcolor, fontweight="bold" if miss else "normal")


def main():
    ps.apply(base=15)
    d = np.load(os.path.join(HERE, "case_data.npz"), allow_pickle=True)
    sel = d["ol3i/test_groups"] == "tab_only"
    p1 = d["ol3i/test_probs"][sel][:, 1]
    y = d["ol3i/test_y"][sel]
    sets = {"marginal": d["ol3i/sets_marg"][sel], "mc2": d["ol3i/sets_mc2"][sel]}

    fig, axes = plt.subplots(2, 1, figsize=(16.5, 7.2))

    for ax, (cls, title, cov_note) in zip(axes, PANELS):
        idx = np.where(y == cls)[0]
        idx = idx[np.argsort(p1[idx])]
        pick = idx[np.round(np.linspace(0, len(idx) - 1, N_COL)).astype(int)]

        PITCH = 1.22
        ax.set_xlim(-3.55, PITCH * (N_COL - 1) + 2.0)
        ax.set_ylim(-0.12, 2.02)
        ax.axis("off")

        ax.text(-3.5, 1.88, title, fontsize=17, fontweight="bold", color=ps.INK, va="center")
        ax.text(-3.5, 1.60, "coverage on this class, 30 seeds:\n" + cov_note,
                fontsize=13.5, color=ps.INK2, va="center", ha="left", linespacing=1.35)

        for row_y, lbl in ((1.28, "model  p̂(IHD)"), (0.62, "Marginal split CP"),
                           (0.14, "MC² (ours)")):
            ax.text(-3.5, row_y, lbl, fontsize=14.5, color=ps.INK2, va="center",
                    ha="left", fontweight="semibold")

        for k, i in enumerate(pick):
            x = PITCH * k + 1.2
            # the missing scan, drawn once per patient
            ax.add_patch(Rectangle((x - 0.17, 1.60), 0.34, 0.22, facecolor=ps.HATCH_FILL,
                                   edgecolor=ps.HATCH_EDGE, hatch="////", linewidth=0.8,
                                   zorder=2))

            # p(IHD) as a small column + printed value
            ax.add_patch(Rectangle((x - 0.13, 0.95), 0.26, 0.42, facecolor="#ECECEC",
                                   edgecolor="none", zorder=2))
            ax.add_patch(Rectangle((x - 0.13, 0.95), 0.26, 0.42 * float(p1[i]),
                                   facecolor=ps.BLUE,
                                   edgecolor="none", zorder=3))
            ax.text(x, 1.41, f"{p1[i]:.2f}", ha="center", va="bottom", fontsize=13,
                    color=ps.INK2)

            for row_y, key in ((0.62, "marginal"), (0.14, "mc2")):
                s = sets[key][sel.nonzero()[0][0] * 0 + i]
                inset = bool(s[cls])
                size = int(s.sum())
                text = SET_LABEL[(int(s[0]), int(s[1]))]
                if not inset:
                    fill, edge, tc = ps.SURFACE, ps.CRITICAL, ps.CRITICAL
                elif size == 1:
                    fill, edge, tc = ps.SURFACE, ps.BLUE, ps.INK
                else:
                    fill, edge, tc = ps.FILL_SOFT, "#BFBFBF", ps.INK2
                chip(ax, x, row_y, 1.12, 0.34, text, fill, edge, tc, miss=not inset)
                if not inset:
                    ax.text(x + 0.50, row_y + 0.185, "×", ha="center", va="center",
                            fontsize=17, color=ps.CRITICAL, fontweight="bold", zorder=6)

    fig.text(0.004, 1.075, "The same patient, two calibrations: what the clinician "
                           "is handed",
             fontsize=23, fontweight="bold", color=ps.INK, va="top")
    fig.text(0.004, 1.018,
             "OL3I patients with no scan (×), sampled at even quantiles of p̂(IHD) within "
             "each true class · LAC, α = 0.1 · one seed",
             fontsize=14, color=ps.INK2, va="top")
    fig.text(0.004, -0.02,
             "A red chip marked × means the true label is not in the set — on patients who "
             "do have disease, marginal CP's confident label is the wrong one 35% of the time.",
             fontsize=14.5, color=ps.INK, va="top")
    fig.subplots_adjust(left=0.004, right=0.998, top=0.96, bottom=0.02, hspace=0.04)
    ps.save(fig, "12_case_strip")


if __name__ == "__main__":
    main()
