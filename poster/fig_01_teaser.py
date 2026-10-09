# -*- coding: utf-8 -*-
"""
fig_01_teaser.py -- one patient, three acquisition patterns (graphical abstract).

The same CBIS-DDSM case is run through the same frozen model three times,
changing only which modalities arrived. Nothing about the patient or the
predictor changes across the columns -- only the calibration question does, and
without the scan the two calibrations part company: marginal CP returns both
labels, MC2 returns one.

Layout is a strict 3-column grid: every row (acquisition, predicted
probability, each method's set) sits on a shared baseline across all three
columns, so the panel reads down or across. Set membership is a filled or open
box in a label column, not a coloured badge; a modality that never arrived is a
grey hatch with a boxed tag.

Case selection (deterministic, from case_data.npz): among test patients where
(a) with both modalities both methods return the correct single label and
(b) without the scan marginal CP returns both labels while MC2 returns the
correct single one, take the MEDIAN case by p(malignant) -- a middling example,
not the most flattering one. Subgroup-wide rates are printed beneath so the
anecdote is never mistaken for the result.

Data: poster/case_data.npz + the raw CBIS ROI (cached by poster_images.py).
"""
from __future__ import annotations
import os
import sys

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import poster_style as ps  # noqa
import poster_images as pi  # noqa

W, H = 13.0, 5.9
XLIM, YLIM = 100.0, 43.6
XPAD = 1.2                            # room for the right-hand border of panel (c)
SQ = (H / YLIM) / (W / (XLIM + XPAD))          # y-units -> x-units for a square tile

COLUMNS = [("both", "(a)  both modalities", True, True),
           ("img_only", "(b)  record not acquired", True, False),
           ("tab_only", "(c)  scan not acquired", False, True)]
LABELS = ["benign", "malignant"]

# shared row baselines (y grows downward; the axis is inverted)
Y_HEAD = 2.2
Y_TILE = 5.2
TILE_H = 13.0
Y_CAPTION = Y_TILE + TILE_H + 2.0
Y_PROB = 24.4
Y_MARG = 29.6
Y_MC2 = 37.6
ROW_LABEL_X = -11.4


def rule(ax, y, x0, x1, lw=0.8, color=ps.RULE):
    ax.plot([x0, x1], [y, y], color=color, linewidth=lw, zorder=3,
            solid_capstyle="butt")


def set_cell(ax, x, y, label, included, accent):
    """One label of the prediction set: a small filled box plus its name."""
    s = 1.7
    ax.add_patch(Rectangle((x, y), s * SQ, s,
                           facecolor=accent if included else ps.SURFACE,
                           edgecolor=accent if included else "#AFAFAF",
                           linewidth=1.0, zorder=4))
    ax.text(x + s * SQ + 1.2, y + s / 2, label, ha="left", va="center",
            fontsize=10.5, zorder=4,
            color=ps.INK if included else "#9A9A9A",
            fontweight="bold" if included else "normal")


def modality_tile(ax, x, y, w, h, img, present, tag):
    """The acquired modality, or a grey hatch where it never arrived."""
    if present and img is not None:
        ax.imshow(img, extent=(x, x + w, y + h, y), origin="upper", cmap="gray",
                  aspect="auto", vmin=0, vmax=1, zorder=2, interpolation="bilinear")
    else:
        ax.add_patch(Rectangle((x, y), w, h, facecolor=ps.HATCH_FILL,
                               edgecolor=ps.HATCH_EDGE, hatch="////",
                               linewidth=0.8, zorder=2))
        ax.text(x + w / 2, y + h / 2, tag, ha="center", va="center",
                fontsize=10, color=ps.INK2, zorder=4,
                bbox=dict(boxstyle="square,pad=0.30", facecolor=ps.SURFACE,
                          edgecolor=ps.RULE, linewidth=0.8))
    ax.add_patch(Rectangle((x, y), w, h, facecolor="none", edgecolor=ps.RULE,
                           linewidth=0.8, zorder=5))


def record_table(ax, x, y, w, h, rows, present):
    """The tabular record as a two-column table, hatched out when absent."""
    ax.add_patch(Rectangle((x, y), w, h,
                           facecolor=ps.SURFACE if present else ps.HATCH_FILL,
                           edgecolor=ps.RULE if present else ps.HATCH_EDGE,
                           hatch=None if present else "////",
                           linewidth=0.8, zorder=2))
    if present:
        for i, (k, v) in enumerate(rows):
            yy = y + 2.5 + i * 2.7
            ax.text(x + 0.9, yy, k, fontsize=10, va="center", color=ps.INK2, zorder=4)
            ax.text(x + w - 0.9, yy, v, fontsize=10, va="center", ha="right",
                    color=ps.INK, zorder=4)
    else:
        ax.text(x + w / 2, y + h / 2, "not acquired", ha="center", va="center",
                fontsize=10, color=ps.INK2, zorder=4,
                bbox=dict(boxstyle="square,pad=0.30", facecolor=ps.SURFACE,
                          edgecolor=ps.RULE, linewidth=0.8))
    ax.add_patch(Rectangle((x, y), w, h, facecolor="none", edgecolor=ps.RULE,
                           linewidth=0.8, zorder=5))


def main():
    ps.apply(base=11)
    d = np.load(os.path.join(HERE, "case_data.npz"), allow_pickle=True)
    te, y = d["cbis/test_idx"], d["cbis/test_y"]
    n = len(y)
    P = {p: (d[f"cbis/probs_{p}"], d[f"cbis/marg_{p}"], d[f"cbis/mc2_{p}"])
         for p, *_ in COLUMNS}
    pb, mb, cb = P["both"]
    pt, mt, ct = P["tab_only"]
    ok = ((mt.sum(1) == 2) & (ct.sum(1) == 1) & (ct[np.arange(n), y] == 1)
          & (mb.sum(1) == 1) & (mb[np.arange(n), y] == 1) & (cb.sum(1) == 1))
    cand = np.where(ok)[0]
    k = cand[np.argsort(pt[cand, 1])][len(cand) // 2]

    man = pi.cbis_manifest()
    row = man.iloc[int(te[k])]
    img = pi.cbis_crop(int(te[k]), man)
    record = [("abnormality", str(row["abnormality type"])),
              ("breast density", str(row["breast_density"])),
              ("subtlety", str(row["subtlety"])),
              ("view", f"{str(row['left or right breast'])[0]} {row['image view']}")]

    fig, ax = plt.subplots(figsize=(W, H))
    fig.subplots_adjust(left=0.092, right=0.998, top=0.995, bottom=0.005)
    ax.set_xlim(0, XLIM + XPAD)
    ax.set_ylim(0, YLIM)
    ax.axis("off")
    ax.invert_yaxis()

    cw, gap = 31.4, 3.0
    tile_w = TILE_H * SQ

    # row labels, written once on the left so the columns stay uncluttered
    ax.text(ROW_LABEL_X, Y_TILE + TILE_H / 2, "acquisition", ha="left", va="center",
            fontsize=10.5, color=ps.INK, zorder=4)
    ax.text(ROW_LABEL_X, Y_PROB, "model output", ha="left", va="center",
            fontsize=10.5, color=ps.INK, zorder=4)
    for yy, key in ((Y_MARG, "marginal"), (Y_MC2, "mc2")):
        ax.text(ROW_LABEL_X, yy + 0.9, ps.METHOD_LABEL[key], ha="left", va="center",
                fontsize=10.5, color=ps.INK, fontweight="bold", zorder=4)

    for c, (key, title, has_img, has_tab) in enumerate(COLUMNS):
        x0 = c * (cw + gap)
        probs = P[key][0][k]

        ax.text(x0, Y_HEAD, title, fontsize=11.5, fontweight="bold",
                color=ps.INK, va="center", ha="left", zorder=4)
        rule(ax, Y_HEAD + 1.5, x0, x0 + cw, lw=1.0)

        modality_tile(ax, x0, Y_TILE, tile_w, TILE_H, img, has_img, "not acquired")
        ax.text(x0, Y_CAPTION, "mammogram ROI", fontsize=9.5, color=ps.MUTED,
                va="center", zorder=4)
        record_table(ax, x0 + tile_w + 2.2, Y_TILE, cw - tile_w - 2.2, TILE_H,
                     record, has_tab)
        ax.text(x0 + tile_w + 2.2, Y_CAPTION, "clinical record", fontsize=9.5,
                color=ps.MUTED, va="center", zorder=4)

        ax.text(x0, Y_PROB, f"$\\hat{{p}}$(malignant) = {probs[1]:.2f}",
                fontsize=11, color=ps.INK, va="center", zorder=4)
        rule(ax, Y_PROB + 2.8, x0, x0 + cw, lw=0.6, color=ps.GRID)

        for yy, method, accent in ((Y_MARG, 1, ps.ORANGE), (Y_MC2, 2, ps.BLUE)):
            s = P[key][method][k]
            for j, lab in enumerate(LABELS):
                set_cell(ax, x0 + j * 15.0, yy, lab, bool(s[j]), accent)
            verdict = ("no information" if s.sum() == 2
                       else f"actionable — {LABELS[int(np.argmax(s))]}")
            ax.text(x0, yy + 4.6, verdict, fontsize=10, va="center", zorder=4,
                    color=ps.CRITICAL if s.sum() == 2 else ps.INK2,
                    fontweight="bold" if s.sum() == 2 else "normal")
            if method == 1:
                rule(ax, yy + 6.6, x0, x0 + cw, lw=0.6, color=ps.GRID)

    fig.text(0.004, 1.085, "Take the scan away and one calibration stops "
                           "saying anything.",
             fontsize=12, fontweight="bold", color=ps.INK, va="top")
    fig.text(0.004, 1.028,
             f"CBIS-DDSM patient {row['patient_id']} (biopsy: "
             f"{str(row['pathology']).lower()}); one frozen predictor; three acquisition "
             "patterns. LAC score, $\\alpha$ = 0.1.\nA filled box marks a label the method "
             "keeps in its prediction set.",
             fontsize=10.5, color=ps.INK2, va="top", linespacing=1.45)
    fig.text(0.004, -0.015,
             "Subgroup-wide (200 epochs, 30 seeds): marginal CP returns both labels for 100% of "
             "image-missing patients; MC$^2$ returns one label for 24.5% of them at "
             "0.907 coverage.",
             fontsize=10.5, color=ps.INK2, va="top")
    ps.save(fig, "01_teaser")
    print(f"case: manifest row {int(te[k])}, patient {row['patient_id']}, "
          f"{len(cand)} candidates matched the rule")


if __name__ == "__main__":
    main()
