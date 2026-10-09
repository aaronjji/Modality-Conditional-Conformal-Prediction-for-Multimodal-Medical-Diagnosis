# -*- coding: utf-8 -*-
"""
fig_10_case_gallery.py -- six real patients whose scan never reached the model.

Every other figure is an aggregate. This one shows the objects themselves: the
mammogram ROI or L3 CT slice that exists but did not arrive, the tabular record
that did, and the two prediction sets that follow.

Selection rule (deterministic, documented): among image-missing test patients
where the two methods return DIFFERENT sets, sample three per dataset at even
quantiles of the model's predicted probability. Disagreement is the point of
the panel, so the cases are drawn from the disagreeing pool -- and the pool is
sampled, not hand-picked, so the mix of who turns out right is whatever the
quantiles gave: MC2's wider set is decisive in some rows and merely cautious in
others.

Data: poster/case_data.npz + raw CBIS-DDSM / OL3I images (cached by
poster_images.py).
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
import poster_images as pi  # noqa

W, H = 17.5, 13.2
XLIM, YLIM = 100.0, 118.0
SQ = (H / YLIM) / (W / XLIM)       # y-units -> x-units for a square tile
TEASER_ROW = 2211                 # already shown in fig 01; keep the gallery fresh
LABELS = {"cbis": ("benign", "malignant"), "ol3i": ("no IHD", "IHD")}
TITLES = {"cbis": "CBIS-DDSM", "ol3i": "OL3I"}
IMG_CAPTION = {"cbis": "mammogram ROI", "ol3i": "L3 CT slice"}


def pick(d, key, n=3, exclude=()):
    sel = d[f"{key}/test_groups"] == "tab_only"
    idx = d[f"{key}/test_idx"][sel]
    p = d[f"{key}/test_probs"][sel][:, 1]
    y = d[f"{key}/test_y"][sel]
    m, c = d[f"{key}/sets_marg"][sel], d[f"{key}/sets_mc2"][sel]
    ok = (m != c).any(1) & ~np.isin(idx, exclude)
    cand = np.where(ok)[0]
    order = cand[np.argsort(p[cand])]
    take = order[np.round(np.linspace(0, len(order) - 1, n)).astype(int)]
    return [(int(idx[k]), float(p[k]), int(y[k]), m[k], c[k]) for k in take]


def set_cell(ax, x, y, w, h, text, included, accent):
    """One label of the prediction set: a small filled box plus its name, the
    same idiom as Fig. 1, so the two figures read alike."""
    box = h * 0.92
    ax.add_patch(Rectangle((x, y + (h - box) / 2), box * SQ, box,
                           facecolor=accent if included else ps.SURFACE,
                           edgecolor=accent if included else "#AFAFAF",
                           linewidth=1.0, zorder=4))
    ax.text(x + box * SQ + 1.0, y + h / 2, text, ha="left", va="center",
            fontsize=12, zorder=5,
            color=ps.INK if included else "#9A9A9A",
            fontweight="bold" if included else "normal")


def card(ax, x0, y0, w, h, key, row, prob, truth, s_marg, s_mc2, man):
    neg, pos = LABELS[key]
    ax.add_patch(FancyBboxPatch((x0, y0), w, h, boxstyle="square,pad=0",
                                facecolor=ps.SURFACE, edgecolor=ps.RULE, linewidth=0.8,
                                zorder=2))

    r = man.iloc[row]
    if key == "cbis":
        ident = str(r["patient_id"])
        img = pi.cbis_crop(row, man)
        attrs = [("type", str(r["abnormality type"])), ("density", str(r["breast_density"])),
                 ("subtlety", str(r["subtlety"])),
                 ("view", f"{str(r['left or right breast'])[0]} {r['image view']}")]
    else:
        ident = f"patient {row}"
        img = pi.ol3i_slice(str(r["anon_id"]), tag=row)
        def num(v, fmt):
            return "—" if v != v else format(v, fmt)
        attrs = [("age", num(r["age"], ".0f")),
                 ("sex", "M" if r["sex_male"] == 1 else "F"),
                 ("BMI", num(r["bmi"], ".1f")),
                 ("systolic BP", num(r["latest_value_systolic"], ".0f"))]

    ax.text(x0 + 2.0, y0 + 4.2, f"{TITLES[key]}  ·  {ident}", fontsize=12.5,
            color=ps.MUTED, va="center", zorder=4)
    ax.text(x0 + w - 2.0, y0 + 4.2, f"truth: {(neg, pos)[truth]}", fontsize=13,
            color=ps.INK, fontweight="bold", ha="right", va="center", zorder=4)

    ih = 17.0
    iw = ih * SQ
    if img is not None:
        ax.imshow(img, extent=(x0 + 2.0, x0 + 2.0 + iw, y0 + 8.0 + ih, y0 + 8.0),
                  origin="upper", cmap="gray", aspect="auto", alpha=0.78,
                  vmin=0, vmax=1, zorder=3, interpolation="bilinear")
    # the scan exists but never reached the model: a grey mask over it, tagged
    ax.add_patch(Rectangle((x0 + 2.0, y0 + 8.0), iw, ih, facecolor="#FFFFFF",
                           edgecolor="none", alpha=0.42, zorder=4))
    ax.add_patch(Rectangle((x0 + 2.0, y0 + 8.0), iw, ih, facecolor="none",
                           edgecolor=ps.RULE, linewidth=0.8, zorder=5))
    ax.text(x0 + 2.0 + iw / 2, y0 + 8.0 + ih / 2, "not acquired", ha="center",
            va="center", fontsize=11, color=ps.INK2, zorder=7,
            bbox=dict(boxstyle="square,pad=0.30", facecolor=ps.SURFACE,
                      edgecolor=ps.RULE, linewidth=0.8))
    ax.text(x0 + 2.0, y0 + 8.0 + ih + 3.0, IMG_CAPTION[key], fontsize=11.5,
            color=ps.MUTED, va="center", zorder=4)

    ax_x = x0 + 3.0 + iw
    ax_w = w - iw - 5.0
    ax.add_patch(FancyBboxPatch((ax_x, y0 + 8.0), ax_w, ih,
                                boxstyle="square,pad=0",
                                facecolor=ps.SURFACE, edgecolor=ps.RULE, linewidth=0.8,
                                zorder=3))
    for i, (k, v) in enumerate(attrs):
        yy = y0 + 11.6 + i * 3.6
        ax.text(ax_x + 1.4, yy, k, fontsize=11.5, color=ps.MUTED, va="center", zorder=4)
        ax.text(ax_x + ax_w - 1.4, yy, v, fontsize=11.5, color=ps.INK, ha="right",
                va="center", fontweight="semibold", zorder=4)
    ax.text(ax_x, y0 + 8.0 + ih + 3.0, "tabular record — present", fontsize=11.5,
            color=ps.MUTED, va="center", zorder=4)

    ax.text(x0 + 2.0, y0 + 33.0, f"model p̂({pos}) = {prob:.2f}", fontsize=12.5,
            color=ps.INK2, va="center", zorder=4)

    for i, (s, accent, label) in enumerate(((s_marg, ps.ORANGE, "Marginal split CP"),
                                            (s_mc2, ps.BLUE, "MC² (ours)"))):
        yy = y0 + 37.5 + i * 10.5
        covered = bool(s[truth])
        ax.text(x0 + 2.0, yy, label, fontsize=13, color=accent, fontweight="bold",
                va="center", zorder=4)
        verdict = ("truth excluded ×" if not covered else
                   ("no information" if s.sum() == 2 else "actionable"))
        ax.text(x0 + w - 2.0, yy, verdict, fontsize=12.5, ha="right", va="center",
                zorder=4, fontweight="bold" if not covered else "normal",
                color=ps.CRITICAL if not covered else
                (ps.INK2 if s.sum() == 2 else ps.INK))
        for j, lab in enumerate((neg, pos)):
            set_cell(ax, x0 + 2.0 + j * 14.2, yy + 2.4, 13.2, 5.0, lab, bool(s[j]), accent)


def main():
    ps.apply(base=15)
    d = np.load(os.path.join(HERE, "case_data.npz"), allow_pickle=True)
    cases = {"cbis": pick(d, "cbis", 3, exclude=(TEASER_ROW,)),
             "ol3i": pick(d, "ol3i", 3)}
    mans = {"cbis": pi.cbis_manifest(), "ol3i": pi.ol3i_manifest()}

    fig, ax = plt.subplots(figsize=(W, H))
    fig.subplots_adjust(left=0.004, right=0.998, top=0.99, bottom=0.01)
    ax.set_xlim(0, XLIM)
    ax.set_ylim(0, YLIM)
    ax.axis("off")
    ax.invert_yaxis()

    cw, gap, ch = 32.0, 2.0, 56.0
    for r, key in enumerate(("cbis", "ol3i")):
        for c, (row, prob, truth, s_m, s_c) in enumerate(cases[key]):
            card(ax, c * (cw + gap), 1.0 + r * (ch + 3.0), cw, ch,
                 key, row, prob, truth, s_m, s_c, mans[key])

    fig.text(0.005, 1.060, "Six patients whose scan existed but never reached the model",
             fontsize=23, fontweight="bold", color=ps.INK, va="top")
    fig.text(0.005, 1.013,
             "Image-missing patients where the two calibrations disagree, sampled at even "
             "quantiles of p̂ · LAC, α = 0.1 · one seed · the faded tile is the scan the "
             "model never saw",
             fontsize=14, color=ps.INK2, va="top")
    fig.text(0.005, -0.008,
             "MC² widens exactly here: decisive at bottom right, where marginal CP "
             "confidently names the wrong label; elsewhere, caution the patient did not need.",
             fontsize=14, color=ps.INK, va="top")
    ps.save(fig, "10_case_gallery")
    for key, rows in cases.items():
        print(key, [r[0] for r in rows])


if __name__ == "__main__":
    main()
