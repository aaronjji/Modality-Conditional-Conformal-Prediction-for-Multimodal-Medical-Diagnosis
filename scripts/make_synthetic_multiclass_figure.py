"""
make_synthetic_multiclass_figure.py — ONE publication figure: the synthetic multi-class
"coverage face" (marginal CP under-covers the image-missing group outright).

This is the multi-class end of the label-granularity story (RESEARCH_PLAN.md, prevalence
mechanism work): CBIS (40.8%) and OL3I (4.4%) are both binary and show the violation only
indirectly/conditionally (see scripts/ablation_prevalence.py). demo_synthetic.py's own K=6
generator shows the violation outright and unconditionally -- this script reruns that EXACT
setup (same make_synthetic/train_fusion/probs_under_mask, same K=6, same architecture) across
30 seeds and a missingness-rate sweep to get a publication-grade mean +/- 95% CI curve instead
of demo_synthetic.py's single-seed point estimate. No new method -- pure reuse.

LAC score, marginal split CP vs MC^2, alpha=0.10. Single training regime (epochs=60, demo's own
validated default -- no early-stopped/longer-trained split here, this is the synthetic-data
4-line reference point, not a regime-sensitivity study).

Run:
    python scripts/make_synthetic_multiclass_figure.py
"""

from __future__ import annotations
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from demo_synthetic import make_synthetic, train_fusion, probs_under_mask   # noqa
from data import induce_missingness, pattern_of                              # noqa
from conformal import MarginalConformal, ModalityConditionalConformal         # noqa
from metrics import summarize                                                # noqa

N_CLASSES = 6
N_TRAIN, N_CAL, N_TEST = 5000, 4000, 4000
CAL_IMG_DROP, CAL_TAB_DROP = 0.20, 0.20
TEST_TAB_DROP = 0.05
RATE_GRID = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]
EPOCHS = 60   # demo_synthetic.py's own validated default
ALPHA = 0.10
N_SEEDS = 30


def main():
    out_dir = "results/synthetic_multiclass"
    fig_dir = "figures"
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(fig_dir, exist_ok=True)

    records = []
    t0 = time.time()
    for seed in range(N_SEEDS):
        img_tr, tab_tr, y_tr = make_synthetic(N_TRAIN, N_CLASSES, seed=10_000 + seed)
        model = train_fusion(img_tr, tab_tr, y_tr, N_CLASSES, epochs=EPOCHS, seed=seed)

        img_ca, tab_ca, y_ca = make_synthetic(N_CAL, N_CLASSES, seed=20_000 + seed)
        rng = np.random.default_rng(seed)
        mask_ca = induce_missingness(np.ones((N_CAL, 2)), rng,
                                      img_drop=CAL_IMG_DROP, tab_drop=CAL_TAB_DROP)
        groups_ca = pattern_of(mask_ca)
        p_ca = probs_under_mask(model, img_ca, tab_ca, mask_ca)

        img_te, tab_te, y_te = make_synthetic(N_TEST, N_CLASSES, seed=30_000 + seed)

        for rate in RATE_GRID:
            mask_te = induce_missingness(np.ones((N_TEST, 2)), rng,
                                          img_drop=rate, tab_drop=TEST_TAB_DROP)
            groups_te = pattern_of(mask_te)
            if (groups_te == "tab_only").sum() == 0:
                continue
            p_te = probs_under_mask(model, img_te, tab_te, mask_te)

            for name, Model in [("marginal", MarginalConformal), ("mc2", ModalityConditionalConformal)]:
                cp = Model(score="lac", alpha=ALPHA, seed=seed).calibrate(p_ca, y_ca, groups_ca)
                sets = cp.predict_sets(p_te, groups_te)
                s = summarize(name, sets, y_te, groups_te, ALPHA)
                cov, n, sz = s["per_group"].get("tab_only", (np.nan, 0, np.nan))
                records.append(dict(seed=seed, rate=rate, method=name, group="tab_only",
                                     coverage=cov, n=n, set_size=sz))
        if (seed + 1) % 10 == 0 or seed == N_SEEDS - 1:
            print(f"  seed {seed:3d} done  ({seed + 1}/{N_SEEDS})  elapsed={time.time() - t0:.1f}s")

    raw = pd.DataFrame.from_records(records)
    raw.to_csv(os.path.join(out_dir, "coverage_sweep_raw.csv"), index=False)

    def sem95(x):
        x = np.asarray(x)
        return 1.96 * x.std(ddof=1) / np.sqrt(len(x))

    summary = (raw.groupby(["method", "rate", "group"])
               .agg(coverage_mean=("coverage", "mean"),
                    coverage_ci95=("coverage", sem95),
                    set_size_mean=("set_size", "mean"),
                    n_mean=("n", "mean"), n_seeds=("coverage", "count"))
               .reset_index())
    summary.to_csv(os.path.join(out_dir, "coverage_sweep_summary.csv"), index=False)
    print(f"saved {out_dir}/coverage_sweep_raw.csv, coverage_sweep_summary.csv")

    make_plot(summary, fig_dir)

    lo, hi = summary["rate"].min(), summary["rate"].max()
    for rate in [lo, hi]:
        sub = summary[summary["rate"] == rate]
        m = sub[sub["method"] == "marginal"].iloc[0]
        c2 = sub[sub["method"] == "mc2"].iloc[0]
        print(f"rate={rate:.1f}  marginal={m['coverage_mean']:.3f}+/-{m['coverage_ci95']:.3f}  "
              f"mc2={c2['coverage_mean']:.3f}+/-{c2['coverage_ci95']:.3f}")


def make_plot(summary, fig_dir):
    import matplotlib.pyplot as plt

    target = 1 - ALPHA
    colors = {"marginal": "tab:red", "mc2": "tab:blue"}
    labels = {"marginal": "Marginal split CP", "mc2": "MC$^2$ (ours)"}

    fig, ax = plt.subplots(figsize=(6, 4.5))
    for method in ["marginal", "mc2"]:
        d = summary[summary["method"] == method].sort_values("rate")
        ax.plot(d["rate"], d["coverage_mean"], "-o", color=colors[method], label=labels[method])
        ax.fill_between(d["rate"], d["coverage_mean"] - d["coverage_ci95"],
                         d["coverage_mean"] + d["coverage_ci95"], color=colors[method], alpha=0.15)
    ax.axhline(target, color="black", linestyle="--", linewidth=1, label=f"target = {target:.2f}")
    ax.set_xlabel("test-time image-missingness rate")
    ax.set_ylabel("coverage (image-missing group)")
    ax.set_title("Coverage on the image-missing subgroup vs. missingness rate")
    ax.legend(fontsize=8)
    ax.set_ylim(0, 1.05)
    fig.tight_layout()
    out_path = os.path.join(fig_dir, "synthetic_multiclass_coverage.png")
    fig.savefig(out_path, dpi=150)
    print(f"saved {out_path}")


if __name__ == "__main__":
    main()
