"""
ablation_alpha_sweep.py — RESEARCH_PLAN.md §7: alpha sweep.

Varies the target miscoverage rate alpha (target coverage = 1 - alpha) and checks that MC^2
holds ~target coverage on the image-missing group at every level, while marginal CP's behavior
(degenerate in the longer-trained regime, conservative-but-less-actionable in the early-stopped
regime) is not an artifact of the specific alpha=0.10 used in the headline. Training doesn't
depend on alpha, so each (regime, seed) trains once and is recalibrated at every alpha.

Run:
    python scripts/ablation_alpha_sweep.py
"""

from __future__ import annotations
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from data import load_cbis_ddsm, induce_missingness, pattern_of   # noqa
from conformal import MarginalConformal, ModalityConditionalConformal   # noqa
from metrics import summarize                                            # noqa
sys.path.insert(0, os.path.dirname(__file__))
from run_coverage_sweep import train_one_seed, native_probs, size_histogram   # noqa

REGIMES = [25, 200]
N_SEEDS = 30
TRAIN_FRAC, CAL_FRAC = 0.50, 0.25
CAL_IMG_DROP, CAL_TAB_DROP = 0.20, 0.20
TEST_IMG_DROP, TEST_TAB_DROP = 0.5, 0.05
ALPHA_GRID = [0.05, 0.10, 0.15, 0.20]
MIN_GROUP_SIZE = 20
SCORE = "lac"


def main():
    img_emb, tab, y, _ = load_cbis_ddsm("data/processed/cbis_ddsm/img_emb.npy",
                                         "data/processed/cbis_ddsm/manifest.csv")
    patient_id = pd.read_csv("data/processed/cbis_ddsm/manifest.csv")["patient_id"].to_numpy()

    records = []
    t0 = time.time()
    for epochs in REGIMES:
        for seed in range(N_SEEDS):
            model, train_idx, cal_idx, test_idx, _, _ = train_one_seed(
                img_emb, tab, y, patient_id, seed, TRAIN_FRAC, CAL_FRAC,
                hidden=128, p_drop=0.3, epochs=epochs, lr=1e-3, weight_decay=1e-4)
            rng = np.random.default_rng(seed)
            mask_cal = induce_missingness(np.ones((len(cal_idx), 2)), rng,
                                           img_drop=CAL_IMG_DROP, tab_drop=CAL_TAB_DROP)
            groups_cal = pattern_of(mask_cal)
            cal_probs = native_probs(model, img_emb[cal_idx], tab[cal_idx], mask_cal)

            mask_te = induce_missingness(np.ones((len(test_idx), 2)), rng,
                                          img_drop=TEST_IMG_DROP, tab_drop=TEST_TAB_DROP)
            groups_te = pattern_of(mask_te)
            test_probs = native_probs(model, img_emb[test_idx], tab[test_idx], mask_te)

            for alpha in ALPHA_GRID:
                cp = MarginalConformal(score=SCORE, alpha=alpha, seed=seed).calibrate(cal_probs, y[cal_idx])
                sets_m = cp.predict_sets(test_probs)
                hist_m = size_histogram(sets_m, groups_te)["tab_only"]
                cov_m, _, _ = summarize("marginal", sets_m, y[test_idx], groups_te, alpha)["per_group"].get(
                    "tab_only", (np.nan, 0, np.nan))

                cp2 = ModalityConditionalConformal(score=SCORE, alpha=alpha, seed=seed,
                                                    min_group_size=MIN_GROUP_SIZE)
                cp2.calibrate(cal_probs, y[cal_idx], groups_cal)
                sets_2 = cp2.predict_sets(test_probs, groups_te)
                hist_2 = size_histogram(sets_2, groups_te)["tab_only"]
                cov_2, _, _ = summarize("mc2", sets_2, y[test_idx], groups_te, alpha)["per_group"].get(
                    "tab_only", (np.nan, 0, np.nan))

                records.append(dict(
                    epochs=epochs, seed=seed, alpha=alpha,
                    marginal_coverage=cov_m, mc2_coverage=cov_2,
                    marginal_actionable=hist_m["n1"] / hist_m["n"] if hist_m["n"] else np.nan,
                    mc2_actionable=hist_2["n1"] / hist_2["n"] if hist_2["n"] else np.nan,
                ))
        print(f"  epochs={epochs:3d} done  elapsed={time.time() - t0:.1f}s")

    raw = pd.DataFrame.from_records(records)
    os.makedirs("results", exist_ok=True)
    raw.to_csv("results/alpha_sweep_ablation_raw.csv", index=False)

    summary = (raw.groupby(["epochs", "alpha"])
               .agg(marginal_coverage_mean=("marginal_coverage", "mean"),
                    marginal_coverage_std=("marginal_coverage", "std"),
                    mc2_coverage_mean=("mc2_coverage", "mean"), mc2_coverage_std=("mc2_coverage", "std"),
                    marginal_actionable_mean=("marginal_actionable", "mean"),
                    mc2_actionable_mean=("mc2_actionable", "mean"), mc2_actionable_std=("mc2_actionable", "std"))
               .reset_index())
    summary.to_csv("results/alpha_sweep_ablation_summary.csv", index=False)
    print("saved results/alpha_sweep_ablation_raw.csv, alpha_sweep_ablation_summary.csv")
    make_plot(summary)


def make_plot(summary):
    import matplotlib.pyplot as plt
    from plot_style import apply_paper_style  # noqa

    apply_paper_style()
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    # Method differs by color+marker (x=marginal, o=MC^2); regime differs by linestyle.
    styles = {25: "-", 200: "--"}
    for epochs in REGIMES:
        d = summary[summary["epochs"] == epochs].sort_values("alpha")
        ls = styles[epochs]
        target = 1 - d["alpha"]
        axes[0].plot(d["alpha"], target, "k:", linewidth=1.5)
        axes[0].errorbar(d["alpha"], d["marginal_coverage_mean"], yerr=d["marginal_coverage_std"],
                         color="tab:red", linestyle=ls, marker="x", markersize=10, markeredgewidth=2.5,
                         label=f"marginal ({epochs} ep)")
        axes[0].errorbar(d["alpha"], d["mc2_coverage_mean"], yerr=d["mc2_coverage_std"],
                         color="tab:blue", linestyle=ls, marker="o", label=f"MC$^2$ ({epochs} ep)")
        axes[1].plot(d["alpha"], d["marginal_actionable_mean"], color="tab:red", linestyle=ls,
                     marker="x", markersize=10, markeredgewidth=2.5, label=f"marginal ({epochs} ep)")
        axes[1].errorbar(d["alpha"], d["mc2_actionable_mean"], yerr=summary[summary["epochs"] == epochs]
                         .sort_values("alpha")["mc2_actionable_std"], color="tab:blue", linestyle=ls,
                         marker="o", label=f"MC$^2$ ({epochs} ep)")

    axes[0].set_xlabel(r"$\alpha$")
    axes[0].set_ylabel("coverage (image-missing group)")
    axes[0].set_title(r"Coverage vs. $\alpha$ (dotted = target $1-\alpha$)")
    axes[0].legend()

    axes[1].set_xlabel(r"$\alpha$")
    axes[1].set_ylabel("fraction of actionable (size-1) calls")
    axes[1].set_title(r"Actionability vs. $\alpha$")
    axes[1].legend()

    fig.tight_layout()
    os.makedirs("figures", exist_ok=True)
    fig.savefig("figures/alpha_sweep_ablation.png", dpi=150)
    print("saved figures/alpha_sweep_ablation.png")


if __name__ == "__main__":
    main()
