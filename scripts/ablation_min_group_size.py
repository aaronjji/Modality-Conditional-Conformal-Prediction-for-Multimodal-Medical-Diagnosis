"""
ablation_min_group_size.py — RESEARCH_PLAN.md §7 / §4.3: min_group_size fallback sensitivity.

Groups with fewer than `min_group_size` calibration points fall back to the pooled (marginal)
threshold (src/conformal.py, ModalityConditionalConformal -- not modified here, just exercised
with different thresholds). The dropout-rate ablation never actually triggered this fallback
(even the smallest tested calibration group, n~42, stayed above the default min_group_size=20).
This ablation deliberately uses a SMALL calibration split (cal_frac=0.10) so the image-missing
group's natural size (~45, with seed-to-seed variance) straddles a range of min_group_size
thresholds, and sweeps the threshold itself to show the fallback mechanism actually working: as
min_group_size grows past the typical achieved group size, MC^2's behavior should converge
toward marginal CP's (shown as a flat reference line).

Run:
    python scripts/ablation_min_group_size.py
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
TRAIN_FRAC, CAL_FRAC = 0.65, 0.10
CAL_IMG_DROP, CAL_TAB_DROP = 0.15, 0.15
TEST_IMG_DROP, TEST_TAB_DROP = 0.5, 0.05
MIN_GROUP_SIZE_GRID = [5, 10, 20, 30, 50, 75, 100, 150]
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
            n_cal_tabonly = int((groups_cal == "tab_only").sum())

            mask_te = induce_missingness(np.ones((len(test_idx), 2)), rng,
                                          img_drop=TEST_IMG_DROP, tab_drop=TEST_TAB_DROP)
            groups_te = pattern_of(mask_te)
            test_probs = native_probs(model, img_emb[test_idx], tab[test_idx], mask_te)

            cp_m = MarginalConformal(score=SCORE, alpha=0.10, seed=seed).calibrate(cal_probs, y[cal_idx])
            sets_m = cp_m.predict_sets(test_probs)
            hist_m = size_histogram(sets_m, groups_te)["tab_only"]
            cov_m, _, _ = summarize("marginal", sets_m, y[test_idx], groups_te, 0.10)["per_group"].get(
                "tab_only", (np.nan, 0, np.nan))
            marginal_actionable = hist_m["n1"] / hist_m["n"] if hist_m["n"] else np.nan

            for mgs in MIN_GROUP_SIZE_GRID:
                cp2 = ModalityConditionalConformal(score=SCORE, alpha=0.10, seed=seed, min_group_size=mgs)
                cp2.calibrate(cal_probs, y[cal_idx], groups_cal)
                sets_2 = cp2.predict_sets(test_probs, groups_te)
                hist_2 = size_histogram(sets_2, groups_te)["tab_only"]
                cov_2, _, _ = summarize("mc2", sets_2, y[test_idx], groups_te, 0.10)["per_group"].get(
                    "tab_only", (np.nan, 0, np.nan))
                records.append(dict(
                    epochs=epochs, seed=seed, min_group_size=mgs, n_cal_tabonly=n_cal_tabonly,
                    fallback=n_cal_tabonly < mgs,
                    mc2_coverage=cov_2, mc2_actionable=hist_2["n1"] / hist_2["n"] if hist_2["n"] else np.nan,
                    marginal_coverage=cov_m, marginal_actionable=marginal_actionable,
                ))
        print(f"  epochs={epochs:3d} done  elapsed={time.time() - t0:.1f}s")

    raw = pd.DataFrame.from_records(records)
    os.makedirs("results", exist_ok=True)
    raw.to_csv("results/min_group_size_ablation_raw.csv", index=False)

    summary = (raw.groupby(["epochs", "min_group_size"])
               .agg(n_cal_tabonly_mean=("n_cal_tabonly", "mean"), fallback_rate=("fallback", "mean"),
                    mc2_coverage_mean=("mc2_coverage", "mean"), mc2_coverage_std=("mc2_coverage", "std"),
                    mc2_actionable_mean=("mc2_actionable", "mean"), mc2_actionable_std=("mc2_actionable", "std"),
                    marginal_coverage_mean=("marginal_coverage", "mean"),
                    marginal_actionable_mean=("marginal_actionable", "mean"))
               .reset_index())
    summary.to_csv("results/min_group_size_ablation_summary.csv", index=False)
    print("saved results/min_group_size_ablation_raw.csv, min_group_size_ablation_summary.csv")
    make_plot(summary)


def make_plot(summary):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    styles = {25: "-", 200: "--"}
    for epochs in REGIMES:
        d = summary[summary["epochs"] == epochs].sort_values("min_group_size")
        ls = styles[epochs]
        axes[0].plot(d["min_group_size"], d["fallback_rate"], ls, marker="o", color="tab:green",
                     label=f"{epochs} ep (mean n={d['n_cal_tabonly_mean'].iloc[0]:.0f})")
        axes[1].errorbar(d["min_group_size"], d["mc2_coverage_mean"], yerr=d["mc2_coverage_std"],
                         color="tab:blue", linestyle=ls, marker="o", label=f"MC$^2$ ({epochs} ep)")
        axes[1].plot(d["min_group_size"], d["marginal_coverage_mean"], color="tab:red", linestyle=ls,
                     marker="x", label=f"marginal ref. ({epochs} ep)")
        axes[2].errorbar(d["min_group_size"], d["mc2_actionable_mean"], yerr=d["mc2_actionable_std"],
                         color="tab:blue", linestyle=ls, marker="o", label=f"MC$^2$ ({epochs} ep)")
        axes[2].plot(d["min_group_size"], d["marginal_actionable_mean"], color="tab:red", linestyle=ls,
                     marker="x", label=f"marginal ref. ({epochs} ep)")

    axes[0].set_xlabel("min_group_size threshold")
    axes[0].set_ylabel("fallback rate (fraction of seeds)")
    axes[0].set_title("Fallback-to-marginal frequency")
    axes[0].legend(fontsize=7)

    axes[1].axhline(0.90, color="black", linestyle=":", linewidth=1)
    axes[1].set_xlabel("min_group_size threshold")
    axes[1].set_ylabel("coverage (image-missing group)")
    axes[1].set_title("Coverage vs. min_group_size")
    axes[1].legend(fontsize=7)

    axes[2].set_xlabel("min_group_size threshold")
    axes[2].set_ylabel("fraction of actionable (size-1) calls")
    axes[2].set_title("Actionability vs. min_group_size")
    axes[2].legend(fontsize=7)

    for ax in axes:
        ax.set_xscale("log")
    fig.tight_layout()
    os.makedirs("figures", exist_ok=True)
    fig.savefig("figures/min_group_size_ablation.png", dpi=150)
    print("saved figures/min_group_size_ablation.png")


if __name__ == "__main__":
    main()
