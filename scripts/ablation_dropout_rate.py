"""
ablation_dropout_rate.py — RESEARCH_PLAN.md §7: calibration-set composition (dropout rate used
to populate modality-availability groups).

RESEARCH_PLAN §4.3's "practical crux": MC^2 needs calibration data in every pattern seen at test
time, constructed by applying modality dropout to the calibration split. This sweeps the
symmetric calibration dropout rate d (cal_img_drop = cal_tab_drop = d) and reports, for the
image-missing (tab_only) group: achieved calibration-group size, how often the min_group_size=20
fallback to the pooled threshold triggers, and downstream coverage/actionability. Train/cal/test
fractions are held at the headline 50/25/25 (only the dropout rate varies) -- a cleaner, single-
variable version of the size-vs-composition-confounded ablation_cal_group_size.py mechanism check.

Test-set construction is fixed (img_drop=0.5, tab_drop=0.05) across the whole sweep. LAC score
(per the LAC/APS scoping decision), both training regimes.

Run:
    python scripts/ablation_dropout_rate.py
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

DROPOUT_GRID = [0.05, 0.10, 0.20, 0.30, 0.40, 0.50]
REGIMES = [25, 200]
N_SEEDS = 30
TRAIN_FRAC, CAL_FRAC = 0.50, 0.25
TEST_IMG_DROP, TEST_TAB_DROP = 0.5, 0.05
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
            mask_te = induce_missingness(np.ones((len(test_idx), 2)), rng,
                                          img_drop=TEST_IMG_DROP, tab_drop=TEST_TAB_DROP)
            groups_te = pattern_of(mask_te)
            test_probs = native_probs(model, img_emb[test_idx], tab[test_idx], mask_te)

            for d in DROPOUT_GRID:
                mask_cal = induce_missingness(np.ones((len(cal_idx), 2)), rng, img_drop=d, tab_drop=d)
                groups_cal = pattern_of(mask_cal)
                cal_probs = native_probs(model, img_emb[cal_idx], tab[cal_idx], mask_cal)
                n_cal_tabonly = int((groups_cal == "tab_only").sum())
                fallback = n_cal_tabonly < MIN_GROUP_SIZE

                cp = MarginalConformal(score=SCORE, alpha=0.10, seed=seed).calibrate(cal_probs, y[cal_idx])
                sets_m = cp.predict_sets(test_probs)
                hist_m = size_histogram(sets_m, groups_te)["tab_only"]
                cov_m, _, _ = summarize("marginal", sets_m, y[test_idx], groups_te, 0.10)["per_group"].get(
                    "tab_only", (np.nan, 0, np.nan))

                cp2 = ModalityConditionalConformal(score=SCORE, alpha=0.10, seed=seed,
                                                    min_group_size=MIN_GROUP_SIZE)
                cp2.calibrate(cal_probs, y[cal_idx], groups_cal)
                sets_2 = cp2.predict_sets(test_probs, groups_te)
                hist_2 = size_histogram(sets_2, groups_te)["tab_only"]
                cov_2, _, _ = summarize("mc2", sets_2, y[test_idx], groups_te, 0.10)["per_group"].get(
                    "tab_only", (np.nan, 0, np.nan))

                records.append(dict(
                    epochs=epochs, seed=seed, dropout=d, n_cal_tabonly=n_cal_tabonly, fallback=fallback,
                    marginal_coverage=cov_m, mc2_coverage=cov_2,
                    marginal_actionable=hist_m["n1"] / hist_m["n"] if hist_m["n"] else np.nan,
                    mc2_actionable=hist_2["n1"] / hist_2["n"] if hist_2["n"] else np.nan,
                ))
        print(f"  epochs={epochs:3d} done  elapsed={time.time() - t0:.1f}s")

    raw = pd.DataFrame.from_records(records)
    os.makedirs("results", exist_ok=True)
    raw.to_csv("results/dropout_rate_ablation_raw.csv", index=False)

    summary = (raw.groupby(["epochs", "dropout"])
               .agg(n_cal_tabonly_mean=("n_cal_tabonly", "mean"),
                    fallback_rate=("fallback", "mean"),
                    marginal_coverage_mean=("marginal_coverage", "mean"),
                    mc2_coverage_mean=("mc2_coverage", "mean"),
                    marginal_actionable_mean=("marginal_actionable", "mean"),
                    marginal_actionable_std=("marginal_actionable", "std"),
                    mc2_actionable_mean=("mc2_actionable", "mean"),
                    mc2_actionable_std=("mc2_actionable", "std"))
               .reset_index())
    summary.to_csv("results/dropout_rate_ablation_summary.csv", index=False)
    print("saved results/dropout_rate_ablation_raw.csv, dropout_rate_ablation_summary.csv")
    make_plot(summary)


def make_plot(summary):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    styles = {25: "-", 200: "--"}
    for epochs in REGIMES:
        d = summary[summary["epochs"] == epochs].sort_values("dropout")
        ls = styles[epochs]
        axes[0].errorbar(d["dropout"], d["marginal_actionable_mean"], yerr=d["marginal_actionable_std"],
                         color="tab:red", linestyle=ls, marker="o",
                         label=f"Marginal split CP ({epochs} ep)")
        axes[0].errorbar(d["dropout"], d["mc2_actionable_mean"], yerr=d["mc2_actionable_std"],
                         color="tab:blue", linestyle=ls, marker="o",
                         label=f"MC$^2$ ({epochs} ep)")
        axes[1].plot(d["dropout"], d["n_cal_tabonly_mean"], color="tab:green", linestyle=ls, marker="o",
                     label=f"achieved n ({epochs} ep)")
    axes[1].axhline(MIN_GROUP_SIZE, color="black", linestyle=":", linewidth=1, label="min_group_size=20")

    axes[0].set_xlabel("calibration dropout rate (img = tab)")
    axes[0].set_ylabel("fraction of actionable (size-1) calls")
    axes[0].set_title("Actionability vs. calibration dropout rate")
    axes[0].set_ylim(0, 1.0)
    axes[0].legend(fontsize=7)

    axes[1].set_xlabel("calibration dropout rate (img = tab)")
    axes[1].set_ylabel("achieved image-missing calibration-group size")
    axes[1].set_title("Calibration-group size vs. dropout rate")
    axes[1].legend(fontsize=8)

    fig.tight_layout()
    os.makedirs("figures", exist_ok=True)
    fig.savefig("figures/dropout_rate_ablation.png", dpi=150)
    print("saved figures/dropout_rate_ablation.png")


if __name__ == "__main__":
    main()
