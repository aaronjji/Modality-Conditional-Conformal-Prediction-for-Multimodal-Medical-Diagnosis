"""
ablation_cal_group_size.py — mechanism check: does APS's actionability reversal vs. LAC
(see scripts/compare_scores.py) shrink as the image-missing calibration group grows, or is it
structural regardless of n?

Pre-registered grid (fixed before running, NOT adjusted after seeing results): target image-missing
(tab_only) calibration-group sizes of ~150 / ~500 / ~1500 / ~2100. The last point is the maximum
achievable given CBIS-DDSM's total size (3567 cases) with test_frac held fixed at 0.25 -- the
original ~4000 target is mathematically infeasible on this dataset, so this grid point is the
computed ceiling, not a result-driven substitute. Each grid point fixes (train_frac, cal_frac,
cal_img_drop, cal_tab_drop) to hit its target; test-set construction (test_frac=0.25, test
img_drop=0.5, test_tab_drop=0.05) is IDENTICAL across all grid points so only calibration-group
size varies. Training happens once per (grid point, regime, seed); both LAC and APS are scored
off the same trained model and calibration/test masks (no separate retraining per score).

Reports the full curve regardless of outcome -- this is a mechanism check, not a result search.

Run:
    python scripts/ablation_cal_group_size.py
"""

from __future__ import annotations
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from data import load_cbis_ddsm, patient_grouped_split, induce_missingness, pattern_of   # noqa
from conformal import MarginalConformal, ModalityConditionalConformal                      # noqa
from metrics import summarize                                                             # noqa
sys.path.insert(0, os.path.dirname(__file__))
from run_coverage_sweep import train_one_seed, native_probs, size_histogram                # noqa

GRID = [
    dict(label="~150", train_frac=0.50, cal_frac=0.25, cal_img_drop=0.20, cal_tab_drop=0.20),
    dict(label="~500", train_frac=0.50, cal_frac=0.25, cal_img_drop=0.60, cal_tab_drop=0.05),
    dict(label="~1500", train_frac=0.20, cal_frac=0.55, cal_img_drop=0.85, cal_tab_drop=0.05),
    dict(label="~2100 (max)", train_frac=0.10, cal_frac=0.65, cal_img_drop=0.95, cal_tab_drop=0.05),
]
REGIMES = [25, 200]
SCORES = ["lac", "aps"]
TEST_IMG_DROP, TEST_TAB_DROP = 0.5, 0.05
N_SEEDS = 30


def main():
    img_emb, tab, y, _ = load_cbis_ddsm("data/processed/cbis_ddsm/img_emb.npy",
                                         "data/processed/cbis_ddsm/manifest.csv")
    patient_id = pd.read_csv("data/processed/cbis_ddsm/manifest.csv")["patient_id"].to_numpy()

    records = []
    t0 = time.time()
    for gp in GRID:
        for epochs in REGIMES:
            for seed in range(N_SEEDS):
                model, train_idx, cal_idx, test_idx, _, _ = train_one_seed(
                    img_emb, tab, y, patient_id, seed, gp["train_frac"], gp["cal_frac"],
                    hidden=128, p_drop=0.3, epochs=epochs, lr=1e-3, weight_decay=1e-4)

                rng = np.random.default_rng(seed)
                mask_cal = induce_missingness(np.ones((len(cal_idx), 2)), rng,
                                               img_drop=gp["cal_img_drop"], tab_drop=gp["cal_tab_drop"])
                groups_cal = pattern_of(mask_cal)
                cal_probs = native_probs(model, img_emb[cal_idx], tab[cal_idx], mask_cal)
                n_cal_tabonly = int((groups_cal == "tab_only").sum())

                mask_te = induce_missingness(np.ones((len(test_idx), 2)), rng,
                                              img_drop=TEST_IMG_DROP, tab_drop=TEST_TAB_DROP)
                groups_te = pattern_of(mask_te)
                test_probs = native_probs(model, img_emb[test_idx], tab[test_idx], mask_te)

                for score in SCORES:
                    cp = MarginalConformal(score=score, alpha=0.10, seed=seed).calibrate(
                        cal_probs, y[cal_idx])
                    sets_m = cp.predict_sets(test_probs)
                    hist_m = size_histogram(sets_m, groups_te)["tab_only"]
                    s_m = summarize("marginal", sets_m, y[test_idx], groups_te, 0.10)

                    cp2 = ModalityConditionalConformal(score=score, alpha=0.10, seed=seed,
                                                        min_group_size=20)
                    cp2.calibrate(cal_probs, y[cal_idx], groups_cal)
                    sets_2 = cp2.predict_sets(test_probs, groups_te)
                    hist_2 = size_histogram(sets_2, groups_te)["tab_only"]
                    s_2 = summarize("mc2", sets_2, y[test_idx], groups_te, 0.10)

                    cov_m, _, _ = s_m["per_group"].get("tab_only", (np.nan, 0, np.nan))
                    cov_2, _, _ = s_2["per_group"].get("tab_only", (np.nan, 0, np.nan))
                    records.append(dict(
                        grid_label=gp["label"], epochs=epochs, score=score, seed=seed,
                        n_cal_tabonly=n_cal_tabonly,
                        marginal_actionable=hist_m["n1"] / hist_m["n"] if hist_m["n"] else np.nan,
                        mc2_actionable=hist_2["n1"] / hist_2["n"] if hist_2["n"] else np.nan,
                        marginal_coverage=cov_m, mc2_coverage=cov_2,
                    ))
            print(f"  grid={gp['label']:12s} epochs={epochs:3d} done  elapsed={time.time() - t0:.1f}s")

    raw = pd.DataFrame.from_records(records)
    raw["actionability_gap"] = raw["mc2_actionable"] - raw["marginal_actionable"]
    os.makedirs("results", exist_ok=True)
    raw.to_csv("results/cal_group_size_ablation_raw.csv", index=False)

    summary = (raw.groupby(["grid_label", "epochs", "score"])
               .agg(n_cal_tabonly_mean=("n_cal_tabonly", "mean"),
                    actionability_gap_mean=("actionability_gap", "mean"),
                    actionability_gap_std=("actionability_gap", "std"),
                    marginal_actionable_mean=("marginal_actionable", "mean"),
                    mc2_actionable_mean=("mc2_actionable", "mean"),
                    marginal_coverage_mean=("marginal_coverage", "mean"),
                    mc2_coverage_mean=("mc2_coverage", "mean"))
               .reset_index())
    summary.to_csv("results/cal_group_size_ablation_summary.csv", index=False)
    print("\nsaved results/cal_group_size_ablation_raw.csv, cal_group_size_ablation_summary.csv")

    make_plot(summary)


def make_plot(summary):
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7, 5))
    styles = {("lac", 25): ("tab:blue", "-"), ("lac", 200): ("tab:blue", "--"),
              ("aps", 25): ("tab:red", "-"), ("aps", 200): ("tab:red", "--")}
    labels = {("lac", 25): "LAC, early-stopped", ("lac", 200): "LAC, longer-trained",
              ("aps", 25): "APS, early-stopped", ("aps", 200): "APS, longer-trained"}
    grid_order = [g["label"] for g in GRID]

    for score in SCORES:
        for epochs in REGIMES:
            d = summary[(summary["score"] == score) & (summary["epochs"] == epochs)].copy()
            d["order"] = d["grid_label"].map({g: i for i, g in enumerate(grid_order)})
            d = d.sort_values("order")
            color, ls = styles[(score, epochs)]
            ax.errorbar(d["n_cal_tabonly_mean"], d["actionability_gap_mean"],
                        yerr=d["actionability_gap_std"], color=color, linestyle=ls, marker="o",
                        label=labels[(score, epochs)], capsize=3)

    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_xscale("log")
    ax.set_xlabel("achieved image-missing calibration-group size (log scale)")
    ax.set_ylabel("actionability gap  (MC$^2$ - marginal)")
    ax.set_title("Does MC$^2$'s actionability advantage depend on calibration-group size?")
    ax.legend(fontsize=8)
    fig.tight_layout()
    os.makedirs("figures", exist_ok=True)
    fig.savefig("figures/cal_group_size_ablation.png", dpi=150)
    print("saved figures/cal_group_size_ablation.png")


if __name__ == "__main__":
    main()
