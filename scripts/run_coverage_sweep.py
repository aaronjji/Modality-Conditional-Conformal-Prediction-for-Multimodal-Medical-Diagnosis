"""
run_coverage_sweep.py — the headline experiment.

For a grid of test-time image-missingness rates, compares three calibration strategies on
CBIS-DDSM:
  1. Marginal split CP            -- ignores modality availability (breaks under missingness)
  2. MC^2 (ours)                  -- Mondrian-calibrated per modality-availability pattern
  3. Imputation + marginal CP     -- impute the missing modality (train-mean), then marginal CP
                                      (shows a "fixed" predictor doesn't fix the guarantee)

Repeats over many seeds, each redrawing BOTH the patient-grouped train/cal/test split (so the
FusionMLP itself is retrained per seed) AND the calibration/test missingness masks, then
reports mean +/- spread across seeds per modality pattern. This matters because the small
modality groups (e.g. img_only) are exactly where calibration variance is largest.

For binary classification, mean prediction-set size conflates "abstain on both classes" (size 2)
with the rare empty-set case (size 0), so we also track and report the actionable rate (fraction
of cases given a confident, single-class call) per group -- the primary informativeness metric.

--score {lac,aps} selects the non-conformity score; --dedup_patients subsamples one row per
patient per seed as a same-patient-correlation sensitivity check (CBIS-DDSM patients contribute
multiple rows -- both views, multiple lesions).

Outputs:
  results/coverage_sweep_raw.csv        long-form per (seed, rate, method, group) results
  results/coverage_sweep_summary.csv     aggregated mean/std across seeds
  figures/coverage_curve.png             coverage vs rate, image-missing group
  figures/set_size_curve.png             avg set size vs rate
  figures/actionable_rate_curve.png      primary efficiency metric: actionable-call rate vs rate
  figures/worst_group_gap_curve.png      worst-group |coverage - target| vs rate
  figures/per_group_table.png            per-group coverage/actionable-rate/set-size table

Run:
    python scripts/run_coverage_sweep.py
"""

from __future__ import annotations
import argparse
import os
import sys
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from data import load_cbis_ddsm, patient_grouped_split, induce_missingness, pattern_of   # noqa
from fusion import FusionMLP, softmax_np                                                  # noqa
from conformal import MarginalConformal, ModalityConditionalConformal                      # noqa
from metrics import summarize                                                             # noqa

GROUP_ORDER = ["both", "img_only", "tab_only"]


def dedup_one_per_patient(img_emb, tab, y, patient_id, rng):
    """Subsample exactly one row per patient -- sensitivity check for whether same-patient
    correlation (CBIS-DDSM patients contribute multiple rows: both views, multiple lesions)
    materially affects per-group coverage."""
    df = pd.DataFrame({"patient_id": patient_id, "row": np.arange(len(patient_id))})
    chosen = df.groupby("patient_id")["row"].apply(lambda rows: rng.choice(rows.to_numpy())).to_numpy()
    return img_emb[chosen], tab[chosen], y[chosen], patient_id[chosen]


def train_one_seed(img_emb, tab, y, patient_id, seed, train_frac, cal_frac, hidden, p_drop,
                    epochs, lr, weight_decay):
    train_idx, cal_idx, test_idx = patient_grouped_split(patient_id, y, train_frac, cal_frac, seed=seed)
    torch.manual_seed(seed)
    model = FusionMLP(img_emb.shape[1], tab.shape[1], n_classes=2, hidden=hidden, p_drop=p_drop)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    Xi = torch.tensor(img_emb[train_idx])
    Xt = torch.tensor(tab[train_idx])
    Y = torch.tensor(y[train_idx].astype(np.int64))
    model.train()
    for _ in range(epochs):
        opt.zero_grad()
        m = model.sample_dropout_mask(len(Y), Xi.device)
        loss = nn.functional.cross_entropy(model(Xi, Xt, m), Y)
        loss.backward()
        opt.step()
    model.eval()
    img_mean = img_emb[train_idx].mean(axis=0)
    tab_mean = tab[train_idx].mean(axis=0)
    return model, train_idx, cal_idx, test_idx, img_mean, tab_mean


def native_probs(model, img, tab, mask):
    with torch.no_grad():
        logits = model(torch.tensor(img), torch.tensor(tab), torch.tensor(mask.astype(np.float32)))
    return softmax_np(logits.numpy())


def imputed_probs(model, img, tab, mask, img_mean, tab_mean):
    """Impute the missing modality with the train-set mean, then feed the model mask=[1,1]
    (i.e. pretend complete) -- the 'fix the predictor, not the guarantee' baseline."""
    img_imp = np.where(mask[:, [0]] > 0, img, img_mean[None, :])
    tab_imp = np.where(mask[:, [1]] > 0, tab, tab_mean[None, :])
    full_mask = np.ones_like(mask, dtype=np.float32)
    return native_probs(model, img_imp, tab_imp, full_mask)


def size_histogram(sets, groups):
    """Per-group counts of prediction-set size 0 (empty) / 1 (confident, actionable) / 2 (abstain).
    Binary classification only: avg_set_size = n1/n + 2*n2/n, so this disambiguates abstention
    from emptiness, which mean set size alone cannot."""
    sizes = sets.sum(axis=1)
    out = {}
    for g in np.unique(groups):
        sel = groups == g
        n = int(sel.sum())
        out[g] = {
            "n0": int((sizes[sel] == 0).sum()),
            "n1": int((sizes[sel] == 1).sum()),
            "n2": int((sizes[sel] == 2).sum()),
            "n": n,
        }
    return out


def run_methods(cal_probs_native, cal_probs_imputed, cal_y, cal_groups,
                 test_probs_native, test_probs_imputed, test_y, test_groups,
                 score, alpha, min_group_size, seed):
    rows = []
    cp = MarginalConformal(score=score, alpha=alpha, seed=seed).calibrate(cal_probs_native, cal_y)
    sets = cp.predict_sets(test_probs_native)
    rows.append(("marginal", summarize("marginal", sets, test_y, test_groups, alpha),
                 size_histogram(sets, test_groups)))

    cp = ModalityConditionalConformal(score=score, alpha=alpha, seed=seed, min_group_size=min_group_size)
    cp.calibrate(cal_probs_native, cal_y, cal_groups)
    sets = cp.predict_sets(test_probs_native, test_groups)
    rows.append(("mc2", summarize("mc2", sets, test_y, test_groups, alpha),
                 size_histogram(sets, test_groups)))

    cp = MarginalConformal(score=score, alpha=alpha, seed=seed).calibrate(cal_probs_imputed, cal_y)
    sets = cp.predict_sets(test_probs_imputed)
    rows.append(("imputation_marginal", summarize("imputation_marginal", sets, test_y, test_groups, alpha),
                 size_histogram(sets, test_groups)))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--emb_path", default="data/processed/cbis_ddsm/img_emb.npy")
    ap.add_argument("--manifest_path", default="data/processed/cbis_ddsm/manifest.csv")
    ap.add_argument("--out_dir", default="results")
    ap.add_argument("--fig_dir", default="figures")
    ap.add_argument("--n_seeds", type=int, default=30)
    ap.add_argument("--seed_offset", type=int, default=0)
    ap.add_argument("--alpha", type=float, default=0.10)
    ap.add_argument("--score", default="lac", choices=["lac", "aps"])
    ap.add_argument("--min_group_size", type=int, default=20)
    ap.add_argument("--train_frac", type=float, default=0.5)
    ap.add_argument("--cal_frac", type=float, default=0.25)
    ap.add_argument("--cal_img_drop", type=float, default=0.20)
    ap.add_argument("--cal_tab_drop", type=float, default=0.20)
    ap.add_argument("--test_tab_drop", type=float, default=0.05)
    ap.add_argument("--rate_grid", type=float, nargs="+",
                     default=[0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8])
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--p_drop", type=float, default=0.3)
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight_decay", type=float, default=1e-4)
    ap.add_argument("--dedup_patients", action="store_true",
                     help="subsample one row per patient per seed (sensitivity check)")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    os.makedirs(args.fig_dir, exist_ok=True)

    img_emb_full, tab_full, y_full, _ = load_cbis_ddsm(args.emb_path, args.manifest_path)
    patient_id_full = pd.read_csv(args.manifest_path)["patient_id"].to_numpy()

    records = []
    t0 = time.time()
    for s in range(args.n_seeds):
        seed = args.seed_offset + s
        rng = np.random.default_rng(seed)

        if args.dedup_patients:
            img_emb, tab, y, patient_id = dedup_one_per_patient(img_emb_full, tab_full, y_full,
                                                                  patient_id_full, rng)
        else:
            img_emb, tab, y, patient_id = img_emb_full, tab_full, y_full, patient_id_full

        model, train_idx, cal_idx, test_idx, img_mean, tab_mean = train_one_seed(
            img_emb, tab, y, patient_id, seed, args.train_frac, args.cal_frac,
            args.hidden, args.p_drop, args.epochs, args.lr, args.weight_decay)

        mask_cal = induce_missingness(np.ones((len(cal_idx), 2)), rng,
                                       img_drop=args.cal_img_drop, tab_drop=args.cal_tab_drop)
        groups_cal = pattern_of(mask_cal)
        cal_probs_native = native_probs(model, img_emb[cal_idx], tab[cal_idx], mask_cal)
        cal_probs_imputed = imputed_probs(model, img_emb[cal_idx], tab[cal_idx], mask_cal, img_mean, tab_mean)

        for rate in args.rate_grid:
            mask_te = induce_missingness(np.ones((len(test_idx), 2)), rng,
                                          img_drop=rate, tab_drop=args.test_tab_drop)
            groups_te = pattern_of(mask_te)
            test_probs_native = native_probs(model, img_emb[test_idx], tab[test_idx], mask_te)
            test_probs_imputed = imputed_probs(model, img_emb[test_idx], tab[test_idx], mask_te, img_mean, tab_mean)

            results = run_methods(cal_probs_native, cal_probs_imputed, y[cal_idx], groups_cal,
                                   test_probs_native, test_probs_imputed, y[test_idx], groups_te,
                                   args.score, args.alpha, args.min_group_size, seed)
            for method, s_dict, hist in results:
                for g, (cov, n, sz) in s_dict["per_group"].items():
                    h = hist[g]
                    records.append(dict(seed=seed, rate=rate, method=method, group=g,
                                         coverage=cov, n=n, set_size=sz,
                                         actionable_rate=h["n1"] / h["n"] if h["n"] else np.nan,
                                         abstain_rate=h["n2"] / h["n"] if h["n"] else np.nan,
                                         empty_rate=h["n0"] / h["n"] if h["n"] else np.nan,
                                         marginal_coverage=s_dict["marginal_coverage"],
                                         worst_group_gap=s_dict["worst_group_gap"]))
        print(f"  seed {seed:3d} done  ({s + 1}/{args.n_seeds})  elapsed={time.time() - t0:.1f}s")

    raw = pd.DataFrame.from_records(records)
    raw.to_csv(os.path.join(args.out_dir, "coverage_sweep_raw.csv"), index=False)

    summary = (raw.groupby(["method", "rate", "group"])
               .agg(coverage_mean=("coverage", "mean"), coverage_std=("coverage", "std"),
                    set_size_mean=("set_size", "mean"), set_size_std=("set_size", "std"),
                    actionable_rate_mean=("actionable_rate", "mean"),
                    actionable_rate_std=("actionable_rate", "std"),
                    abstain_rate_mean=("abstain_rate", "mean"),
                    n_mean=("n", "mean"), n_seeds=("coverage", "count"))
               .reset_index())
    summary.to_csv(os.path.join(args.out_dir, "coverage_sweep_summary.csv"), index=False)

    overall = (raw.drop_duplicates(["seed", "rate", "method"])
               .groupby(["method", "rate"])
               .agg(marginal_coverage_mean=("marginal_coverage", "mean"),
                    marginal_coverage_std=("marginal_coverage", "std"),
                    worst_group_gap_mean=("worst_group_gap", "mean"),
                    worst_group_gap_std=("worst_group_gap", "std"))
               .reset_index())
    overall.to_csv(os.path.join(args.out_dir, "coverage_sweep_overall.csv"), index=False)

    print(f"\nsaved: {args.out_dir}/coverage_sweep_raw.csv, coverage_sweep_summary.csv, coverage_sweep_overall.csv")
    make_plots(summary, overall, args)


def make_plots(summary, overall, args):
    import matplotlib.pyplot as plt

    target = 1 - args.alpha
    colors = {"marginal": "tab:red", "mc2": "tab:blue", "imputation_marginal": "tab:orange"}
    labels = {"marginal": "Marginal split CP", "mc2": "MC$^2$ (ours)",
              "imputation_marginal": "Imputation + marginal CP"}

    # --- Figure 1: headline coverage curve, image-missing group ("tab_only") ---
    fig, ax = plt.subplots(figsize=(6, 4.5))
    sub = summary[summary["group"] == "tab_only"]
    for method in ["marginal", "mc2", "imputation_marginal"]:
        d = sub[sub["method"] == method].sort_values("rate")
        ax.plot(d["rate"], d["coverage_mean"], "-o", color=colors[method], label=labels[method])
        ax.fill_between(d["rate"], d["coverage_mean"] - d["coverage_std"],
                         d["coverage_mean"] + d["coverage_std"], color=colors[method], alpha=0.15)
    ax.axhline(target, color="black", linestyle="--", linewidth=1, label=f"target = {target:.2f}")
    ax.set_xlabel("test-time image-missingness rate")
    ax.set_ylabel("coverage (image-missing group)")
    ax.set_title("Coverage on the image-missing subgroup vs. missingness rate")
    ax.legend(fontsize=8)
    ax.set_ylim(0, 1.05)
    fig.tight_layout()
    fig.savefig(os.path.join(args.fig_dir, "coverage_curve.png"), dpi=150)
    plt.close(fig)

    # --- Figure 2: efficiency (avg set size, overall test set) ---
    fig, ax = plt.subplots(figsize=(6, 4.5))
    overall_size = (summary.groupby(["method", "rate"])
                     .apply(lambda d: np.average(d["set_size_mean"], weights=d["n_mean"]))
                     .reset_index(name="set_size_mean"))
    for method in ["marginal", "mc2", "imputation_marginal"]:
        d = overall_size[overall_size["method"] == method].sort_values("rate")
        ax.plot(d["rate"], d["set_size_mean"], "-o", color=colors[method], label=labels[method])
    ax.set_xlabel("test-time image-missingness rate")
    ax.set_ylabel("avg. prediction-set size")
    ax.set_title("Efficiency vs. missingness rate")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(args.fig_dir, "set_size_curve.png"), dpi=150)
    plt.close(fig)

    # --- Figure 2b: actionability -- fraction of image-missing cases given a confident,
    # single-class (actionable) call rather than an abstain-on-both-classes set. Primary
    # informativeness metric for binary classification: mean set size conflates abstention
    # with the (rare) empty-set case, this doesn't. ---
    fig, ax = plt.subplots(figsize=(6, 4.5))
    sub = summary[summary["group"] == "tab_only"]
    for method in ["marginal", "mc2", "imputation_marginal"]:
        d = sub[sub["method"] == method].sort_values("rate")
        ax.plot(d["rate"], d["actionable_rate_mean"], "-o", color=colors[method], label=labels[method])
        ax.fill_between(d["rate"], (d["actionable_rate_mean"] - d["actionable_rate_std"]).clip(lower=0),
                         d["actionable_rate_mean"] + d["actionable_rate_std"], color=colors[method], alpha=0.15)
    ax.set_xlabel("test-time image-missingness rate")
    ax.set_ylabel("fraction of actionable (size-1) calls")
    ax.set_title("Actionability on the image-missing group vs. missingness rate")
    ax.legend(fontsize=8)
    ax.set_ylim(0, 1.0)
    fig.tight_layout()
    fig.savefig(os.path.join(args.fig_dir, "actionable_rate_curve.png"), dpi=150)
    plt.close(fig)

    # --- Figure 3: worst-group conditional coverage gap ---
    fig, ax = plt.subplots(figsize=(6, 4.5))
    for method in ["marginal", "mc2", "imputation_marginal"]:
        d = overall[overall["method"] == method].sort_values("rate")
        ax.plot(d["rate"], d["worst_group_gap_mean"], "-o", color=colors[method], label=labels[method])
        ax.fill_between(d["rate"], (d["worst_group_gap_mean"] - d["worst_group_gap_std"]).clip(lower=0),
                         d["worst_group_gap_mean"] + d["worst_group_gap_std"], color=colors[method], alpha=0.15)
    ax.set_xlabel("test-time image-missingness rate")
    ax.set_ylabel("worst-group |coverage - target|")
    ax.set_title("Conditional coverage gap vs. missingness rate")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(args.fig_dir, "worst_group_gap_curve.png"), dpi=150)
    plt.close(fig)

    # --- Figure 4: per-group table at the highest tested missingness rate ---
    high_rate = max(args.rate_grid)
    sub = summary[np.isclose(summary["rate"], high_rate)]
    fig, ax = plt.subplots(figsize=(8, 2.2))
    ax.axis("off")
    cell_text, row_labels = [], []
    for method in ["marginal", "mc2", "imputation_marginal"]:
        row = []
        for g in GROUP_ORDER:
            r = sub[(sub["method"] == method) & (sub["group"] == g)]
            if len(r) == 0:
                row.append("n/a")
            else:
                r = r.iloc[0]
                row.append(f"cov={r['coverage_mean']:.3f}±{r['coverage_std']:.3f}  "
                            f"act={r['actionable_rate_mean']:.2f}  "
                            f"(sz={r['set_size_mean']:.2f}, n≈{r['n_mean']:.0f})")
        cell_text.append(row)
        row_labels.append(labels[method])
    table = ax.table(cellText=cell_text, rowLabels=row_labels, colLabels=GROUP_ORDER,
                      loc="center", cellLoc="center")
    table.auto_set_font_size(False)
    table.set_fontsize(8)
    table.scale(1, 1.8)
    ax.set_title(f"Per-group coverage ± std (set size, n) at test img-missingness = {high_rate:.2f}",
                 fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(args.fig_dir, "per_group_table.png"), dpi=150, bbox_inches="tight")
    plt.close(fig)

    print(f"saved figures to {args.fig_dir}/")


if __name__ == "__main__":
    main()
