"""
run_coverage_sweep_ol3i.py — the OL3I headline experiment, mirroring run_coverage_sweep.py.

Diagnostic epoch sweep (see session log) found a DIFFERENT mechanism from CBIS-DDSM: as the
FusionMLP trains longer, the modality-complete ("both") calibration group's LAC scores shrink
toward 0 (the model becomes confidently *correct* there, unlike CBIS where it became confidently
*wrong*), dragging the pooled marginal threshold below the image-missing group's own score
ceiling -- producing genuine marginal-CP UNDER-COVERAGE on the image-missing group at longer
training (epoch=200: marginal 0.70 vs target 0.90; MC^2 0.92), not CBIS's valid-but-degenerate
story. Early-stopped (epoch=20, near peak AUROC/AUPRC) shows a much smaller gap. Both regimes run
here for the same transparency reason as CBIS.

label_1y has 4.4% prevalence -- class-weighted training (matching train_fusion_ol3i.py). Tracks,
in addition to the CBIS-style actionable/abstain/empty histogram, a CLASS DECOMPOSITION of
actionable calls (confident-negative vs confident-positive) to check whether any MC^2 advantage
is driven entirely by cheap confident-negative calls (which cost little at 4.4% base rate) or is
spread across both classes.

LAC is primary (CBIS scoping, RESEARCH_PLAN.md S1c, locked -- not reopened here); APS runs too
for completeness.

Run:
    python scripts/run_coverage_sweep_ol3i.py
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
from data import load_ol3i, patient_grouped_split, induce_missingness, pattern_of   # noqa
from fusion import FusionMLP, softmax_np                                              # noqa
from conformal import MarginalConformal, ModalityConditionalConformal                  # noqa
from metrics import summarize                                                         # noqa
sys.path.insert(0, os.path.dirname(__file__))
from run_coverage_sweep import native_probs, size_histogram   # noqa

GROUP_ORDER = ["both", "img_only", "tab_only"]


def train_one_seed_ol3i(img_emb, tab, y, patient_id, seed, train_frac, cal_frac, hidden, p_drop,
                         epochs, lr, weight_decay):
    train_idx, cal_idx, test_idx = patient_grouped_split(patient_id, y, train_frac, cal_frac, seed=seed)
    torch.manual_seed(seed)
    model = FusionMLP(img_emb.shape[1], tab.shape[1], n_classes=2, hidden=hidden, p_drop=p_drop)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    Xi = torch.tensor(img_emb[train_idx])
    Xt = torch.tensor(tab[train_idx])
    Y = torch.tensor(y[train_idx].astype(np.int64))
    n_pos, n_neg = (Y == 1).sum().item(), (Y == 0).sum().item()
    class_weight = torch.tensor([1.0, n_neg / max(n_pos, 1)], dtype=torch.float32)
    model.train()
    for _ in range(epochs):
        opt.zero_grad()
        m = model.sample_dropout_mask(len(Y), Xi.device)
        loss = nn.functional.cross_entropy(model(Xi, Xt, m), Y, weight=class_weight)
        loss.backward()
        opt.step()
    model.eval()
    return model, train_idx, cal_idx, test_idx


def class_decomposed_histogram(sets, groups, y):
    """Per-group counts of: empty (n0), confident-negative (n1_neg), confident-positive
    (n1_pos), abstain (n2). Distinguishes WHICH class a size-1 (actionable) call commits to."""
    sizes = sets.sum(axis=1)
    included_class = np.argmax(sets, axis=1)   # only meaningful where size==1
    out = {}
    for g in np.unique(groups):
        sel = groups == g
        n = int(sel.sum())
        size1 = sel & (sizes == 1)
        out[g] = {
            "n": n,
            "n0": int((sel & (sizes == 0)).sum()),
            "n1_neg": int((size1 & (included_class == 0)).sum()),
            "n1_pos": int((size1 & (included_class == 1)).sum()),
            "n2": int((sel & (sizes == 2)).sum()),
        }
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--emb_path", default="data/processed/ol3i/img_emb.npy")
    ap.add_argument("--manifest_path", default="data/processed/ol3i/manifest.csv")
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
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    os.makedirs(args.fig_dir, exist_ok=True)

    img_emb, tab, y, _ = load_ol3i(args.emb_path, args.manifest_path)
    patient_id = pd.read_csv(args.manifest_path)["anon_id"].to_numpy()

    records = []
    t0 = time.time()
    for s in range(args.n_seeds):
        seed = args.seed_offset + s
        model, train_idx, cal_idx, test_idx = train_one_seed_ol3i(
            img_emb, tab, y, patient_id, seed, args.train_frac, args.cal_frac,
            args.hidden, args.p_drop, args.epochs, args.lr, args.weight_decay)

        rng = np.random.default_rng(seed)
        mask_cal = induce_missingness(np.ones((len(cal_idx), 2)), rng,
                                       img_drop=args.cal_img_drop, tab_drop=args.cal_tab_drop)
        groups_cal = pattern_of(mask_cal)
        cal_probs = native_probs(model, img_emb[cal_idx], tab[cal_idx], mask_cal)

        for rate in args.rate_grid:
            mask_te = induce_missingness(np.ones((len(test_idx), 2)), rng,
                                          img_drop=rate, tab_drop=args.test_tab_drop)
            groups_te = pattern_of(mask_te)
            test_probs = native_probs(model, img_emb[test_idx], tab[test_idx], mask_te)
            y_te = y[test_idx]

            cp = MarginalConformal(score=args.score, alpha=args.alpha, seed=seed).calibrate(
                cal_probs, y[cal_idx])
            sets_m = cp.predict_sets(test_probs)
            s_m = summarize("marginal", sets_m, y_te, groups_te, args.alpha)
            hist_m = class_decomposed_histogram(sets_m, groups_te, y_te)

            cp2 = ModalityConditionalConformal(score=args.score, alpha=args.alpha, seed=seed,
                                                min_group_size=args.min_group_size)
            cp2.calibrate(cal_probs, y[cal_idx], groups_cal)
            sets_2 = cp2.predict_sets(test_probs, groups_te)
            s_2 = summarize("mc2", sets_2, y_te, groups_te, args.alpha)
            hist_2 = class_decomposed_histogram(sets_2, groups_te, y_te)

            for method, s_dict, hist in [("marginal", s_m, hist_m), ("mc2", s_2, hist_2)]:
                for g, (cov, n, sz) in s_dict["per_group"].items():
                    h = hist[g]
                    records.append(dict(
                        seed=seed, rate=rate, method=method, group=g, coverage=cov, n=n, set_size=sz,
                        actionable_rate=(h["n1_neg"] + h["n1_pos"]) / h["n"] if h["n"] else np.nan,
                        confident_neg_rate=h["n1_neg"] / h["n"] if h["n"] else np.nan,
                        confident_pos_rate=h["n1_pos"] / h["n"] if h["n"] else np.nan,
                        marginal_coverage=s_dict["marginal_coverage"],
                        worst_group_gap=s_dict["worst_group_gap"],
                    ))
        print(f"  seed {seed:3d} done  ({s + 1}/{args.n_seeds})  elapsed={time.time() - t0:.1f}s")

    raw = pd.DataFrame.from_records(records)
    raw.to_csv(os.path.join(args.out_dir, "coverage_sweep_raw.csv"), index=False)

    summary = (raw.groupby(["method", "rate", "group"])
               .agg(coverage_mean=("coverage", "mean"), coverage_std=("coverage", "std"),
                    set_size_mean=("set_size", "mean"),
                    actionable_rate_mean=("actionable_rate", "mean"),
                    actionable_rate_std=("actionable_rate", "std"),
                    confident_neg_rate_mean=("confident_neg_rate", "mean"),
                    confident_pos_rate_mean=("confident_pos_rate", "mean"),
                    confident_pos_rate_std=("confident_pos_rate", "std"),
                    n_mean=("n", "mean"), n_seeds=("coverage", "count"))
               .reset_index())
    summary.to_csv(os.path.join(args.out_dir, "coverage_sweep_summary.csv"), index=False)
    print(f"\nsaved: {args.out_dir}/coverage_sweep_raw.csv, coverage_sweep_summary.csv")
    make_plots(summary, args)


def make_plots(summary, args):
    import matplotlib.pyplot as plt

    target = 1 - args.alpha
    colors = {"marginal": "tab:red", "mc2": "tab:blue"}
    labels = {"marginal": "Marginal split CP", "mc2": "MC$^2$ (ours)"}

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
    sub = summary[summary["group"] == "tab_only"]
    for method in ["marginal", "mc2"]:
        d = sub[sub["method"] == method].sort_values("rate")
        axes[0].plot(d["rate"], d["coverage_mean"], "-o", color=colors[method], label=labels[method])
        axes[0].fill_between(d["rate"], d["coverage_mean"] - d["coverage_std"],
                             d["coverage_mean"] + d["coverage_std"], color=colors[method], alpha=0.15)
        axes[1].plot(d["rate"], d["actionable_rate_mean"], "-o", color=colors[method], label=labels[method])
        axes[2].plot(d["rate"], d["confident_pos_rate_mean"], "-o", color=colors[method],
                     label=f"{labels[method]} (confident-positive)")
        axes[2].plot(d["rate"], d["confident_neg_rate_mean"], "--o", color=colors[method],
                     label=f"{labels[method]} (confident-negative)")

    axes[0].axhline(target, color="black", linestyle=":", linewidth=1)
    axes[0].set_xlabel("test-time image-missingness rate")
    axes[0].set_ylabel("coverage (image-missing group)")
    axes[0].set_title("Coverage")
    axes[0].set_ylim(0, 1.05)
    axes[0].legend(fontsize=8)

    axes[1].set_xlabel("test-time image-missingness rate")
    axes[1].set_ylabel("fraction actionable (size-1)")
    axes[1].set_title("Actionability")
    axes[1].set_ylim(0, 1.0)

    axes[2].set_xlabel("test-time image-missingness rate")
    axes[2].set_ylabel("fraction of calls")
    axes[2].set_title("Actionability decomposed by predicted class")
    axes[2].legend(fontsize=6.5)

    fig.tight_layout()
    fig.savefig(os.path.join(args.fig_dir, "ol3i_headline.png"), dpi=150)
    print(f"saved {args.fig_dir}/ol3i_headline.png")


if __name__ == "__main__":
    main()
