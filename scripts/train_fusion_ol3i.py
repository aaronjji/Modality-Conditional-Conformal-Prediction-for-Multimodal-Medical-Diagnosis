"""
train_fusion_ol3i.py — train the FusionMLP on OL3I and sanity-check it before trusting any
downstream conformal output.

label_1y has 4.4% prevalence -- severe enough that an unweighted model can collapse to
predicting "negative" for everyone, which would make the softmax degenerate (p_positive ~ const)
and silently invalidate every conformal number built on top of it. So: class-weighted
cross-entropy (inverse-frequency weights from the TRAIN split), and AUROC + AUPRC reported
together -- AUPRC specifically because at 4.4% prevalence, AUROC alone can look fine even for a
fairly weak model; AUPRC compares against a no-skill baseline of ~0.044, the right sanity check.

Run:
    python scripts/train_fusion_ol3i.py
"""

from __future__ import annotations
import argparse
import os
import sys

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score, average_precision_score, accuracy_score

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from data import load_ol3i, patient_grouped_split   # noqa
from fusion import FusionMLP, softmax_np            # noqa


def evaluate(model, img, tab, y, mask_kind):
    n = len(y)
    if mask_kind == "both":
        mask = np.ones((n, 2), dtype=np.float32)
    elif mask_kind == "img_only":
        mask = np.tile([1.0, 0.0], (n, 1)).astype(np.float32)
    elif mask_kind == "tab_only":
        mask = np.tile([0.0, 1.0], (n, 1)).astype(np.float32)
    with torch.no_grad():
        logits = model(torch.tensor(img), torch.tensor(tab), torch.tensor(mask))
    probs = softmax_np(logits.numpy())
    pred = probs.argmax(axis=1)
    acc = accuracy_score(y, pred)
    auroc = roc_auc_score(y, probs[:, 1])
    auprc = average_precision_score(y, probs[:, 1])
    return acc, auroc, auprc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--emb_path", default="data/processed/ol3i/img_emb.npy")
    ap.add_argument("--manifest_path", default="data/processed/ol3i/manifest.csv")
    ap.add_argument("--out_dir", default="checkpoints")
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--p_drop", type=float, default=0.3)
    ap.add_argument("--epochs", type=int, default=300)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight_decay", type=float, default=1e-4)
    ap.add_argument("--train_frac", type=float, default=0.5)
    ap.add_argument("--cal_frac", type=float, default=0.25)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    img_emb, tab, y, mask = load_ol3i(args.emb_path, args.manifest_path)
    patient_id = pd.read_csv(args.manifest_path)["anon_id"].to_numpy()

    train_idx, cal_idx, test_idx = patient_grouped_split(
        patient_id, y, args.train_frac, args.cal_frac, seed=args.seed)
    print(f"split sizes: train={len(train_idx)} cal={len(cal_idx)} test={len(test_idx)}")
    print(f"prevalence: train={y[train_idx].mean():.4f} cal={y[cal_idx].mean():.4f} "
          f"test={y[test_idx].mean():.4f}")
    assert set(patient_id[train_idx]) & set(patient_id[cal_idx]) == set()
    assert set(patient_id[train_idx]) & set(patient_id[test_idx]) == set()
    assert set(patient_id[cal_idx]) & set(patient_id[test_idx]) == set()

    torch.manual_seed(args.seed)
    model = FusionMLP(img_emb.shape[1], tab.shape[1], n_classes=2, hidden=args.hidden, p_drop=args.p_drop)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    Xi = torch.tensor(img_emb[train_idx])
    Xt = torch.tensor(tab[train_idx])
    Y = torch.tensor(y[train_idx].astype(np.int64))

    n_pos, n_neg = (Y == 1).sum().item(), (Y == 0).sum().item()
    class_weight = torch.tensor([1.0, n_neg / max(n_pos, 1)], dtype=torch.float32)
    print(f"class weights (neg, pos): {class_weight.tolist()}  (train n_pos={n_pos}, n_neg={n_neg})")

    model.train()
    for epoch in range(args.epochs):
        opt.zero_grad()
        m = model.sample_dropout_mask(len(Y), Xi.device)
        loss = nn.functional.cross_entropy(model(Xi, Xt, m), Y, weight=class_weight)
        loss.backward()
        opt.step()
        if (epoch + 1) % 50 == 0:
            print(f"  epoch {epoch + 1:4d}/{args.epochs}  loss={loss.item():.4f}")
    model.eval()

    print("\nHeld-out performance (test split, n={}, prevalence={:.4f}):".format(
        len(test_idx), y[test_idx].mean()))
    for kind in ["both", "img_only", "tab_only"]:
        acc, auroc, auprc = evaluate(model, img_emb[test_idx], tab[test_idx], y[test_idx], kind)
        print(f"  {kind:9s}  accuracy={acc:.3f}  AUROC={auroc:.3f}  AUPRC={auprc:.3f}  "
              f"(no-skill AUPRC={y[test_idx].mean():.3f})")

    print("\nCalibration-split performance (n={}, prevalence={:.4f}):".format(
        len(cal_idx), y[cal_idx].mean()))
    for kind in ["both", "img_only", "tab_only"]:
        acc, auroc, auprc = evaluate(model, img_emb[cal_idx], tab[cal_idx], y[cal_idx], kind)
        print(f"  {kind:9s}  accuracy={acc:.3f}  AUROC={auroc:.3f}  AUPRC={auprc:.3f}")

    os.makedirs(args.out_dir, exist_ok=True)
    ckpt_path = os.path.join(args.out_dir, "ol3i_fusion.pt")
    torch.save({
        "state_dict": model.state_dict(),
        "img_dim": img_emb.shape[1], "tab_dim": tab.shape[1], "n_classes": 2,
        "hidden": args.hidden, "p_drop": args.p_drop, "seed": args.seed,
        "train_frac": args.train_frac, "cal_frac": args.cal_frac,
    }, ckpt_path)
    print(f"\nsaved checkpoint -> {ckpt_path}")


if __name__ == "__main__":
    main()
