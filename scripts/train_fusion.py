"""
train_fusion.py — train the missing-modality-capable FusionMLP on CBIS-DDSM and sanity-check it.

Single-seed run: patient-grouped, label-stratified 50/25/25 train/cal/test split (no patient
crosses splits), modality-dropout training, held-out accuracy/AUROC on the test split under
full modalities and under each single modality (context for how much each modality carries).
Saves a checkpoint for reuse. This is a sanity check on the predictor, not the headline
experiment -- the coverage-vs-missingness sweep (scripts/run_coverage_sweep.py) retrains across
many seeds itself.

Run:
    python scripts/train_fusion.py
"""

from __future__ import annotations
import argparse
import os
import sys

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score, accuracy_score

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from data import load_cbis_ddsm, patient_grouped_split   # noqa
from fusion import FusionMLP, softmax_np                  # noqa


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
    return acc, auroc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--emb_path", default="data/processed/cbis_ddsm/img_emb.npy")
    ap.add_argument("--manifest_path", default="data/processed/cbis_ddsm/manifest.csv")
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

    import pandas as pd
    img_emb, tab, y, mask = load_cbis_ddsm(args.emb_path, args.manifest_path)
    patient_id = pd.read_csv(args.manifest_path)["patient_id"].to_numpy()

    train_idx, cal_idx, test_idx = patient_grouped_split(
        patient_id, y, args.train_frac, args.cal_frac, seed=args.seed)
    print(f"split sizes: train={len(train_idx)} cal={len(cal_idx)} test={len(test_idx)}  "
          f"(patients: train={len(set(patient_id[train_idx]))} "
          f"cal={len(set(patient_id[cal_idx]))} test={len(set(patient_id[test_idx]))})")
    assert set(patient_id[train_idx]) & set(patient_id[cal_idx]) == set()
    assert set(patient_id[train_idx]) & set(patient_id[test_idx]) == set()
    assert set(patient_id[cal_idx]) & set(patient_id[test_idx]) == set()

    torch.manual_seed(args.seed)
    model = FusionMLP(img_emb.shape[1], tab.shape[1], n_classes=2, hidden=args.hidden, p_drop=args.p_drop)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    Xi = torch.tensor(img_emb[train_idx])
    Xt = torch.tensor(tab[train_idx])
    Y = torch.tensor(y[train_idx].astype(np.int64))

    model.train()
    for epoch in range(args.epochs):
        opt.zero_grad()
        m = model.sample_dropout_mask(len(Y), Xi.device)
        loss = nn.functional.cross_entropy(model(Xi, Xt, m), Y)
        loss.backward()
        opt.step()
        if (epoch + 1) % 50 == 0:
            print(f"  epoch {epoch + 1:4d}/{args.epochs}  loss={loss.item():.4f}")
    model.eval()

    print("\nHeld-out performance (test split, n={}):".format(len(test_idx)))
    for kind in ["both", "img_only", "tab_only"]:
        acc, auroc = evaluate(model, img_emb[test_idx], tab[test_idx], y[test_idx], kind)
        print(f"  {kind:9s}  accuracy={acc:.3f}  AUROC={auroc:.3f}")

    print("\nCalibration-split performance (n={}):".format(len(cal_idx)))
    for kind in ["both", "img_only", "tab_only"]:
        acc, auroc = evaluate(model, img_emb[cal_idx], tab[cal_idx], y[cal_idx], kind)
        print(f"  {kind:9s}  accuracy={acc:.3f}  AUROC={auroc:.3f}")

    os.makedirs(args.out_dir, exist_ok=True)
    ckpt_path = os.path.join(args.out_dir, "cbis_ddsm_fusion.pt")
    torch.save({
        "state_dict": model.state_dict(),
        "img_dim": img_emb.shape[1], "tab_dim": tab.shape[1], "n_classes": 2,
        "hidden": args.hidden, "p_drop": args.p_drop, "seed": args.seed,
        "train_frac": args.train_frac, "cal_frac": args.cal_frac,
    }, ckpt_path)
    print(f"\nsaved checkpoint -> {ckpt_path}")


if __name__ == "__main__":
    main()
