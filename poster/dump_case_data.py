"""
dump_case_data.py -- regenerate per-case scores/sets for the poster figures.

The paper's result CSVs are aggregates (mean over 30 seeds). Several poster
figures need the *within-seed* objects those aggregates are built from:

  - the calibration score distributions and the thresholds read off them
    (method + mechanism figures),
  - each test patient's prediction set (case strip, case gallery), and
  - the same patient scored under all three availability masks, which is what
    the teaser compares.

Reruns the exact headline pipeline (same split, dropout, LAC score, alpha) for
one seed and dumps those objects to poster/case_data.npz. Runs no new
experiment: the aggregates it reproduces are already in results/.

Run from repo root:  python poster/dump_case_data.py
"""
from __future__ import annotations
import os
import sys

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from data import (load_cbis_ddsm, load_ol3i, patient_grouped_split,  # noqa
                  induce_missingness, pattern_of)
from fusion import FusionMLP, softmax_np                              # noqa
from conformal import (MarginalConformal, ModalityConditionalConformal,  # noqa
                       lac_scores)
from subsample_prevalence import subsample_cbis_rare                   # noqa

ALPHA = 0.10
TEST_IMG_DROP = 0.5          # test-time image-missingness rate (Table 1's column)
TEST_TAB_DROP = 0.05
CAL_DROP = 0.20
MASKS = {"both": (1.0, 1.0), "img_only": (1.0, 0.0), "tab_only": (0.0, 1.0)}


def train(img_emb, tab, y, patient_id, seed, epochs, weighted):
    tr, cal, te = patient_grouped_split(patient_id, y, 0.5, 0.25, seed=seed)
    torch.manual_seed(seed)
    model = FusionMLP(img_emb.shape[1], tab.shape[1], n_classes=2, hidden=128, p_drop=0.3)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    Xi, Xt = torch.tensor(img_emb[tr]), torch.tensor(tab[tr])
    Y = torch.tensor(y[tr].astype(np.int64))
    w = None
    if weighted:
        n_pos, n_neg = (Y == 1).sum().item(), (Y == 0).sum().item()
        w = torch.tensor([1.0, n_neg / max(n_pos, 1)], dtype=torch.float32)
    model.train()
    for _ in range(epochs):
        opt.zero_grad()
        m = model.sample_dropout_mask(len(Y), Xi.device)
        nn.functional.cross_entropy(model(Xi, Xt, m), Y, weight=w).backward()
        opt.step()
    model.eval()
    return model, tr, cal, te


def probs(model, img, tab, mask):
    with torch.no_grad():
        logits = model(torch.tensor(img), torch.tensor(tab),
                       torch.tensor(mask.astype(np.float32)))
    return softmax_np(logits.numpy())


def run(name, loader_out, epochs, weighted, seed=0):
    img_emb, tab, y, patient_id = loader_out
    rng = np.random.default_rng(seed)
    model, tr, cal, te = train(img_emb, tab, y, patient_id, seed, epochs, weighted)

    mask_cal = induce_missingness(np.ones((len(cal), 2)), rng, img_drop=CAL_DROP, tab_drop=CAL_DROP)
    g_cal = pattern_of(mask_cal)
    p_cal = probs(model, img_emb[cal], tab[cal], mask_cal)
    s_cal = lac_scores(p_cal, y[cal])

    mask_te = induce_missingness(np.ones((len(te), 2)), rng,
                                 img_drop=TEST_IMG_DROP, tab_drop=TEST_TAB_DROP)
    g_te = pattern_of(mask_te)
    p_te = probs(model, img_emb[te], tab[te], mask_te)

    marg = MarginalConformal(score="lac", alpha=ALPHA, seed=seed).calibrate(p_cal, y[cal])
    mc2 = ModalityConditionalConformal(score="lac", alpha=ALPHA, seed=seed, min_group_size=20)
    mc2.calibrate(p_cal, y[cal], g_cal)

    out = {
        f"{name}/cal_scores": s_cal,
        f"{name}/cal_groups": g_cal.astype(str),
        f"{name}/q_pooled": np.array(marg.q),
        f"{name}/test_idx": te,
        f"{name}/test_probs": p_te,
        f"{name}/test_y": y[te],
        f"{name}/test_groups": g_te.astype(str),
        f"{name}/sets_marg": marg.predict_sets(p_te),
        f"{name}/sets_mc2": mc2.predict_sets(p_te, g_te),
        f"{name}/prevalence": np.array(y.mean()),
    }

    # the same patients scored under each availability mask, and the set each
    # method would return there -- what the teaser and the gallery compare
    for pat, (mi, mt) in MASKS.items():
        m = np.tile([mi, mt], (len(te), 1)).astype(np.float32)
        p = probs(model, img_emb[te], tab[te], m)
        g = np.array([pat] * len(te))
        out[f"{name}/q_{pat}"] = np.array(mc2.q_by_group.get(pat, np.nan))
        out[f"{name}/probs_{pat}"] = p
        out[f"{name}/marg_{pat}"] = marg.predict_sets(p)
        out[f"{name}/mc2_{pat}"] = mc2.predict_sets(p, g)
        out[f"{name}/n_cal_{pat}"] = np.array(int((g_cal == pat).sum()))

    sel = g_te == "tab_only"
    n = int(sel.sum())
    cov_m = out[f"{name}/sets_marg"][sel][np.arange(n), y[te][sel]].mean()
    cov_c = out[f"{name}/sets_mc2"][sel][np.arange(n), y[te][sel]].mean()
    print(f"{name:10s} prev={y.mean():.3f}  n_cal(tab_only)={int((g_cal=='tab_only').sum()):4d}  "
          f"q_pool={marg.q:.4f}  q_tab={mc2.q_by_group.get('tab_only', float('nan')):.4f}  "
          f"tab_only coverage: marginal={cov_m:.3f}  mc2={cov_c:.3f}")
    return out


def main():
    cbis_manifest = os.path.join(ROOT, "data/processed/cbis_ddsm/manifest.csv")
    cbis = load_cbis_ddsm(os.path.join(ROOT, "data/processed/cbis_ddsm/img_emb.npy"), cbis_manifest)
    cbis = (cbis[0], cbis[1], cbis[2], pd.read_csv(cbis_manifest)["patient_id"].to_numpy())

    ol3i_manifest = os.path.join(ROOT, "data/processed/ol3i/manifest.csv")
    ol3i = load_ol3i(os.path.join(ROOT, "data/processed/ol3i/img_emb.npy"), ol3i_manifest)
    ol3i = (ol3i[0], ol3i[1], ol3i[2], pd.read_csv(ol3i_manifest)["anon_id"].to_numpy())

    rare = subsample_cbis_rare(*cbis)[:4]

    blobs = {}
    blobs.update(run("cbis", cbis, epochs=200, weighted=False))
    blobs.update(run("cbis_rare", rare, epochs=200, weighted=True))
    blobs.update(run("ol3i", ol3i, epochs=200, weighted=True))
    # the rare arm re-indexes rows, so its test_idx does not address the full
    # manifest; it is only used for score distributions, never for images
    blobs.pop("cbis_rare/test_idx", None)

    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "case_data.npz")
    np.savez_compressed(out, **blobs)
    print("saved", out)


if __name__ == "__main__":
    main()
