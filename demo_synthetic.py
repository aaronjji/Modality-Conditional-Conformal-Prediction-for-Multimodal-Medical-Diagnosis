"""
demo_synthetic.py — end-to-end proof of the core claim on synthetic data (CPU, seconds).

Shows that when a whole modality is missing at test time:
  * marginal split conformal UNDER-COVERS the incomplete-modality subgroups, while
  * Modality-Conditional Conformal (MC^2) restores per-group coverage at the target 1 - alpha.

This validates the pipeline before you plug in real datasets (RESEARCH_PLAN.md §10, Day 6-7).

Run:  python demo_synthetic.py
"""

from __future__ import annotations
import numpy as np
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

from conformal import MarginalConformal, ModalityConditionalConformal   # noqa
from metrics import summarize                                            # noqa
from data import induce_missingness, pattern_of                         # noqa
from fusion import softmax_np                                           # noqa

import torch
import torch.nn as nn
from fusion import FusionMLP


_CENTERS = {}

def _centers(n_classes, img_dim, tab_dim):
    key = (n_classes, img_dim, tab_dim)
    if key not in _CENTERS:
        r = np.random.default_rng(12345)                      # fixed: shared across all splits
        _CENTERS[key] = (r.normal(0, 1.6, size=(n_classes, img_dim)),   # image: moderate signal
                         r.normal(0, 0.6, size=(n_classes, tab_dim)))    # tabular: weak signal
    return _CENTERS[key]


def make_synthetic(n, n_classes=4, img_dim=32, tab_dim=16, seed=0):
    """Both modalities carry partial, complementary class signal; image is the stronger one,
    so dropping the image genuinely degrades confidence -> the realistic source of miscalibration.
    Class centers are SHARED across splits; only the sampled points differ by seed."""
    rng = np.random.default_rng(seed)
    img_centers, tab_centers = _centers(n_classes, img_dim, tab_dim)
    y = rng.integers(0, n_classes, size=n)
    img = img_centers[y] + rng.normal(0, 1.0, size=(n, img_dim))
    tab = tab_centers[y] + rng.normal(0, 1.0, size=(n, tab_dim))
    return img.astype(np.float32), tab.astype(np.float32), y


def train_fusion(img, tab, y, n_classes, epochs=60, seed=0):
    torch.manual_seed(seed)
    model = FusionMLP(img.shape[1], tab.shape[1], n_classes, hidden=128, p_drop=0.4)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    Xi, Xt, Y = map(lambda a: torch.tensor(a), (img, tab, y.astype(np.int64)))
    model.train()
    for _ in range(epochs):
        opt.zero_grad()
        m = model.sample_dropout_mask(len(Y), Xi.device)     # modality dropout during training
        loss = nn.functional.cross_entropy(model(Xi, Xt, m), Y)
        loss.backward(); opt.step()
    return model.eval()


def probs_under_mask(model, img, tab, mask):
    with torch.no_grad():
        logits = model(torch.tensor(img), torch.tensor(tab), torch.tensor(mask.astype(np.float32)))
    return softmax_np(logits.numpy())


def main():
    rng = np.random.default_rng(7)
    n_classes, alpha = 6, 0.10
    target = 1 - alpha

    # data splits: train / calibration / test
    img_tr, tab_tr, y_tr = make_synthetic(5000, n_classes, seed=1)
    img_ca, tab_ca, y_ca = make_synthetic(4000, n_classes, seed=2)
    img_te, tab_te, y_te = make_synthetic(4000, n_classes, seed=3)

    model = train_fusion(img_tr, tab_tr, y_tr, n_classes)

    # Calibration: induce moderate dropout so every pattern has enough points (the method's recipe)
    mask_ca = np.ones((len(y_ca), 2))
    mask_ca = induce_missingness(mask_ca, rng, img_drop=0.20, tab_drop=0.20)
    grp_ca = pattern_of(mask_ca)
    p_ca = probs_under_mask(model, img_ca, tab_ca, mask_ca)

    # Test: deployment reality -- the (stronger) image modality is missing far more often
    mask_te = np.ones((len(y_te), 2))
    mask_te = induce_missingness(mask_te, rng, img_drop=0.55, tab_drop=0.05)
    grp_te = pattern_of(mask_te)
    p_te = probs_under_mask(model, img_te, tab_te, mask_te)

    print(f"\nTarget coverage = {target:.2f}   (alpha={alpha})")
    print("Test-set modality patterns:",
          {g: int((grp_te == g).sum()) for g in np.unique(grp_te)})

    for name, Model in [("Marginal split CP", MarginalConformal),
                        ("MC^2 (ours)", ModalityConditionalConformal)]:
        cp = Model(score="lac", alpha=alpha).calibrate(p_ca, y_ca, grp_ca)
        sets = cp.predict_sets(p_te, grp_te)
        s = summarize(name, sets, y_te, grp_te, alpha)
        print(f"\n=== {s['method']} ===")
        print(f"  marginal coverage : {s['marginal_coverage']:.3f}")
        print(f"  avg set size      : {s['avg_set_size']:.3f}")
        print(f"  worst-group gap   : {s['worst_group_gap']:.3f}   (0 = no group under-covers)")
        for g, (cov, ng, sz) in sorted(s["per_group"].items()):
            flag = "  <-- UNDER-COVERS" if cov < target - 0.02 else ""
            print(f"     {g:9s} n={ng:4d}  coverage={cov:.3f}  set_size={sz:.2f}{flag}")

    print("\nTakeaway: marginal CP under-covers the image-missing group; "
          "MC^2 holds ~target coverage within every modality pattern.\n")


if __name__ == "__main__":
    main()
