"""
fusion.py — lightweight missing-modality-capable fusion predictor.

NOT the contribution; it just has to output a softmax under any modality subset so the
conformal layer has something honest to calibrate. Tiny: trains in minutes on CPU.

Inputs per sample: image embedding (frozen encoder, precomputed), tabular vector, and a
modality mask. Absent modalities are replaced by a learnable mask token. Modality dropout
during training teaches the model to handle incomplete inputs.
"""

from __future__ import annotations
import numpy as np

try:
    import torch
    import torch.nn as nn
    _HAS_TORCH = True
except Exception:                                            # allow import without torch
    _HAS_TORCH = False


if _HAS_TORCH:

    class FusionMLP(nn.Module):
        def __init__(self, img_dim, tab_dim, n_classes, hidden=128, p_drop=0.3):
            super().__init__()
            self.img_proj = nn.Linear(img_dim, hidden)
            self.tab_proj = nn.Linear(tab_dim, hidden)
            self.img_mask_token = nn.Parameter(torch.zeros(hidden))
            self.tab_mask_token = nn.Parameter(torch.zeros(hidden))
            self.head = nn.Sequential(
                nn.LayerNorm(2 * hidden), nn.GELU(),
                nn.Linear(2 * hidden, hidden), nn.GELU(),
                nn.Linear(hidden, n_classes),
            )
            self.p_drop = p_drop

        def forward(self, img, tab, mask):
            """img (B,img_dim), tab (B,tab_dim), mask (B,2) in {0,1}: [img_present, tab_present]."""
            B = img.shape[0]
            hi = self.img_proj(img)
            ht = self.tab_proj(tab)
            mi = mask[:, 0:1]
            mt = mask[:, 1:2]
            hi = mi * hi + (1 - mi) * self.img_mask_token.expand(B, -1)
            ht = mt * ht + (1 - mt) * self.tab_mask_token.expand(B, -1)
            return self.head(torch.cat([hi, ht], dim=1))

        def sample_dropout_mask(self, B, device):
            """Random per-sample availability mask; never drops both modalities at once."""
            m = (torch.rand(B, 2, device=device) > self.p_drop).float()
            both_gone = (m.sum(1) == 0)
            keep = torch.randint(0, 2, (both_gone.sum(),), device=device)
            idx = torch.nonzero(both_gone).squeeze(1)
            m[idx, keep] = 1.0
            return m


def softmax_np(logits: np.ndarray) -> np.ndarray:
    z = logits - logits.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)
