# -*- coding: utf-8 -*-
"""
poster_images.py -- real image tiles for the teaser and the case gallery.

Rebuilds the exact crop/window the encoder saw (CBIS: ROI crop with the same
pad fraction; OL3I: the same HU window) and caches each tile as a PNG under
poster/cache/, so the figures re-render without the ~10 GB of raw data present.
"""
from __future__ import annotations
import os
import sys

import numpy as np
import pandas as pd
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
CACHE = os.path.join(HERE, "cache")
sys.path.insert(0, os.path.join(ROOT, "scripts"))

PAD_FRAC, IMAGE_SIZE, MASK_THRESHOLD = 0.25, 224, 0


def _cached(name):
    os.makedirs(CACHE, exist_ok=True)
    return os.path.join(CACHE, name)


def _abs(p):
    p = str(p).replace("\\", "/")
    return p if os.path.exists(p) else os.path.join(ROOT, p)


def cbis_manifest():
    return pd.read_csv(os.path.join(ROOT, "data/processed/cbis_ddsm/manifest.csv"))


def ol3i_manifest():
    return pd.read_csv(os.path.join(ROOT, "data/processed/ol3i/manifest.csv"))


def cbis_crop(row_idx, manifest=None):
    """The ROI crop for manifest row `row_idx`, as a greyscale array in [0, 1]."""
    path = _cached(f"cbis_{int(row_idx)}.png")
    if not os.path.exists(path):
        from extract_embeddings import crop_to_roi  # noqa
        man = cbis_manifest() if manifest is None else manifest
        r = man.iloc[int(row_idx)]
        crop = crop_to_roi(Image.open(_abs(r["full_mammo_path"])),
                           Image.open(_abs(r["roi_mask_path"])),
                           PAD_FRAC, IMAGE_SIZE, MASK_THRESHOLD)
        if crop is None:
            return None
        crop.convert("L").save(path)
    return np.asarray(Image.open(path), dtype=np.float32) / 255.0


def ol3i_slice(anon_id, tag=None):
    """The windowed L3 CT slice for `anon_id`, as a greyscale array in [0, 1]."""
    path = _cached(f"ol3i_{tag if tag is not None else abs(hash(anon_id))}.png")
    if not os.path.exists(path):
        import h5py  # noqa
        from extract_embeddings_ol3i import window_to_rgb  # noqa
        with h5py.File(os.path.join(ROOT, "data/raw/ol3i/l3_slices.h5"), "r") as h5:
            if anon_id not in h5:
                return None
            img = window_to_rgb(h5[anon_id][:])
        img.convert("L").resize((IMAGE_SIZE, IMAGE_SIZE), Image.BILINEAR).save(path)
    return np.asarray(Image.open(path), dtype=np.float32) / 255.0
