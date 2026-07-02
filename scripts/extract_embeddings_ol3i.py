"""
extract_embeddings_ol3i.py — run ONCE to produce frozen image embeddings for OL3I.

OL3I ships a single opportunistic L3 CT slice per patient (data/raw/ol3i/l3_slices.h5, keyed by
anon_id) plus a clinical table (data/raw/ol3i/clinical_data.csv) joined 1:1 on the same anon_id.
Unlike CBIS-DDSM there is no ROI to crop to -- this is a single whole-slice image per patient.

CT slices are raw Hounsfield Units (int16, confirmed range ~[-1024, 3000+], not [0,255] pixel
values), so they need windowing before they mean anything to an RGB-pretrained encoder. We apply
a standard SOFT-TISSUE window (level=50, width=400 -> clip to [-150, 250] HU), the conventional
choice for L3 body-composition CT (discriminates fat/muscle/viscera), then rescale to [0, 255]
and replicate the single channel to 3 channels. This windowing choice directly affects what the
frozen encoder sees and is the one dataset-specific preprocessing decision in this pipeline --
flagged explicitly per the session's instructions, not buried.

Same frozen encoder as CBIS-DDSM (facebook/dinov2-small) for cross-dataset comparability.

Run:
    python scripts/extract_embeddings_ol3i.py --data_root data/raw/ol3i --out_dir data/processed/ol3i
"""

from __future__ import annotations
import argparse
import os
import time

import h5py
import numpy as np
import pandas as pd
from PIL import Image

HU_LEVEL, HU_WIDTH = 50, 400
HU_LO, HU_HI = HU_LEVEL - HU_WIDTH / 2, HU_LEVEL + HU_WIDTH / 2   # [-150, 250]


def window_to_rgb(hu_slice: np.ndarray) -> Image.Image:
    clipped = np.clip(hu_slice.astype(np.float32), HU_LO, HU_HI)
    scaled = ((clipped - HU_LO) / (HU_HI - HU_LO) * 255.0).astype(np.uint8)
    return Image.fromarray(scaled, mode="L").convert("RGB")


def clean_clinical(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["age"] = df["age"].astype(str).str.replace("+", "", regex=False).astype(float)
    df["bmi"] = pd.to_numeric(df["bmi"].astype(str).str.replace("+", "", regex=False), errors="coerce")
    df["sex_male"] = (df["sex"] == "male").astype(float)
    df["smoker_bin"] = df["smoker"].map({"True": 1.0, "False": 0.0, True: 1.0, False: 0.0})
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", default="data/raw/ol3i")
    ap.add_argument("--out_dir", default="data/processed/ol3i")
    ap.add_argument("--model_name", default="facebook/dinov2-small")
    ap.add_argument("--image_size", type=int, default=224)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--device", default=None)
    ap.add_argument("--limit", type=int, default=None, help="process only the first N rows (smoke test)")
    args = ap.parse_args()

    import torch
    from transformers import AutoModel, AutoImageProcessor

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(args.out_dir, exist_ok=True)

    clinical = pd.read_csv(os.path.join(args.data_root, "clinical_data.csv"))
    clinical = clean_clinical(clinical)
    if args.limit:
        clinical = clinical.iloc[:args.limit].reset_index(drop=True)

    h5f = h5py.File(os.path.join(args.data_root, "l3_slices.h5"), "r")

    print(f"[extract] loading {args.model_name} on {device} ...")
    proc = AutoImageProcessor.from_pretrained(args.model_name)
    model = AutoModel.from_pretrained(args.model_name).eval().to(device)

    embs, keep_rows, n_missing = [], [], 0
    t0 = time.time()
    batch_imgs, batch_rows = [], []

    def flush():
        if not batch_imgs:
            return
        inputs = proc(images=batch_imgs, return_tensors="pt").to(device)
        with torch.no_grad():
            out = model(**inputs).last_hidden_state[:, 0]
        embs.append(out.cpu().numpy())

    for i, row in clinical.iterrows():
        anon_id = row["anon_id"]
        if anon_id not in h5f:
            n_missing += 1
            continue
        hu = h5f[anon_id][:]
        img = window_to_rgb(hu).resize((args.image_size, args.image_size), Image.BILINEAR)
        batch_imgs.append(img)
        batch_rows.append(i)
        keep_rows.append(i)
        if len(batch_imgs) == args.batch_size:
            flush()
            batch_imgs = []
        if (i + 1) % 1000 == 0:
            print(f"  ... {i + 1}/{len(clinical)}  elapsed={time.time() - t0:.1f}s")
    flush()

    img_emb = np.concatenate(embs, axis=0).astype(np.float32)
    manifest = clinical.loc[keep_rows].reset_index(drop=True)
    manifest = manifest.assign(idx=np.arange(len(manifest)))

    out_cols = ["idx", "anon_id", "age", "sex_male", "bmi", "smoker_bin",
                "latest_value_gluc", "latest_value_diastolic", "latest_value_systolic",
                "CCI", "label_1y", "set_1y", "label_5y", "set_5y"]
    manifest = manifest[out_cols]

    emb_path = os.path.join(args.out_dir, "img_emb.npy")
    manifest_path = os.path.join(args.out_dir, "manifest.csv")
    np.save(emb_path, img_emb)
    manifest.to_csv(manifest_path, index=False)

    print(f"\n[extract] done in {time.time() - t0:.1f}s")
    print(f"  rows processed     : {len(clinical)}")
    print(f"  missing from h5    : {n_missing}")
    print(f"  embeddings saved   : {img_emb.shape} -> {emb_path}")
    print(f"  manifest saved     : {manifest.shape} -> {manifest_path}")
    print(f"  label_1y prevalence: {manifest['label_1y'].mean():.4f}")
    print(f"  label_5y available : {manifest['label_5y'].notna().sum()}  "
          f"prevalence among available: {manifest['label_5y'].dropna().mean():.4f}")


if __name__ == "__main__":
    main()
