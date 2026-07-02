"""
extract_embeddings.py — run ONCE to produce frozen image embeddings for CBIS-DDSM.

Pipeline per case (one row = one lesion finding = one CC/MLO mammogram + ROI):
  1. Resolve the full mammogram and ROI mask jpeg paths via dicom_info.csv (the per-case
     CSV's own "cropped image file path" / "ROI mask file path" columns are unreliable in
     the public CBIS-DDSM distribution — known issue — so we re-derive paths from
     dicom_info.csv's SeriesDescription tags, with a fallback for the ~9% of rows where
     that tag is missing/blank, matched on the literal "<patient>_<side>_<view>[_<abn_id>].dcm"
     identifier that's still present in those rows).
  2. Crop the full mammogram to the ROI mask's bounding box (+ padding), resize to a
     uniform square, encode with a frozen DINOv2-small (no fine-tuning).
  3. Save img_emb.npy (N, 384) and manifest.csv (aligned row order) with the tabular
     fields data.py needs: breast_density, abnormality_type, subtlety, image view, and the
     binary pathology label. patient_id is included so downstream splits can be grouped by
     patient (CBIS-DDSM patients contribute multiple rows: both views, multiple lesions).

Run:
    python scripts/extract_embeddings.py --data_root data/raw/cbis-ddsm --out_dir data/processed/cbis_ddsm
"""

from __future__ import annotations
import argparse
import os
import time

import numpy as np
import pandas as pd
from PIL import Image

CASE_CSVS = [
    ("mass_case_description_train_set.csv", "Mass", "Training"),
    ("mass_case_description_test_set.csv", "Mass", "Test"),
    ("calc_case_description_train_set.csv", "Calc", "Training"),
    ("calc_case_description_test_set.csv", "Calc", "Test"),
]


def load_case_table(csv_dir: str) -> pd.DataFrame:
    frames = []
    for fname, type_prefix, split in CASE_CSVS:
        df = pd.read_csv(os.path.join(csv_dir, fname))
        df = df.rename(columns={"breast density": "breast_density"})  # calc CSVs use a space
        df["type_prefix"] = type_prefix
        df["split"] = split
        frames.append(df)
    cases = pd.concat(frames, ignore_index=True)

    side, view = cases["left or right breast"], cases["image view"]
    case_key = cases["type_prefix"] + "-" + cases["split"] + "_" + cases["patient_id"] + "_" + side + "_" + view
    cases["case_key"] = case_key
    cases["roi_key"] = case_key + "_" + cases["abnormality id"].astype(str)
    cases["full_fallback_key"] = cases["patient_id"] + "_" + side + "_" + view + ".dcm"
    cases["mask_fallback_key"] = (
        cases["patient_id"] + "_" + side + "_" + view + "_" + cases["abnormality id"].astype(str) + ".dcm"
    )
    return cases


def build_dicom_lookups(csv_dir: str):
    dicom = pd.read_csv(os.path.join(csv_dir, "dicom_info.csv"))
    full_tagged = dicom[dicom["SeriesDescription"] == "full mammogram images"].set_index("PatientID")["image_path"]
    mask_tagged = dicom[dicom["SeriesDescription"] == "ROI mask images"].set_index("PatientID")["image_path"]
    nan_tag = dicom[dicom["SeriesDescription"].isna()].set_index("PatientID")["image_path"]
    return full_tagged.to_dict(), mask_tagged.to_dict(), nan_tag.to_dict()


def resolve_paths(cases: pd.DataFrame, data_root: str):
    full_tagged, mask_tagged, nan_tag = build_dicom_lookups(os.path.join(data_root, "csv"))

    def resolve(row, primary, key_col):
        key = row[key_col]
        if key in primary:
            return primary[key]
        fb = row["full_fallback_key"] if key_col == "case_key" else row["mask_fallback_key"]
        return nan_tag.get(fb)

    cases = cases.copy()
    cases["full_mammo_rel"] = cases.apply(lambda r: resolve(r, full_tagged, "case_key"), axis=1)
    cases["roi_mask_rel"] = cases.apply(lambda r: resolve(r, mask_tagged, "roi_key"), axis=1)

    n_before = len(cases)
    unresolved = cases["full_mammo_rel"].isna() | cases["roi_mask_rel"].isna()
    dropped = cases.loc[unresolved]
    cases = cases.loc[~unresolved].reset_index(drop=True)
    print(f"[resolve_paths] {n_before} cases -> {len(cases)} resolved, {len(dropped)} dropped "
          f"(no full mammogram and/or ROI mask found)")

    def to_abs(rel):
        rel = rel.split("CBIS-DDSM/", 1)[-1]
        return os.path.join(data_root, rel)

    cases["full_mammo_path"] = cases["full_mammo_rel"].map(to_abs)
    cases["roi_mask_path"] = cases["roi_mask_rel"].map(to_abs)
    return cases


def crop_to_roi(full_img: Image.Image, mask_img: Image.Image, pad_frac: float, out_size: int,
                 mask_threshold: int = 50) -> Image.Image | None:
    if mask_img.size != full_img.size:                          # PIL size is (width, height)
        mask_img = mask_img.resize(full_img.size, Image.NEAREST)
    mask = np.array(mask_img.convert("L"))
    ys, xs = np.where(mask > mask_threshold)
    if len(xs) == 0:
        return None
    x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
    w, h = x1 - x0, y1 - y0
    pad_x, pad_y = int(w * pad_frac) + 1, int(h * pad_frac) + 1
    W, H = full_img.size
    x0, y0 = max(0, x0 - pad_x), max(0, y0 - pad_y)
    x1, y1 = min(W, x1 + pad_x), min(H, y1 + pad_y)
    crop = full_img.convert("RGB").crop((x0, y0, x1, y1))
    return crop.resize((out_size, out_size), Image.BILINEAR)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", default="data/raw/cbis-ddsm")
    ap.add_argument("--out_dir", default="data/processed/cbis_ddsm")
    ap.add_argument("--model_name", default="facebook/dinov2-small")
    ap.add_argument("--image_size", type=int, default=224)
    ap.add_argument("--pad_frac", type=float, default=0.1)
    ap.add_argument("--mask_threshold", type=int, default=50)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--device", default=None)
    ap.add_argument("--limit", type=int, default=None, help="process only the first N rows (smoke test)")
    args = ap.parse_args()

    import torch
    from transformers import AutoModel, AutoImageProcessor

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(args.out_dir, exist_ok=True)

    cases = load_case_table(os.path.join(args.data_root, "csv"))
    cases = resolve_paths(cases, args.data_root)
    if args.limit:
        cases = cases.iloc[:args.limit].reset_index(drop=True)

    print(f"[extract] loading {args.model_name} on {device} ...")
    proc = AutoImageProcessor.from_pretrained(args.model_name)
    model = AutoModel.from_pretrained(args.model_name).eval().to(device)

    embs, keep_idx, n_bad_crop = [], [], 0
    t0 = time.time()
    batch_imgs, batch_idx = [], []

    def flush():
        nonlocal embs
        if not batch_imgs:
            return
        inputs = proc(images=batch_imgs, return_tensors="pt").to(device)
        with torch.no_grad():
            out = model(**inputs).last_hidden_state[:, 0]
        embs.append(out.cpu().numpy())

    for i, row in cases.iterrows():
        try:
            full_img = Image.open(row["full_mammo_path"])
            mask_img = Image.open(row["roi_mask_path"])
            crop = crop_to_roi(full_img, mask_img, args.pad_frac, args.image_size, args.mask_threshold)
        except Exception as e:
            crop = None
        if crop is None:
            n_bad_crop += 1
            continue
        batch_imgs.append(crop)
        batch_idx.append(i)
        keep_idx.append(i)
        if len(batch_imgs) == args.batch_size:
            flush()
            batch_imgs = []
        if (i + 1) % 200 == 0:
            print(f"  ... {i + 1}/{len(cases)}  elapsed={time.time() - t0:.1f}s")
    flush()

    img_emb = np.concatenate(embs, axis=0).astype(np.float32)
    manifest = cases.loc[keep_idx].reset_index(drop=True)
    manifest = manifest.assign(idx=np.arange(len(manifest)))

    out_cols = ["idx", "patient_id", "split", "type_prefix", "left or right breast", "image view",
                "abnormality id", "abnormality type", "breast_density", "subtlety", "pathology",
                "case_key", "roi_key", "full_mammo_path", "roi_mask_path"]
    manifest = manifest[out_cols]
    manifest["malignant"] = (manifest["pathology"] == "MALIGNANT").astype(int)

    emb_path = os.path.join(args.out_dir, "img_emb.npy")
    manifest_path = os.path.join(args.out_dir, "manifest.csv")
    np.save(emb_path, img_emb)
    manifest.to_csv(manifest_path, index=False)

    print(f"\n[extract] done in {time.time() - t0:.1f}s")
    print(f"  resolved cases     : {len(cases)}")
    print(f"  bad crops skipped  : {n_bad_crop}")
    print(f"  embeddings saved   : {img_emb.shape} -> {emb_path}")
    print(f"  manifest saved     : {manifest.shape} -> {manifest_path}")
    print(f"  class balance      : malignant={manifest['malignant'].mean():.3f}")
    print(f"  unique patients    : {manifest['patient_id'].nunique()}")


if __name__ == "__main__":
    main()
