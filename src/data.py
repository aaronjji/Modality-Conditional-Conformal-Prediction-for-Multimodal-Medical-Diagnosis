"""
data.py — dataset loaders.

Each loader returns arrays aligned by patient:
    img_emb : (N, img_dim)  precomputed frozen-encoder image embeddings
    tab     : (N, tab_dim)  standardized tabular features
    y       : (N,)          integer labels
    mask    : (N, 2)        [image_present, tabular_present]  (start all-ones; we induce missingness)

Fill these in for your chosen datasets (see RESEARCH_PLAN.md §5). Candidates that download
without a multi-week access application: OL3I (Stanford AIMI), CBIS-DDSM (TCIA/Kaggle),
ODIR-5K (Kaggle). Run scripts/extract_embeddings.py first to produce img_emb.
"""

from __future__ import annotations
import numpy as np
import pandas as pd


def load_ol3i(emb_path, manifest_path):
    """OL3I: opportunistic L3 CT-slice embeddings + tabular clinical features + 1-year IHD label.

    emb_path      : img_emb.npy produced by scripts/extract_embeddings_ol3i.py
    manifest_path : manifest.csv produced by the same script, same row order as img_emb.
    One row per patient (unlike CBIS-DDSM's multiple-rows-per-patient) -- anon_id is both the
    image/clinical join key and the patient identifier.

    Tabular features (7, standardized): age, sex, bmi, smoker, latest fasting glucose,
    diastolic/systolic blood pressure. Deliberately excludes: the ~394-column ICD-10-chapter /
    CPT-category / ATC-drug-class encounter-count block (can't audit whether the lookback
    window is strictly pre-index without the original data dictionary -- same exclusion logic
    as CBIS-DDSM's BI-RADS assessment); CCI (Charlson Comorbidity Index's standard formulation
    weights prior MI, conceptually overlapping the IHD outcome); and the cholesterol/HbA1c/
    triglyceride labs (77-81% missing, excluded for sparsity not leakage).

    Missing values in the 7 kept features (bmi 21.7%, smoker 2.9%, glucose 10.3%, BP ~1.9%) are
    median-imputed (mode for the binary smoker flag) before standardization.

    Label: label_1y (binary IHD within 1 year; 4.4% prevalence -- severe imbalance, see
    scripts/run_coverage_sweep_ol3i.py for class-weighted training and AUPRC reporting).
    mask starts all-ones -- missingness is injected later via induce_missingness, OL3I itself
    has both modalities for every row (confirmed 8139/8139 image/clinical join).
    """
    img_emb = np.load(emb_path).astype(np.float32)
    manifest = pd.read_csv(manifest_path)
    assert len(manifest) == len(img_emb), "manifest/embedding row-count mismatch"

    def impute(col, fill):
        return manifest[col].fillna(fill).to_numpy(dtype=np.float32)

    age = impute("age", manifest["age"].median())
    sex_male = impute("sex_male", manifest["sex_male"].mode()[0])
    bmi = impute("bmi", manifest["bmi"].median())
    smoker = impute("smoker_bin", manifest["smoker_bin"].mode()[0])
    gluc = impute("latest_value_gluc", manifest["latest_value_gluc"].median())
    diastolic = impute("latest_value_diastolic", manifest["latest_value_diastolic"].median())
    systolic = impute("latest_value_systolic", manifest["latest_value_systolic"].median())

    tab = np.stack([age, sex_male, bmi, smoker, gluc, diastolic, systolic], axis=1)
    tab = (tab - tab.mean(axis=0, keepdims=True)) / (tab.std(axis=0, keepdims=True) + 1e-8)
    tab = tab.astype(np.float32)

    y = manifest["label_1y"].to_numpy().astype(np.int64)
    mask = np.ones((len(manifest), 2), dtype=np.float32)
    return img_emb, tab, y, mask


def load_cbis_ddsm(emb_path, manifest_path):
    """CBIS-DDSM: mammography ROI embeddings + tabular case metadata + pathology label.

    emb_path      : img_emb.npy produced by scripts/extract_embeddings.py
    manifest_path : manifest.csv produced by the same script, same row order as img_emb.

    Tabular features (4, standardized): breast_density, subtlety, abnormality_type
    (mass/calcification), image view (CC/MLO). Deliberately excludes BI-RADS `assessment`
    -- that field is assigned by a radiologist largely *from* the finding and leaks the
    label. Label: binary malignant (pathology == MALIGNANT; BENIGN_WITHOUT_CALLBACK
    counts as benign). mask starts all-ones -- missingness is injected later via
    induce_missingness, CBIS-DDSM itself has both modalities for every case.

    Standardization uses the mean/std of the full returned set (not a held-out fit) --
    fine for this loader's purpose since downstream scripts re-split train/cal/test
    afterward; revisit if that leakage ever matters for a reported number.

    manifest also carries `patient_id` (not returned here) so downstream splitting can
    group by patient -- CBIS-DDSM patients contribute multiple rows (both views,
    multiple lesions); read manifest_path directly for patient-level splits.
    """
    img_emb = np.load(emb_path).astype(np.float32)
    manifest = pd.read_csv(manifest_path)
    assert len(manifest) == len(img_emb), "manifest/embedding row-count mismatch"

    density = manifest["breast_density"].to_numpy(dtype=np.float32)
    subtlety = manifest["subtlety"].to_numpy(dtype=np.float32)
    is_calc = (manifest["abnormality type"] == "calcification").to_numpy(dtype=np.float32)
    is_mlo = (manifest["image view"] == "MLO").to_numpy(dtype=np.float32)
    tab = np.stack([density, subtlety, is_calc, is_mlo], axis=1)
    tab = (tab - tab.mean(axis=0, keepdims=True)) / (tab.std(axis=0, keepdims=True) + 1e-8)
    tab = tab.astype(np.float32)

    y = (manifest["pathology"] == "MALIGNANT").to_numpy().astype(np.int64)
    mask = np.ones((len(manifest), 2), dtype=np.float32)
    return img_emb, tab, y, mask


def patient_grouped_split(patient_ids, y, train_frac=0.5, cal_frac=0.25, seed=0):
    """Patient-grouped, label-stratified split into train/cal/test row indices.

    No patient appears in more than one split (CBIS-DDSM patients contribute multiple
    rows -- both views, multiple lesions -- so a row-level split would leak). Stratifies
    on a per-patient label = whether the patient has *any* malignant case (56/1566
    patients have a mix of benign and malignant findings; "any malignant" is the
    clinically relevant risk class for that patient).
    """
    from sklearn.model_selection import train_test_split

    patient_ids = np.asarray(patient_ids)
    y = np.asarray(y)
    df = pd.DataFrame({"patient_id": patient_ids, "y": y})
    patient_label = df.groupby("patient_id")["y"].max()
    uniq, labels = patient_label.index.to_numpy(), patient_label.to_numpy()

    train_p, rest_p, _, rest_y = train_test_split(
        uniq, labels, train_size=train_frac, stratify=labels, random_state=seed)
    cal_within_rest = cal_frac / (1.0 - train_frac)
    cal_p, test_p = train_test_split(
        rest_p, train_size=cal_within_rest, stratify=rest_y, random_state=seed)

    train_idx = np.where(np.isin(patient_ids, train_p))[0]
    cal_idx = np.where(np.isin(patient_ids, cal_p))[0]
    test_idx = np.where(np.isin(patient_ids, test_p))[0]
    return train_idx, cal_idx, test_idx


def induce_missingness(mask, rng, img_drop=0.0, tab_drop=0.0):
    """Return a copy of `mask` with modalities randomly dropped at the given rates,
    never dropping both modalities for the same patient."""
    mask = mask.copy().astype(float)
    n = mask.shape[0]
    drop_img = rng.random(n) < img_drop
    drop_tab = rng.random(n) < tab_drop
    # if both selected for the same patient, keep one at random
    both = drop_img & drop_tab
    keep_img = both & (rng.random(n) < 0.5)
    drop_img[both & ~keep_img] = True
    drop_img[both & keep_img] = False
    drop_tab[both & keep_img] = True
    drop_tab[both & ~keep_img] = False
    mask[drop_img, 0] = 0.0
    mask[drop_tab, 1] = 0.0
    return mask


def pattern_of(mask) -> np.ndarray:
    """Map each (img_present, tab_present) row to a string group label for Mondrian stratification."""
    names = {(1, 1): "both", (1, 0): "img_only", (0, 1): "tab_only"}
    return np.array([names[(int(a), int(b))] for a, b in mask])
