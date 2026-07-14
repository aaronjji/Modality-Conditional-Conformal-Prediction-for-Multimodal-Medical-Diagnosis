# Modality-Conditional Conformal Prediction (MC²)

# SkinToneNet — Skin Tone-Aware Melanoma Detection

**Code for: "Guarantees That Survive a Missing Scan: Modality-Conditional Conformal Prediction for Multimodal Medical Diagnosis"**

Preprint: Research Square — https://doi.org/10.21203/rs.3.rs-10336064/v1

Conformal coverage guarantees for multimodal (image + tabular) medical diagnosis that
**survive a whole modality being missing at test time.**

> Prior work makes the *prediction* robust to missing modalities. We make the *guarantee* robust.

## The claim, in one figure
Standard split conformal calibrated on (mostly complete) data **under-covers** patients who are
missing a modality at deployment — silently, while still reporting the target confidence.
MC² stratifies calibration by the modality-availability pattern (Mondrian conformal) and restores
valid per-pattern coverage.

## Quickstart (CPU, seconds — proves the effect on synthetic data)
```bash
pip install -r requirements.txt
python demo_synthetic.py
```
Expected: marginal CP coverage on the image-missing group crashes far below the 0.90 target;
MC² holds ~0.90 within every pattern.

## Layout
```
demo_synthetic.py     end-to-end synthetic proof of the core claim
src/conformal.py      split CP + Modality-Conditional Conformal (MC²)   <- the contribution
src/metrics.py        coverage, per-group coverage, set size, worst-group gap
src/fusion.py         lightweight missing-modality-capable fusion predictor (mask tokens + dropout)
src/data.py           dataset loaders + missingness induction + pattern grouping (fill in real data)
src/encoders.py       frozen image-embedding extraction (run once; DINOv2 / BiomedCLIP)
```

## Real-data path (RESEARCH_PLAN.md §10)
1. Pick a downloadable image+tabular set (OL3I, CBIS-DDSM, ODIR).
2. `src/encoders.py` → extract frozen image embeddings once (free Colab/Kaggle GPU).
3. Fill `src/data.py` loaders → `(img_emb, tab, y, mask)`.
4. Train `FusionMLP` with modality dropout.
5. Calibrate marginal CP and MC²; plot coverage vs. missing-modality rate.

## Notes
- Everything after embedding extraction runs on CPU in seconds — built for a 4GB laptop.
- LAC score makes the conditional-coverage failure starkest; APS is adaptive and partially hides it
  (report both — the *guarantee* only exists with MC²).
- Do a final OpenReview/arXiv novelty check before submitting (the field moves fast).
