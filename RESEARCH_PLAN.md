# Modality-Conditional Conformal Prediction for Multimodal Medical Diagnosis

**Working title:** *Guarantees That Survive a Missing Scan: Modality-Conditional Conformal Prediction for Multimodal Medical Diagnosis*

**Target:** MICCAI 2026 satellite workshop (MLMI — Machine Learning in Medical Imaging). 8-page LNCS, +2 pages references. Double-blind, OpenReview.

**One-line claim:** When an entire modality is missing at test time, standard conformal prediction silently loses its coverage guarantee; we restore *valid, distribution-free coverage conditional on which modalities are present* by stratifying calibration along the modality-availability pattern (Mondrian conformal), and we show this matters empirically on real medical image+tabular data.

---

## 1. Why this problem

Multimodal clinical models (image + tabular labs/demographics) are increasingly accurate, but two real-world facts collide:

1. **Modalities go missing.** Not every patient has a scan; not every scan has matching labs. Models are deployed on incomplete inputs constantly.
2. **Clinicians need calibrated trust, not just a label.** Conformal prediction (CP) is the principled, model-agnostic way to attach a finite-sample coverage guarantee ("the true class is in this set with prob ≥ 90%").

The unexamined assumption: CP's guarantee holds *only under exchangeability of calibration and test data*. If you calibrate on modality-complete patients and a test patient is missing the image, the non-conformity scores are no longer exchangeable, and the guarantee voids — quietly. The number still says "90%"; the real coverage is lower, exactly when the input is degraded and trust matters most.

## 2. The gap (what's taken vs. open)

**Taken — making the *predictor* robust to missing modalities (no guarantees):**
- Tri-modal fusion with missingness-robust losses on MIMIC-CXR/MIMIC-IV (Liu et al., arXiv:2309.15529).
- Pooled-bottleneck attention + knowledge distillation for missing modalities (SenseFusion, CIBM 2024).
- Contrastive fusion + improved modality dropout + learnable modality tokens for image+tabular disease prediction (arXiv:2509.18284).
- "Are you SURE?" — uncertainty estimation for missing-modality pretraining (arXiv:2504.13465) — uncertainty, but not conformal guarantees.

**Taken — conformal in medical imaging (single modality, complete inputs):**
- Ordinal conformal for severity rating (Lu et al., MICCAI 2022); fair/group conformal (Lu et al., AAAI 2022).
- Conformal for zero-/few-shot medical VLMs (Silva-Rodríguez et al., MICCAI 2025).
- Conformal triage under distribution shift (medRxiv 2024); COMPASS for segmentation under covariate shift (2025).

**The tool that bridges them (exists, well-understood):**
- Mondrian conformal prediction: (1−α) coverage within disjoint groups defined by a grouping function g(X,Y) (Vovk 2003; recent treatments in arXiv:2502.17264, arXiv:2506.03531).

**Open — the intersection:** conformal coverage *conditional on modality-availability pattern* for multimodal medical diagnosis under whole-modality absence. Not found in the sweep. **Do a final OpenReview + arXiv check before submission.**

**Positioning sentence for the paper:** *"Prior work makes the prediction robust to missing modalities; we make the guarantee robust."*

## 3. Contributions

1. **Problem formalization + diagnosis.** We show, theoretically and empirically, that marginal split conformal under-covers on modality-incomplete test cases because exchangeability with a modality-complete calibration set fails.
2. **Method.** Modality-Conditional Conformal (MC²): a grouping function over the modality-availability pattern, plugged into Mondrian calibration on top of any missing-modality-capable fusion predictor. Restores per-pattern coverage with finite-sample validity; no retraining of the predictor.
3. **Empirical study.** On two public medical image+tabular datasets, coverage-vs-missingness curves, set-size/efficiency trade-offs, and ablations (score function, calibration-set composition, group granularity). Headline: marginal CP drifts below 1−α as missingness rises; MC² holds 1−α per pattern.

## 4. Method

### 4.1 Setup
Patient i has image x^img_i, tabular x^tab_i, label y_i ∈ {1..K}, and an availability mask m_i ∈ {0,1}² indicating which modalities are present. Modality-availability pattern g(x_i) = m_i ∈ M = {(1,1), (1,0), (0,1)} (both / image-only / tabular-only).

### 4.2 Missing-modality-capable fusion predictor f
The CP layer needs a predictor that outputs a softmax under *any* modality subset. Use a lightweight fusion MLP with:
- a frozen image encoder → embedding (extracted once; DINOv2-S or BiomedCLIP),
- a small tabular encoder,
- a **learnable mask token** substituted for any absent modality,
- **modality dropout** during training so f sees incomplete inputs.

This part is deliberately standard (it is *not* the contribution) — it just has to be honest about missingness. A TabPFN tabular branch is an optional swap.

### 4.3 Modality-Conditional Conformal calibration (the contribution)
Non-conformity score s(x, y) on softmax p = f(x): e.g. LAC s = 1 − p_y, or APS (adaptive prediction sets).

- **Marginal split CP (baseline):** one threshold q̂ = the ⌈(n+1)(1−α)⌉/n empirical quantile of {s(x_i, y_i)} over the whole calibration set. Set C(x) = {y : s(x,y) ≤ q̂}.
- **MC² (ours):** for each pattern m ∈ M, a separate threshold from only the calibration points with g(x_i)=m:
  q̂_m = ⌈(n_m+1)(1−α)⌉/n_m empirical quantile of {s(x_i,y_i) : g(x_i)=m}.
  At test time use q̂_{g(x)}. Guarantee: P(Y ∈ C(X) | g(X)=m) ≥ 1−α for each m, under exchangeability *within* each pattern.

**Practical crux:** you must have calibration data for every pattern you'll see at test time. Construct it by applying modality dropout to the calibration split (mask out the image / the tabular for a fraction of cal points), so each group has enough points. Add a `min_group_size` fallback to the pooled/marginal threshold for tiny groups (and report it).

### 4.4 What to prove / state
- Restate the Mondrian validity theorem with g = modality-availability pattern (one short lemma; cite Vovk).
- The negative result: marginal CP's marginal guarantee says nothing about conditional coverage on the image-missing subgroup; quantify the gap empirically.

## 5. Data (downloadable now — no multi-week access application)

Pick two for robustness of the coverage story:
- **OL3I** (Stanford AIMI): opportunistic L3 CT slice + tabular clinical features → ischemic heart disease risk. Image+tabular, light. (Quick registration.)
- **CBIS-DDSM**: mammography ROI images + tabular metadata (density, BI-RADS assessment, pathology). Public via TCIA/Kaggle.
- **ODIR-5K**: fundus images + age/sex + diagnostic labels. Public on Kaggle.
- (Avoid skin — you already have a skin paper.) Avoid ADNI/UK Biobank/MIMIC for this sprint (access latency).

For each dataset, hold out a calibration split and a test split; induce missingness by masking modalities at controlled rates.

## 6. Baselines

1. **Marginal split CP** ignoring modality availability (the thing we beat on conditional coverage).
2. **Imputation + marginal CP:** impute the missing modality (mean/zero/learned) then apply marginal CP.
3. **Per-modality unimodal CP** (image-only model, tabular-only model) as reference points.
4. (Optional) a modern missing-modality fusion baseline (e.g., modality-dropout contrastive) wrapped with marginal CP — shows that a strong *predictor* still doesn't fix the *guarantee*.

## 7. Experiments & ablations

- **Headline:** empirical coverage vs. missing-modality rate (0%→ high), per pattern. Marginal CP under-covers the incomplete groups; MC² holds 1−α.
- **Efficiency:** average prediction-set size at matched coverage (smaller = better) — show MC² isn't paying an unreasonable size cost.
- **Conditional coverage gap:** worst-group |coverage − (1−α)| for each method.
- **Ablations:** score function (LAC vs APS); calibration-set composition (dropout rate used to populate groups); group granularity (per-pattern vs. present-count); `min_group_size` fallback sensitivity; α sweep.
- **Generalization:** repeat on the second dataset.

## 8. Metrics
Empirical marginal coverage; per-pattern coverage; average set size; worst-group conditional coverage gap; (optional) accuracy/AUROC of f for context.

## 9. Compute plan (fits a 4GB laptop + free cloud GPU bursts)
- Image embeddings: extract **once** on free Colab/Kaggle T4; save `.npy`. Their 4GB card can also do small-batch inference.
- Fusion MLP: tiny; trains in minutes on CPU/your GPU. Modality-dropout training is cheap.
- Conformal calibration + all experiments: post-hoc, seconds on CPU. Dozens of ablation runs per hour.
- "Train for days" budget → optionally fine-tune the image branch for a stronger predictor and a richer ablation.

## 10. Two-week sprint plan
- **Day 1:** final novelty check (OpenReview/arXiv); freeze positioning; download dataset 1.
- **Day 2–3:** embedding extraction; tabular preprocessing; data loaders returning (img_emb, tab, y, mask).
- **Day 4–5:** fusion predictor + modality-dropout training; sanity AUROC.
- **Day 6–7:** conformal module (marginal + MC²) — already scaffolded; reproduce coverage-vs-missingness on dataset 1.
- **Day 8:** baselines (imputation, unimodal).
- **Day 9–10:** dataset 2; ablations.
- **Day 11–12:** figures (coverage curve, set-size, gap table); write methods + results.
- **Day 13:** intro/related work/discussion; the validity lemma.
- **Day 14:** polish, anonymize, format, submit.

## 11. Risks & mitigations
- **Novelty collision (recent preprint):** mitigate with Day-1 check; if partly taken, sharpen the twist (e.g., *adaptive* per-patient pattern weighting, or coverage under *both* missingness *and* site shift).
- **"Toy data" critique:** use real-resolution datasets via embeddings, two datasets, real clinical framing.
- **Small-group calibration variance:** report `min_group_size` fallback and confidence bands over seeds.
- **Deadline:** this is the most finishable high-novelty option (nothing needs heavy training), but it's still a sprint — Plan B venues: a later MICCAI 2026 workshop, ISBI 2027, MIDL, or MELBA/arXiv first.

## 12. Key references to position against (verify + complete on Day 1)
- Vovk et al. — Mondrian / algorithmic learning in a random world (CP foundations).
- Angelopoulos & Bates — conformal prediction tutorial (LAC/APS).
- Lu et al., MICCAI 2022 — ordinal conformal for severity rating.
- Lu et al., AAAI 2022 — fair conformal predictors in medical imaging.
- Silva-Rodríguez et al., MICCAI 2025 — conformal for medical VLMs.
- Liu et al., arXiv:2309.15529 — missing-modality tri-modal medical fusion.
- arXiv:2509.18284 — contrastive fusion + modality dropout (image+tabular).
- arXiv:2502.17264 (Kandinsky CP) — beyond class/covariate-conditional coverage.
