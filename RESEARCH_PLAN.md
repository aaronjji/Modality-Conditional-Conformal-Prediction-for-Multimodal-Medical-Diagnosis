# Modality-Conditional Conformal Prediction for Multimodal Medical Diagnosis

**Working title:** *Guarantees That Survive a Missing Scan: Modality-Conditional Conformal Prediction for Multimodal Medical Diagnosis*

**Target:** MICCAI 2026 satellite workshop (MLMI — Machine Learning in Medical Imaging). 8-page LNCS, +2 pages references. Double-blind, OpenReview.

**One-line claim:** When an entire modality is missing at test time, standard conformal prediction silently loses its *conditional* validity. This failure has **two faces**: under-coverage when the label space is large, and loss of informativeness (trivial/empty sets, higher abstention) when it is small — including the common binary clinical setting. We restore conditional validity in both regimes by stratifying calibration along the modality-availability pattern (Mondrian conformal): recovering coverage in the multi-class case and recovering sharpness in the binary case, demonstrated on real medical image+tabular data.

---

## 1. Why this problem

Multimodal clinical models (image + tabular labs/demographics) are increasingly accurate, but two real-world facts collide:

1. **Modalities go missing.** Not every patient has a scan; not every scan has matching labs. Models are deployed on incomplete inputs constantly.
2. **Clinicians need calibrated trust, not just a label.** Conformal prediction (CP) is the principled, model-agnostic way to attach a finite-sample coverage guarantee ("the true class is in this set with prob ≥ 90%").

The unexamined assumption: CP's guarantee holds *only under exchangeability of calibration and test data*. If you calibrate on modality-complete patients and a test patient is missing the image, the non-conformity scores are no longer exchangeable, and the guarantee voids — quietly. The number still says "90%"; the real coverage is lower, exactly when the input is degraded and trust matters most.

## 1b. Refined thesis — the "two faces" framing (IMPORTANT)

Empirically, marginal CP's failure under missing modalities looks different depending on label-space size — but it is the *same* loss of conditional validity, not two separate effects:
- **Large label space (multi-class):** room for confident-but-wrong predictions → failure shows as outright **under-coverage** (the synthetic 6-class demo: marginal ≈ 0.46 on the image-missing group).
- **Small label space (binary, the common clinical case):** the failure cannot express as a clean coverage crash, so it shows as **loss of informativeness** — degenerate sets (empty / both-classes), i.e. higher **abstention**, exactly on the degraded-input group.

**MC² restores conditional validity in both regimes:** recovering coverage in the multi-class case and recovering sharpness/abstention in the binary case.

This is a *stronger* thesis than "coverage crashes," and it pre-empts the obvious reviewer attack ("you just cranked the class count"). It reframes the three artifacts as a deliberate **label-granularity sweep**:
1. Synthetic multi-class — controlled illustration of the coverage face (label it as such; not a real-data claim).
2. Binary CBIS-DDSM + binary OL3I — the real, clinically realistic case, judged on **informativeness/abstention**, not coverage crash.
3. (Optional) 3-class CBIS probe of the transition (see §7 guardrail).

**Why binary CBIS looks muted (two structural reasons, not a bug):** (a) binary label space caps the coverage-face expression as above; (b) CBIS's tabular features (density, abnormality type) partly *redescribe* the image, so the modalities are semi-redundant and dropping the image barely degrades the model. **OL3I is the sharper test** — CT anatomy and clinical risk factors are genuinely complementary. Run OL3I before drawing conclusions about effect size.

**Integrity guardrails:**
- Do NOT fish: never switch labels until a coverage crash appears and present that as the natural headline. The binary informativeness result is honest and sufficient.
- Report both training regimes (early-stopped ~20–30 epoch and longer ~200 epoch) transparently. Overfitting amplifies confident-wrongness and thus the gap — so anchor the headline on the **structural/informativeness argument that holds regardless of regime**, and present regime-dependence as a secondary, honestly-reported observation. If the effect *needs* 200 epochs, say so.

## 1c. FINAL scoping decision (locked, evidence-based)

After a score-robustness investigation (LAC vs APS at the real CBIS headline recipe, n≈163, 30 seeds, 95% CIs; plus a deconfounded synthetic cal-size sweep):

**Primary claim = LAC.** MC²'s actionability advantage over marginal CP is positive and far from zero in both regimes: **+0.13 [0.090, 0.167]** (early-stopped) and **+0.245 [0.215, 0.275]** (longer-trained).

**APS = reported, regime-dependent, explicitly unexplained.** MC² is *less* actionable than marginal early-stopped (**−0.154 [−0.166, −0.141]**) and *more* actionable longer-trained (**+0.045 [0.039, 0.051]**). We do **not** claim a mechanism. An earlier "composition-confound artifact" explanation was **retracted**: the reversal is present at the unconfounded headline recipe itself, and a synthetic deconfounding experiment does not reproduce/resolve it.

**Paper sentence (drop-in):** *"We scope the headline claim to LAC, where MC²'s actionability advantage over marginal CP is positive and far from zero in both training regimes (+0.13 and +0.25). Under APS the comparison is regime-dependent — MC² less actionable early-stopped (−0.15), more actionable longer-trained (+0.04) — and we do not claim an explanation; a synthetic deconfounding experiment does not reproduce it, indicating the behavior is not a simple finite-sample or calibration-composition artifact."*

**Footnote (one line, not defended):** in a separate synthetic regime where marginal CP is itself under-covering, APS showed a small (2–5pp) but non-zero disadvantage vs LAC that did not vanish with 30× more calibration data — a different phenomenon, not evidence about the CBIS question.

**CBIS marginal coverage on the image-missing group is comfortably valid** at the headline recipe (0.916–1.000 across cells), so the failure face here is informativeness/abstention, not under-coverage — consistent with §1b.

**Number-lane hygiene:** headline calibration group n≈150–190 (measured 162.9; binomial SE≈2.3pp), never triggers `min_group_size` fallback. The n≈49 / fallback case belongs ONLY to the `min_group_size` ablation's deliberately-small recipe. Keep these separate in the writeup.

**Decision:** the 25ep-vs-200ep APS asymmetry is NOT investigated further (diminishing returns; tangential to the modality-conditional-coverage contribution). Reported as observed; that is sufficient.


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

## 5. Data — DECISION: two datasets, CBIS-DDSM primary + OL3I second (ODIR dropped)

**Primary — CBIS-DDSM** (build the whole pipeline here first):
- Mammography ROI images + tabular metadata → pathology label (benign/malignant), binary.
- Public via TCIA/Kaggle, **no registration gate** → start downloading today. With the deadline this close, that decides ordering.
- **Tabular modality = breast density + abnormality type (mass/calcification) + subtlety + view.**
- **LABEL-LEAKAGE WARNING (critical):** do **NOT** use the BI-RADS *assessment* as a tabular feature — it is essentially a radiologist's pre-diagnosis and leaks the label. Exclude it.
- **Loader must standardize images:** consistent ROI cropping + uniform resize before embedding extraction (CBIS image sizes are messy).

**Second — OL3I** (Stanford AIMI), add after CBIS works:
- Opportunistic L3 CT slice + tabular clinical risk factors → ischemic heart disease risk, binary.
- Single 2D slice/patient, lightweight. **Quick AIMI registration** → kick this off on Day 1 in parallel so it's ready when you reach dataset two.
- Cleaner *fusion* dataset than CBIS: CT anatomy and clinical risk factors are genuinely complementary (CBIS tabular partly redescribes the image), so the missing-modality effect should be sharper here.

**ODIR-5K — DROPPED for this sprint.** Two disqualifiers: (1) it's multi-label, which breaks the verified single-label conformal core (reworking conformal for multi-label is exactly the core-touching method risk to avoid under deadline); (2) its tabular modality is only age/sex — too thin to carry a real fusion signal. Note as future work.

(Avoid skin — you already have a skin paper. Avoid ADNI/UK Biobank/MIMIC — access latency.)

**Scope rule:** CBIS alone is a complete paper (the floor); OL3I is the target second dataset and the first thing to cut if behind.

**Both labels are binary** → see §7 for the selective-prediction/triage reframing of the efficiency story.

For each dataset, hold out a calibration split and a test split; induce missingness by masking modalities at controlled rates.

## 5b. Splitting protocol (DECISION)

**Ratio: 50/25/25 (train / calibration / test).** Rationale: the contribution is the *coverage guarantee*, not predictor accuracy — conformal validity holds regardless of how strong the FusionMLP is, so under-weighting training is nearly free, while the extra calibration/test data directly stabilizes the per-pattern Mondrian quantiles (the science lives here). At 25%, ~890 cal cases → ~140–180 per incomplete pattern after missingness, enough for stable per-group thresholds at α=0.1; 20% leaves the incomplete groups too thin.

**Hard requirements for Claude Code:**
1. **Patient-grouped split** — no patient (1566 patients, 3567 cases) appears in more than one split. Case-level splitting would leak.
2. **Stratify by label** (benign/malignant) so class balance is preserved across all three splits.
3. **Repeated splits — non-negotiable.** A single split gives one noisy coverage number per group (per-pattern SE ≈ ±2.5 pts on ~150 points). Repeat over **20–50 seeds**, re-drawing *both* the patient-grouped partition *and* the missingness masks each time, and report **mean per-pattern coverage ± CI**. This is what makes the headline result ("MC² ≈ 0.90, marginal ≈ 0.46") defensible rather than anecdotal, and is standard practice in conformal papers.
4. **Exchangeability caveat + check:** cases from the same patient are correlated, so exchangeability is at the case level within a patient-grouped partition. Add a one-case-per-patient subsample sensitivity check and a one-line limitation note.

Not using k-fold or fixed-by-year/site splits: no reliable site/year metadata to justify them; a clean repeated random patient-grouped split is both standard and stronger here.


## 6. Baselines

1. **Marginal split CP** ignoring modality availability (the thing we beat on conditional coverage).
2. **Imputation + marginal CP:** impute the missing modality (mean/zero/learned) then apply marginal CP.
3. **Per-modality unimodal CP** (image-only model, tabular-only model) as reference points.
4. (Optional) a modern missing-modality fusion baseline (e.g., modality-dropout contrastive) wrapped with marginal CP — shows that a strong *predictor* still doesn't fix the *guarantee*.

## 7. Experiments & ablations

Organized as a **label-granularity sweep** (see §1b), since the failure face depends on K.

- **Headline (real data, binary): joint coverage + informativeness on the image-missing group.** Plot, vs. missing-modality rate: (a) per-pattern coverage and (b) **abstention rate at target coverage** (and set-size as secondary). On binary CBIS/OL3I, marginal CP "keeps" coverage only by degenerating to uninformative sets / higher abstention on the degraded group; **MC² stays valid AND sharp** (lower abstention) there. Run on **both CBIS and OL3I** — OL3I is the sharper test (complementary modalities; CBIS tabular semi-redundant with image).
- **Multi-class face (synthetic, controlled illustration):** coverage vs. missing-modality rate per pattern — marginal ≈ 0.46 on image-missing, MC² ≈ 1−α. Clearly labeled as a synthetic illustration of the coverage face, not a real-data claim.
- **(Optional) 3-class CBIS probe** of the transition between faces. **Guardrail:** include only if MALIGNANT / BENIGN / BENIGN_WITHOUT_CALLBACK is defensible on clinical merit; present transparently as "we also probe label granularity," explicitly noting binary does not produce coverage loss and why. Not a crutch for a dramatic number.
- **Conditional coverage gap:** worst-group |coverage − (1−α)| for each method.
- **Ablations:** score function (LAC vs APS — **RESOLVED, see §1c**: LAC primary, APS regime-dependent and unexplained, asymmetry not investigated further); calibration-set composition (dropout rate used to populate groups); group granularity (per-pattern vs. present-count); `min_group_size` fallback sensitivity; α sweep; **training regime** (early-stopped vs. 200-epoch) reported transparently per §1b.
- **Generalization:** CBIS ↔ OL3I.

## 8. Metrics
Empirical marginal coverage; per-pattern coverage; worst-group conditional coverage gap; **abstention rate at target coverage** (triage framing, see §7); average set size (secondary, given binary labels); (optional) accuracy/AUROC of f for context.

## 9. Compute plan (fits a 4GB laptop + free cloud GPU bursts)
- Image embeddings: extract **once** on free Colab/Kaggle T4; save `.npy`. Their 4GB card can also do small-batch inference.
- Fusion MLP: tiny; trains in minutes on CPU/your GPU. Modality-dropout training is cheap.
- Conformal calibration + all experiments: post-hoc, seconds on CPU. Dozens of ablation runs per hour.
- "Train for days" budget → optionally fine-tune the image branch for a stronger predictor and a richer ablation.

## 10. Two-week sprint plan
- **Day 1:** final novelty check (OpenReview/arXiv); freeze positioning; start CBIS-DDSM download; **kick off OL3I/AIMI registration in parallel** so it's ready for dataset two.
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