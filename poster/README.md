# Poster figures — MC² (MICCAI / MLMI)

Thirteen figures for the poster version of *Guarantees That Survive a Missing
Scan: Modality-Conditional Conformal Prediction for Multimodal Medical
Diagnosis*.

Each one is a 400-dpi `.png` (for laying out in PowerPoint / Illustrator /
Inkscape) **and** a vector `.pdf` — use the PDF if the poster is built in LaTeX
or if anything will be rescaled, so the type stays sharp.

Every number comes from the paper's own result CSVs or from a rerun of the
headline pipeline. Nothing here is illustrative-only; per-figure sources are
listed below.

---

## Tier 1 — the six that carry the poster

| File | Size (in) | What it does |
|---|---|---|
| `01_teaser` | 13 × 5.9 | **Graphical abstract.** One real CBIS patient, three arrival patterns, prediction sets as pills. The scan-less card is where marginal CP returns `{benign, malignant}` and MC² returns `{benign}`. |
| `02_method` | 17.5 × 9.2 | **Method.** Top: the pooled calibration histogram with one q̂. Bottom: the same scores split into three Mondrian cells, each with its own q̂ₘ, the patient's mask routed into the matching one. Eq. (1) and (2) in a boxed inset. |
| `03_mechanism` | 16.5 × 7 | **The mechanism** (new — the paper argues this in prose only). Complete-modality and image-missing score densities overlaid, pooled threshold as a vertical line, the cell's ceiling marked, the shift arrowed. Left = high prevalence, right = the same data at 4.4%. |
| `04_quadrant` | 11 × 7.6 | **Replaces Table 1.** Coverage × actionability plane with the target line and the two bad corners shaded; each marginal→MC² pair joined by an arrow. |
| `05_prevalence_swap` | 14 × 7 | **Replaces Table 2.** Four lanes on a coverage axis; two arrows cross the target line in opposite directions when only the positive rate changes. |
| `06_synthetic_multiclass` | 11.5 × 7.6 | **Paper Fig. 1, enlarged**, with the ≈45 pp gap bracketed between the two flatlines. |

`03b_mechanism_ecdf` (17 × 6) is an alternative take on figure 3: the same two
thresholds read off empirical CDFs instead of densities, in three panels
(CBIS, CBIS-at-4.4%, OL3I). Use whichever reads better at your column width —
the ECDF version is more precise about *where* 1−α is read off, the density
version is faster to grasp from two metres away.

## Tier 2 — the compact results strip

| File | Size (in) | What it does |
|---|---|---|
| `07_coverage_heatmap` | 15.5 × 5.6 | Patterns × runs × method, coloured by signed deviation from 0.90. Compresses the "other patterns, for completeness" paragraph into one tile: the image-missing row lights up, everything else stays neutral. |
| `08_actionability_bars` | 14.5 × 7 | Marginal / imputation+marginal / MC², with the coverage each bar was bought at printed on it and a ✕ on any bar that under-covers. |
| `09_ablation_strip` | 18 × 5.8 | α sweep · τ sweep (the clean collapse onto marginal once τ exceeds the cell size) · LAC vs APS, including the arm where APS reverses. |

## Tier 3 — visual texture

| File | Size (in) | What it does |
|---|---|---|
| `10_case_gallery` | 17.5 × 13.2 | Six real patients: the mammogram ROI or L3 CT slice that existed but never arrived, the tabular record that did, and both methods' sets. Drawn from the cases where the two methods disagree. |
| `11_key_numbers` | 17 × 4.9 | Four stat tiles for the Key Findings sidebar: 0.728 · 0 → 24.5% · −45 pp · 3 scalars. |
| `12_case_strip` | 16.5 × 7.2 | Twelve OL3I patients per true class with their prediction sets — the population-scale companion to the gallery, showing that the misses concentrate on the patients who have the disease. |

I did not build the DINOv2 embedding projection (the optional twelfth item);
it is decorative rather than load-bearing, so it is only worth adding if a hole
opens up in the layout.

---

## Suggested layout

Your cut-to-six list works as a three-column poster:

```
┌ column 1 ──────────────┬ column 2 ──────────────┬ column 3 ──────────────┐
│ 01_teaser (spans 1-2 across the top, or sits at the top of column 1)     │
├────────────────────────┼────────────────────────┼────────────────────────┤
│ Background / problem   │ 04_quadrant            │ 11_key_numbers         │
│ 02_method              │ 03_mechanism           │ 06_synthetic_multiclass│
│                        │ 05_prevalence_swap     │ 10_case_gallery        │
└────────────────────────┴────────────────────────┴────────────────────────┘
```

If space tightens, 07/08/09 fold into a single narrow results strip, and
12_case_strip is the first thing to cut (10 does the same job with pictures).

---

## Data sources per figure

- **04, 05, 07, 08, 09** — `modality-conformal/results/*/coverage_sweep_summary.csv`
  at test image-missingness rate 0.5 (the column Table 1 reports), plus
  `prevalence_mechanism_table.csv`, `alpha_sweep_ablation_summary.csv` and
  `min_group_size_ablation_summary.csv`. 30 seeds; 04 and 08 show ±1 s.d. (04 now 95% CI) as
  labelled.
- **06** — `results/synthetic_multiclass/coverage_sweep_summary.csv`.
- **01, 02, 03, 03b, 10, 12** — `case_data.npz`, written by
  `dump_case_data.py`, which reruns the headline pipeline (same split, same
  dropout, LAC, α = 0.1) for one seed and dumps the calibration scores,
  thresholds, per-patient probabilities under each availability mask, and the
  resulting prediction sets. These figures are labelled as single-seed on their
  face, and every coverage number quoted on them is the 30-seed mean.
- **01, 10** also read the raw CBIS-DDSM ROIs and OL3I L3 slices through
  `poster_images.py`, which rebuilds the exact crop/window the encoder saw and
  caches each tile under `cache/`. The cached PNGs ship with this folder, so
  the figures re-render without the ~10 GB of raw data.
- **02, 11** carry hard-coded numbers from the paper (Tables 1–2, Fig. 1, and
  the per-class coverages in the Limitations paragraph).

## Regenerating

```bash
python poster/dump_case_data.py        # once; writes poster/case_data.npz (~1 min)
python poster/fig_01_teaser.py         # …and so on for each fig_*.py
```

Run from the repository root (the parent of `modality-conformal/`). Needs
numpy, pandas, matplotlib, torch, Pillow, h5py — the environment the
experiments already used.

## House style

`poster_style.py` holds the whole visual system, so changing it once changes
every figure. The target is a figure from a NeurIPS/ICML paper rather than a
slide: white ground, square corners, hairline neutral rules (0.8 pt, `#333333`),
caption-style headers instead of headline type, and Arial/Helvetica throughout
with STIX-sans mathtext for equations.

Two hues carry the argument — slate `#2B5C8F` for MC², terracotta `#C05A46` for
marginal split CP. They clear colour-blind separation against each other on
white (worst-case protan ΔE 14.8, normal-vision ΔE 25.3; floors are 8 and 15),
and each series also carries its own marker and dash pattern, so the figures
survive greyscale printing. The third slot, muted gold `#B79A2E` for the
imputation baseline, clears CVD separation (ΔE 11.0 vs terracotta) but sits
below 3:1 contrast on white, so it is only ever used directly labelled. Slate
measures a hair under the chroma floor (0.099 vs 0.10) — deliberate, since a
muted palette was the brief.

A missing modality is a grey diagonal hatch (or a translucent grey mask over
the real image, where the point is that the image exists) with a boxed
`not acquired` tag — never a coloured cross-out. Deep terracotta `#8F3521` is
reserved for one meaning: a broken guarantee, in text and rules only, never as
a fill.

Type is sized at each figure's own scale, so a 13-inch-wide figure reads like a
full-width paper figure. If you change a figure's size, change it in the script
rather than scaling the PNG, so the type stays proportionate.
