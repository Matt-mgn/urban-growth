<!--
  MCS 3950 project repository — template
  ======================================
  Replace everything in <angle brackets>. Delete these HTML comments as you go.
  Fill the top three sections in on day one; they take five minutes and they
  are what the instructor reads first.
-->

# Charlottetown Urban Growth, 1935–2020: Mapping Farmland Lost to Development

**Team:** Jozef Danielewicz, Matthew Magnan, Uyiosa Erhunmwunse
**Project option:** 4 — Charlottetown Urban Growth
**Research question:** Between 1935 and 2020, how many hectares of agricultural land in Charlottetown and Cornwall were converted to urban use, and which time interval had the highest annual rate of conversion?


---

## Status

<!-- Keep this current. Two lines. It is the first thing anyone reads. -->
<Where the project is right now, and what you are working on next.>

Core analysis completed. All five aerial mosaics (1935, 1958, 1968, 2000 and 2020) have been cleaned and assessed. Ground-truth labels were collected, a three-class convolutional neural network (CNN) was trained and tested, land-use maps were generated, and agricultural-to-urban conversion was calculated. A classical random forest baseline and independent checks against held-out manual labels were also completed. The CNN reached 87% accuracy (macro F1 0.82) on 659 held-out tiles, compared with 86% (macro F1 0.77) for the random forest. The fastest estimated agricultural-to-urban conversion occurred in 1968–2000: 936 ha, or 29.2 ha/year. The 1958 map has a known urban overprediction issue and is treated as supplementary.

Last updated: 2026-11-23

---

## How to run this

> This section is graded. A reader who has never seen your project should be
> able to reproduce your figures from it.
>
> *The pipeline is implemented in src/analysis.ipynb and is designed to run from top to bottom in Google Colab. Intermediate results are cached; set REDO to include "clean", "tiles", "train" or "maps" to rerun a stage.*

### What you need

- Google Colab with Google Drive mounted and access to the shared aerial imagery; local execution requires adapting the Colab/Drive paths.
- Python packages: numpy, pandas, matplotlib, Pillow, opencv-python, torch, scikit-learn, scipy, scikit-image.
- The course provided tilekit.py helper, which the notebook downloads if it is missing (requires access to the course source URL).
- Sufficient RAM and storage for large mosaics, tile arrays, trained models and full-image predictions. GPU acceleration is helpful for CNN training, but the notebook can use CPU.
-The five exported labels_*.json files for reproducing the trained models and evaluation without relabelling.

```bash
```

### What data it expects

Five PNG files, one per year, in a single folder. The pixel-to-metre scale is being calibrated from known landmark distances and should not yet be assumed to be exactly 1 m/pixel:

urban_growth/shared_both_groups/charlottetown/
  1935.png
  1958.png
  1968.png
  2000.png
  2020.png   
The notebook defaults to:
  BASE    = "/content/drive/MyDrive/urban_growth/shared_both_groups/charlottetown/"
  CLEAN   = "/content/drive/MyDrive/cv_team/03_clean"
  RESULTS = "/content/drive/MyDrive/cv_team/04_results"
  YEARS   = [1935, 1958, 1968, 2000, 2020]
  PIXEL_M = 1.0
  REDO    = []

PIXEL_M = 1.0 follows the image set's info.txt as described in the notebook. The optional independent three-landmark check is coded but has not been completed (MEASURED_M values remain None).The 2020 image is colour; all years are converted to grayscale for the classifier. The original aerial imagery is not committed to this repository


```

**The imagery is not in this repository** — see [Data](#data) below.

### The pipeline, end to end

1. **Load and clean the imagery** — read all five mosaics, convert to grayscale, remove selected handwritten marks from 1958 by inpainting, apply flat-field correction and a global contrast stretch. Save arrays, usable masks and previews under CLEAN.
2. **Build common masks** — derive the water mask from the 1968 reference and calculate usable-image masks and the common land footprint across all years.
3. **Check year to year alignment** — use tiled phase correlation on edge maps relative to 1968 to assess residual displacement; no additional image registration transform is applied.
4. **Set pixel size** — use the stated 1 m/pixel scale for area calculations. The optional landmark-distance cross-check remains unfilled.
5. **Generate ground truth sample points** — use 400 reproducible spatial locations: 150 random test points and 250 texture-stratified training points, shared across years where photographs are available.
6. **Label ground truth** — cut 64 m × 64 m image tiles, use the tilekit.py browser labeller and import the five year-specific JSON exports. Labels are urban, agriculture, vegetated and skip; skipped or missing labels are excluded.
7. *Prepare and train the CNN* split tiles by point ID to avoid using the same location in different years across train/validation; keep test locations held out. Train a four-block PyTorch CNN using class-weighted loss and rotation/flip augmentation; save dataset_tiles.npz and cnn_tiles.pt under RESULTS.
8. *Evaluate classification* calculate overall, class-wise and year-wise performance on held-out tiles and compare against a random forest using tone, edge and texture features.
9. *Generate maps* — run sliding-window CNN predictions on usable land using 64 m tiles and a 32 m stride; save maps and visualizations for each year.
10. *Measure and validate change* — calculate mapped land use areas, agriculture to urban transitions and annual rates; compare results against independent random test point labels and investigate growth patterns and classification limitations.

The notebook can generate labelling pages via DOWNLOAD_YEAR and import exported labels. On a fresh run, ensure the five supplied JSON label files are available where the notebook expects them.

Ground-truth records: 1935: 384; 1958: 277; 1968: 385; 2000: 385; 2020: 385. The resulting dataset contains 1,784 usable labelled tiles, with 32 skipped records and one unlabelled tile excluded.

## Key Results

| Measure | Result |
|---------|--------|
| CNN held-out accuracy / macro F1 | **87% / 0.82** (659 tiles) |
| Random forest held-out accuracy / macro F1 | **86% / 0.77** (same tiles) |
| Urban share of mapped land (1935 → 2020) | **12.3% → 66.3%** |
| Fastest agriculture → urban conversion | **1968–2000: 936 ha (29.2 ha/year)** |
| 1935–1968 conversion | **679 ha (20.6 ha/year)** |
| 2000–2020 conversion | **424 ha (21.2 ha/year)** |
| Direct 1935–2020 agriculture → urban comparison | **1,821 ha** |



The direct 1935–2020 figure is not the sum of intermediate-interval conversions. The 1958 map overestimates urban share (27.7% mapped versus about 14.9% in the independent test labels), so comparisons involving 1958 should be treated cautiously. The 2020 map may undercount urban land (66.3% mapped versus about 74.6% in test labels). Area values are model estimates at 32 m map-cell spacing, not surveyed parcel boundaries.


### Which script produces which figure

<!-- Fill this in as you write the report, not the night before. -->

| Figure / table or output | Produced by | Notes |
|---|---|---|
| `maps_cnn.png`, `maps_cnn.npz` | `src/analysis.ipynb` | Classified land-use maps for all five years |
| `area_by_year.csv` | `src/analysis.ipynb` | Urban, agriculture and vegetated area by year |
| `conversion_by_interval.csv` | `src/analysis.ipynb` | Agricultural-to-urban conversion and annual rates |
| `cnn_test_predictions.csv`, `cnn_confusion.csv`, `cnn_accuracy_by_year.csv` | `src/analysis.ipynb` | Held-out CNN evaluation |
| `growth_pattern.csv`, `growth_pattern.png` | `src/analysis.ipynb` | Contiguous versus leap-frog urban growth |
| `rf_test_predictions.csv`, `classical_vs_cnn.csv`, `rf_feature_groups.csv` | `src/analysis.ipynb` | Random forest baseline and comparison |
| `dataset_tiles.npz`, `cnn_tiles.pt` | `src/analysis.ipynb` | Prepared dataset and trained CNN |

---

## Repository layout

```
The notebook is in `src/analysis.ipynb`. Its configured Google Drive output directories are `CLEAN` (preprocessed imagery, masks, tiles and labels) and `RESULTS` (datasets, model, maps, figures and tables). The five `labels_*.json` files contain exported manual labels. Large aerial mosaics and intermediate arrays should remain outside Git. Confirm the repository's actual directory names and tracked files before final submission; do not assume every generated result has been committed.

---

## Data

The aerial imagery is **not committed to this repository** — it is large and its
redistribution is restricted. Commit code, configuration, and small result
artefacts only.

- **Source:** Shared course imagery for Charlottetown and Cornwall (five mosaics: 1935, 1958, 1968, 2000 and 2020); the notebook references the image set's `info.txt` for the 1 m/pixel scale.
- **To obtain it:** Use the shared course Google Drive folder or ask the team for access; the repository does not include the original mosaics.
- **Preprocessing already applied:** Grayscale conversion, targeted 1958 handwriting inpainting, flat-field correction, global contrast stretch, usable-photo masks, 1968-based water mask and common land footprint. Alignment was assessed but no further registration transform applied.
- **Ground-truth labels:** Five exported year-specific JSON files (`labels_1935_land.json`, `labels_1958_labels.json`, `labels_1968_labels.json`, `labels_2000_labels.json`, `labels_2020_labels.json`).

---

## Milestones

| Milestone | Due | Done |
|---|---|---|
| Team formation & project ranking | Fri Sept 25 | [ ] |
| Project proposal (1 page) | Mon Oct 5 | [ ] |
| Progress report (2–3 pages + repo link) | Mon Nov 9 | [ ] |
| Poster session — Day 1 | Mon Dec 7 | [ ] |
| Poster session — Day 2 | Wed Dec 9 | [ ] |
| Final report (6–8 pp, IEEE format) | Wed Dec 16 | [ ] |
| Repository development history | Wed Dec 16 | [ ] |

---

## How this repository is graded

<!-- Leave this section in place. It is here so nobody can say they didn't know. -->

The repository is worth **10% of the project mark** and is graded on *how the
work developed*, not only on what it ends up containing. A repository whose
entire history is one commit made the night before the deadline scores poorly
no matter how good the final code is.

| Expectation | What it means |
|---|---|
| Sustained activity | Commits spread across the project period, not bunched at the end |
| Meaningful commit messages | `fix registration drift on 1958 tiles` — not `update`, `stuff`, `asdf` |
| Visible iteration | Things tried, failed, changed. Dead ends are expected — delete them in a later commit rather than hiding that they happened |
| All members contributing | Every member has commits under their own identity |
| Working state at milestones | It runs at the progress report checkpoint, or the README says plainly what does not |
| Reproducibility | The "How to run this" section above, filled in properly |

**Before your first commit:** set your Git identity, or your work will be
credited to somebody else.

```bash
git config user.name  "Your Name"
git config user.email "your@email.com"
```

If you pair-program, say so in the commit message (`co-authored with ...`) so
the history reflects what actually happened.

---

## Use of generative AI

| Tool | Used for | Where it shows up |
|---|---|---|
| Claude (Anthropic) | Planning next steps, writing most of the analysis code, debugging, and suggesting how to read our results | `src/analysis.ipynb` |
| ChatGPT | Updating the README against the notebook | `README.md` |

**Our own work:** all ground-truth labelling (about 2,300 tiles, including a full relabelling session together), running and checking the pipeline in Colab, and the key decisions: the class definitions, counting roads and barns as built-up, dropping 1958 from the headline results, and adding Cornwall. We checked AI-written code against our labels and by eye, and revised all text before using it.
