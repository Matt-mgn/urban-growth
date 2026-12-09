# Charlottetown Urban Growth, 1935–2020: Mapping Farmland Lost to Development

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/UPEI-CS/upei-mcs3950-f2026-computer-vision-group-project-group-4/blob/main/src/analysis.ipynb)

**Team:** Jozef Danielewicz, Matthew Magnan, Uyiosa Erhunmwunse
**Course:** MCS 3950 — Computer Vision, Fall 2026
**Project option:** 4 — Charlottetown Urban Growth

**Research question:** Between 1935 and 2020, how many hectares of agricultural land in Charlottetown and Cornwall were converted to built-up use, which period saw the fastest conversion, and did the towns grow outward from their edges or in jumps?

---

## Status

The analysis is complete for Charlottetown and Cornwall. We are now writing the final report, which is due December 16.

---

## Summary

We cut each year's aerial photo into 64 m × 64 m tiles and labelled a sample of them by hand as **built-up**, **agriculture** or **vegetated**. We trained a small convolutional neural network (CNN) on those labels, then slid it across every photo to map the whole area. Comparing the maps from one year to the next shows which land changed. Random test points that the model never trained on show how far each number can be trusted, and we use them to correct the mapped areas for model error.

**Built-up** covers anything built: houses, yards, commercial and industrial land, streets, roads, parking, farmyards and barns. In the code and the label files this class is called `urban`.

---

## Key results (Charlottetown)

| Measure | Result |
|---|---|
| CNN test accuracy / macro F1 | **83% / 0.79** (665 held-out tiles) |
| Random forest baseline accuracy / macro F1 | 85% / 0.78 (same tiles) |
| Built-up share of land, 1935 → 2020 | **23% → 66%** (map); 22% → 70% (test labels) |
| Farmland converted to built-up, 1935–2020 | **1,532 ± 213 ha** (about 18 ha/year) |
| Fastest of the main periods | **1968–2000: 781 ± 200 ha, 24.4 ± 6.2 ha/year** |
| 1935–1968 | 561 ± 191 ha, 17.0 ± 5.8 ha/year |
| 2000–2020 | 309 ± 142 ha, 15.4 ± 7.1 ha/year |
| Growth pattern | Mostly at the town's edge. Leap-frog growth (more than 300 m from existing town) fell from 6.9% of new built-up land in 1935–1968 to 0.4% in 2000–2020 |

Conversion figures are **error-adjusted** with the test points (Olofsson et al., 2014), with 95% ranges. These are the figures we report. Raw map figures are also in the output tables.

**Reading these numbers:**
- **1958 is a side result.** The 1958 photo covers less land and has handwriting on it. Its map calls 42% of the land built-up, while the test labels give 26%. The main periods therefore skip 1958 (1935–1968 is one period).
- **Accuracy is lower on the older photos:** 75% for 1935, compared with 86–92% for 1968 onward.
- **Vegetated is the weakest class** (F1 0.65), because there are few examples of it.
- **The model's confidence is a useful guide.** Tiles where it is over 95% confident are correct 97% of the time. Tiles where it is under 60% confident are correct 48% of the time.
- Areas are model estimates on a 32 m grid (0.1 ha cells). They are not surveyed property boundaries.

Cornwall is mapped with the Charlottetown model unchanged, so it also tests how well the method works on a town the model has never seen. Its tables and figures are saved to Drive and to `results_bundle.zip`.

---

## How to run it

The whole pipeline is one notebook, `src/analysis.ipynb`, built to run top to bottom in Google Colab.

### What you need

- A Google account with access to the course's shared imagery folders on Google Drive
- Google Colab, ideally with a **T4 GPU** (on a CPU, the mapping step is several times slower)
- The five ground-truth label files, `labels_*.json`, in `src/` (already committed)

Colab already has every package the notebook uses: numpy, pandas, matplotlib, Pillow, opencv-python, torch, scikit-learn, scipy and scikit-image. The notebook downloads the course helper `tilekit.py` if it is missing.

### Steps

1. Open `src/analysis.ipynb` in Colab (use the badge at the top of this page).
2. **Runtime → Change runtime type → T4 GPU.**
3. **Runtime → Run all**, and allow Google Drive access when asked.

The notebook runs every step for Charlottetown and shows its tables and figures as it goes. Next, it repeats every step for Cornwall, printing one line per step. Finally, it zips both sites' results into `results_bundle.zip` and downloads the file.

Every slow step saves its output to Drive and is skipped on the next run. Rerunning is fast and overwrites the same files instead of making copies.

### Input data

The notebook expects one PNG per year (`1935.png`, `1958.png`, `1968.png`, `2000.png`, `2020.png`) in each site's shared folder:

```
/content/drive/MyDrive/urban_growth/shared_both_groups/charlottetown/
/content/drive/MyDrive/urban_growth/group2_cornwall/cornwall/
```

Both image sets are 1 m per pixel, as stated in their `info.txt`. The 2020 photo is in colour, but every year is converted to greyscale so all years are treated alike.

To run outside Colab, change the `PHOTOS`, `CLEAN` and `RESULTS` paths in the settings cell (Part 0).

### Common situations

| Situation | What to do |
|---|---|
| Colab disconnected | Run all again. Finished steps are skipped. |
| New or corrected labels | Commit the `labels_*.json` file to `src/` and Run all. The model, maps, tables and figures update themselves. |
| A year's labels are missing | The run stops at Part 3. Label that year (see the notebook), commit the file, and Run all. |
| Force a step to run again | Add `"clean"`, `"tiles"`, `"train"` or `"maps"` to `REDO`, run, then empty `REDO`. If you redo `"clean"`, also add `"tiles"` and `"train"`. |
| Old files left on Drive | The tidy-up cell lists them. Set `DELETE_OLD = True` to remove them. |

---

## Pipeline

| Part | What it does |
|---|---|
| **1 · Photos** | Blacks out water using the 1968 coastline in every year, paints over the pen marks on Charlottetown 1958, and evens out brightness (flat-field correction and one contrast stretch per year) |
| **2 · Sample points** | Draws a fixed set of points once and saves them to `points.csv`. Charlottetown has 400 (150 random test points, plus 250 training points spread across smooth, medium and busy areas). Cornwall has 100 random test points. |
| **3 · Labelling** | Cuts a 64 m tile at each point in each year and builds browser labelling pages with `tilekit.py`. Classes: built-up, agriculture, vegetated, or skip. |
| **4 · Model** | Trains a four-block CNN on Charlottetown, with class-weighted loss and rotation/flip augmentation. All years of a point stay on the same side of the train/validation split. Also compares it with a random forest using 34 tone, edge and texture features. |
| **5 · Maps and change** | Slides the CNN over each photo (64 m window, 32 m step) and calculates area per class, farmland converted to built-up in each period, and edge versus leap-frog growth |
| **6 · Trust checks** | Compares the maps with the test labels, gives error-adjusted areas with 95% ranges, checks whether confidence tracks accuracy, and looks at what went wrong with the 1958 map |
| **7 · Poster figures** | Saves every poster figure as a PNG in `figures/` |

---

## Outputs

All outputs are written to Google Drive. Charlottetown uses the folders below; Cornwall uses the same folders with `_cornwall` added to the name.

| Folder | Contents |
|---|---|
| `cv_team/03_clean/` | Cleaned photos, water mask, sample points, tiles, labelling pages |
| `cv_team/04_results/` | Trained model (Charlottetown only), maps, every table as CSV |
| `cv_team/04_results/figures/` | Poster figures |

| Output | What it is |
|---|---|
| `maps_cnn.npz`, `maps_cnn.png` | Land-use maps for all five years |
| `area_by_year.csv` | Area of each class by year |
| `conversion_by_interval.csv` | Farmland converted to built-up, and the yearly rate, for each period |
| `growth_pattern.csv`, `growth_pattern.png` | Edge versus leap-frog growth |
| `cnn_test_predictions.csv`, `cnn_confusion.csv`, `cnn_accuracy_by_year.csv` | CNN test results |
| `rf_test_predictions.csv`, `classical_vs_cnn.csv`, `rf_feature_groups.csv` | Random forest baseline and comparison |
| `dataset_tiles.npz`, `cnn_tiles.pt` | Labelled tile dataset and trained CNN |

---

## Repository layout

```
.
├── README.md
└── src/
    ├── analysis.ipynb      # the full pipeline
    └── labels_*.json       # hand labels exported from the labelling pages
```

---

## Data

The aerial imagery is **not in this repository**. The files are large, and redistribution is restricted.

- **Source:** shared course imagery for Charlottetown and Cornwall (1935, 1958, 1968, 2000 and 2020 mosaics)
- **Access:** through the course's shared Google Drive folders, or ask the team
- **Labels:** about 1,800 usable labelled Charlottetown tiles in the five `labels_*.json` files in `src/`. Skipped tiles are left out.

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

The repository is worth **10% of the project mark** and is graded on *how the work developed*, not only on what it ends up containing.

| Expectation | What it means |
|---|---|
| Sustained activity | Commits spread across the project period, not bunched at the end |
| Meaningful commit messages | `fix registration drift on 1958 tiles`, not `update`, `stuff` or `asdf` |
| Visible iteration | Things tried, failed and changed. Dead ends are expected: delete them in a later commit rather than hiding that they happened |
| All members contributing | Every member has commits under their own identity |
| Working state at milestones | It runs at the progress report checkpoint, or the README says plainly what does not |
| Reproducibility | The "How to run it" section above, filled in properly |

---

## Use of generative AI

| Tool | Used for | Where it shows up |
|---|---|---|
| Claude (Anthropic) | Planning next steps, writing most of the analysis code, debugging, suggesting how to read our results, and rewriting this README | `src/analysis.ipynb`, `README.md` |
| ChatGPT | An earlier update of the README against the notebook | `README.md` |

**Our own work:** all ground-truth labelling (about 2,300 tiles, including a full relabelling session together), running and checking the pipeline in Colab, and the key decisions: the class definitions, counting roads and barns as built-up, dropping 1958 from the headline results, and adding Cornwall. We checked AI-written code against our labels and by eye, and revised all text before using it.

## Reference

Olofsson, P., Foody, G. M., Herold, M., Stehman, S. V., Woodcock, C. E., & Wulder, M. A. (2014). Good practices for estimating area and assessing accuracy of land change. *Remote Sensing of Environment*, 148, 42–57.
