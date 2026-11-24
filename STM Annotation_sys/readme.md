# STM Annotation & Classification System

An operator-in-the-loop toolkit for **screening STM image quality at scale**: convert raw
Nanonis `.sxm` scans into PNG / CSV / JSON records, review them in a PyQt5 annotation
workbench, and train classical + deep models that learn your personal quality judgment —
so the computer can pre-screen the next 10,000 scans before you look at them.

```
raw .sxm scans ──► SXM-SAVER (rename) ──► SXM-png (PNG) ──┐
                                        ──► SXM-csv (CSV) ─┼──► data/ three-way archive
                                        ──► header JSON  ──┘     │
                                                                 ▼
                                              annotation workbench (main.py)
                                                                 │
                                                        labels (JSON per image)
                                                                 │
                                                                 ▼
                                   training (CNN / GBDT) ──► screening engine
```

---

## Table of Contents

1. [Overview](#overview)
2. [Repository Layout](#repository-layout)
3. [Installation](#installation)
4. [Stage 1 — Rename Raw Scans (SXM-SAVER.py)](#stage-1--rename-raw-scans-sxm-saverpy)
5. [Stage 2 — Convert Scans to PNG (SXM-png.py)](#stage-2--convert-scans-to-png-sxm-pngpy)
6. [Stage 3 — Convert Scans to CSV (SXM-csv.py)](#stage-3--convert-scans-to-csv-sxm-csvpy)
7. [Stage 4 — Move Files into the System](#stage-4--move-files-into-the-system)
8. [Running the System](#running-the-system)
9. [Using the Annotation Workbench](#using-the-annotation-workbench)
10. [Training Models](#training-models)
11. [Automatic Screening](#automatic-screening)
12. [Command-Line Tools](#command-line-tools)
13. [Data Formats](#data-formats)
14. [Tips & Troubleshooting](#tips--troubleshooting)

---

## Overview

The system is a two-part workflow:

| Part | What it does |
|---|---|
| **Conversion scripts** (`SXM-SAVER.py`, `SXM-png.py`, `SXM-csv.py`, one level above this folder) | Batch-rename raw Nanonis `.sxm` scans and convert each scan into three synchronized records: a colorized PNG image, a flattened Z-channel CSV matrix (0–255), and a header-parameter JSON. |
| **Annotation & classification system** (this folder) | A PyQt5 desktop app where an operator judges every image (good / uncertain / useless / defective + defect reasons). Every judgment is stored as a JSON annotation. The system trains CNN and gradient-boosted models on those judgments and then predicts quality for unlabeled images, closing the loop. |

Key facts:

- Corpus scale tested: **5,800+ images**, three-way archive (good / useless / bad).
- Images are not fed to the CNN as raw pixels: the model consumes a **307-dimensional
  feature vector** (51 scalar descriptors + a 256-bin intensity histogram) laid out as a
  pseudo-image, so all architectures share exactly the same input.
- Binary mode merges all defect reasons into a single *defective* class and uses a
  **cost-constrained decision threshold** (missing a good image costs 12× more than
  passing a bad one), which matches real screening priorities.

---

## Repository Layout

The conversion scripts live one level above the system folder and write into
year-stamped output folders:

```
benchmark/
├── SXM-SAVER.py                  # Stage 1: batch rename tool (tkinter GUI)
├── SXM-png.py                    # Stage 2: .sxm -> colorized PNG (+ scale_info.json)
├── SXM-csv.py                    # Stage 3: .sxm -> CSV matrix (+ metadata JSON)
├── SXM/                          # raw scans as they come off the instrument
├── 2021 csv/                     # year-stamped conversion outputs (master copies)
├── STM Annotation_sys/           # ← the annotation & classification system (this folder)
│   ├── main.py                   # entry point
│   ├── config.py                 # all paths, label vocabulary, model settings
│   ├── core/                     # annotation manager, training manager, feature extractor
│   ├── models/                   # CNN / GBDT implementations
│   ├── views/                    # PyQt5 main window and widgets
│   ├── utils/                    # archive helpers, report generation, year index
│   ├── scripts/                  # CLI tools (evaluation, migration, import)
│   ├── requirements.txt           # pinned dependencies
│   └── data/                     # ← all working data lives here (created on first run)
│       ├── images/               #   good/ useless/ bad/<reason>/ (the image archive)
│       ├── json/                 #   header-parameter JSON mirror
│       ├── csv/                  #   Z-channel CSV mirror
│       ├── annotations/          #   one JSON annotation per judged image
│       ├── cache/                #   feature cache (training_features.npz)
│       ├── models/               #   trained model checkpoints
│       └── reports/              #   training reports, benchmark splits
└── readme.md                     # conversion-side notes
```

---

## Installation

```bash
# 1. create and activate a virtual environment
python -m venv venv
source venv/bin/activate        # Linux / macOS
venv\Scripts\activate           # Windows

# 2. install the system dependencies
pip install -r "STM Annotation_sys/requirements.txt"

# 3. the conversion scripts additionally need pySPM
pip install pySPM
```

Requirements: Python ≥ 3.10, and a GPU with CUDA is strongly recommended for training
(the system falls back to CPU automatically, and even degrades cuDNN settings and retries
once if a cuDNN error occurs).

---

## Stage 1 — Rename Raw Scans (SXM-SAVER.py)

Raw scans coming off the instrument have inconsistent names. `SXM-SAVER.py` is a small
tkinter GUI that renames them in bulk:

1. Run `python SXM-SAVER.py`.
2. Click the **Add folder** button and select one or more folders containing raw `.sxm`
   files; the list shows everything that will be processed.
3. Enter the rename pattern / target name pieces in the dialog, preview, and apply.

After this stage every scan has a canonical name of the form
`<date>-<sample>-<run>-<index>.sxm` (e.g. `20230206-Cu111_030_grad_M-004.sxm`).
**Do not rename files again later** — the PNG / CSV / JSON records all derive their file
names from the scan name, and the whole archive stays aligned by name.

---

## Stage 2 — Convert Scans to PNG (SXM-png.py)

`SXM-png.py` batch-converts every `.sxm` into a colorized PNG.

1. Open the script and edit the **user parameters** block at the top:

   | Parameter | Meaning |
   |---|---|
   | `INPUT_DIR` | folder that contains the renamed `.sxm` files |
   | `OUTPUT_DIR` | where the PNGs are written (e.g. `2022 png`) |
   | `RECURSIVE` | also process subfolders |
   | `CHANNEL` | `'Current'` for constant-current scans, `'Z'` for topography |
   | `FLATTEN` | for the Z channel: subtract a per-scanline linear fit (removes tilt/offset) |

2. Run it:

   ```bash
   python SXM-png.py
   ```

3. Outputs, per scan:
   - one PNG, colorized with the built-in `STM_BLUE` colormap (black → azure → white,
     matched to the reference Ag(111) image), normalized per-image by percentiles;
   - a shared `scale_info.json` recording scan range, pixel count and the percentile
     normalization window of every file.

The PNG is what the operator will actually judge, so its color scale must match the CSV
values — that is why both scripts share the same normalization window.

---

## Stage 3 — Convert Scans to CSV (SXM-csv.py)

`SXM-csv.py` exports the same scans as numeric matrices:

```bash
python SXM-csv.py                     # uses the parameters in the script
python SXM-csv.py "in folder" "out folder"   # override input/output on the command line
```

Important parameters:

| Parameter | Meaning |
|---|---|
| `CHANNEL` | `'Z'` topography (physical height) or `'Current'` |
| `FLATTEN` | per-scanline linear detrend, kept consistent with `SXM-png.py` |
| `FORMAT` | `'matrix'` = plain pixel matrix (rows = scanlines), `'long'` = x,y,z long table |
| `NORMALIZE` | `True` = rescale every file to integers 0–255 (same window as the PNG); `False` = raw physical values |

Outputs per scan:

- one CSV named `<stem>_Z.csv` (note the `_Z` suffix — the system relies on it);
- one metadata JSON per file, plus a shared `sxm_z_metadata_<year>.json` index that the
  system later uses to display scan parameters (bias, set-point, scan range, …).

PNG and CSV stay byte-for-byte aligned: the PNG's 8-bit color levels are exactly the
CSV's 0–255 integers.

---

## Stage 4 — Move Files into the System

The system keeps **three mirrored trees** plus the annotation store. File names follow a
strict mapping — for a scan with stem `S`:

| Record | Path pattern |
|---|---|
| Image | `data/images/<bucket>/S_Z.png` |
| Header JSON | `data/json/<bucket>/S.json` |
| CSV | `data/csv/<bucket>/S_Z.csv` |
| Annotation | `data/annotations/S_Z.png.json` |

where `<bucket>` is one of `good/`, `useless/`, `bad/<english-reason>/`
(`bad` folders may combine reasons as `bad/A+B/`). **All three mirrors must keep the same
bucket for the same scan** — move image, JSON and CSV together whenever you archive a
file.

Two ways to bring files in:

- **Manual:** create the bucket folder under `data/images/`, `data/json/` and `data/csv/`
  and copy the three records into it. New images appear in the workbench queue
  immediately.
- **Bulk import from another machine/collection:** use the migration helper

  ```bash
  python scripts/import_annotations.py --src <source annotations folder>
  # add --apply to actually copy; default is a dry-run that prints a plan
  # add --overwrite to replace existing local annotations
  ```

  It compares every incoming annotation against the local archive, reports matched /
  already-present / missing / unreadable counts, and only copies when you pass `--apply`.
  A mismatch count of 0 is the green light.

---

## Running the System

```bash
cd "STM Annotation_sys"
python main.py
```

On first launch the app creates the `data/` tree automatically. The main window has
three columns:

| Column | Content |
|---|---|
| Left | archive browser: bucket tree, image list, per-image queue position |
| Middle | the scan image (zoomable), extracted **Features** panel, **Image Info** panel (bias, set-point, scan range, temperature … read from the header JSON) |
| Right | **Classification** panel (the actual judging controls), model architecture selector, training controls, prediction results |

---

## Using the Annotation Workbench

### Judging an image

1. Pick an image from the left list (or use search, see below).
2. Look at the image; zoom with the **mouse wheel**, pan by **dragging**, and reset the
   view with the reset button.
3. In the right panel choose exactly one primary label:
   - **Good image** — analytically usable;
   - **Uncertain** — cannot be judged confidently;
   - **Useless image** — acquired with a deliberately modified tip: the texture comes
     from the tip modification rather than the surface, so the image can no longer speak
     about intrinsic image quality;
   - **Defective image** — then additionally tick **one or more** defect reasons:
     instrument failure, excessive noise, tip problem, drift, blurry image, unstable.
     Multi-label is intentional: a scan can be both noisy and drifted, and the archive
     stores combined reasons such as `bad/blurry+drift/`.
4. Submit with the **Enter/Return** key or the submit button. The next unjudged image
   loads automatically. A per-image JSON annotation is written instantly (see
   [Data Formats](#data-formats)).

### Keyboard shortcuts

| Key | Action |
|---|---|
| `1`–`6` | toggle the corresponding defect reason (mapping shown live in the panel) |
| `9` | submit the current judgment |
| `Enter` / `Return` | submit the current judgment |
| `Ctrl+F` | open **image search** — match by file name, date (first 8 digits of the name) or bucket; jumping to a result re-targets the browse list |
| `Ctrl+L` | open the **label browser** — filter images by primary label and defect reasons (combined include/exact modes) |

### Language

The UI supports Chinese and English; switch it from the combo box at the top and the
whole window retranslates instantly (the choice is remembered via QSettings).

---

## Training Models

Press **Train** in the right panel after labeling. What happens:

1. **Data loading** — only *judged* images enter training (unlabeled, unclassified and
   "uncertain" images are skipped). Features are extracted once and cached in
   `data/cache/training_features.npz` with an mtime-based version stamp, so re-labeling
   does **not** invalidate the cache and the second training run starts almost instantly.
2. **Model choice** — pick one of:
   - CNN backbones: `ResNet-50`, `EfficientNet-B0`, `Swin-Tiny`, `ResNet-18`, all trained
     from scratch on the same 128×128 pseudo-image of the feature vector;
     architecture-specific learning-rate / weight-decay presets are applied automatically
     (see `Config.ARCHITECTURE_PRESETS`), and the selection is remembered across
     sessions;
   - **GBDT backend** (histogram gradient boosting) for the binary task — for the
     screening objective it markedly outperforms the CNNs and is the recommended default.
3. **Binary mode** — tick the binary-classification checkbox in the left panel: all defect
   reasons merge into one *defective* class, uncertain/useless images are excluded, and
   predictions report a single good/defective probability. The binary GBDT uses an
   asymmetric cost (missing a good image = 12, passing a bad one = 5) plus a
   good-recall floor when selecting the operating threshold.
4. **Robustness** — a degenerate-model guard detects collapse (all predictions in one
   class) and retries once with a reduced learning rate; cuDNN / CUDA errors trigger an
   automatic fallback (disable cuDNN, halve the batch) and retry.
5. **Report** — every successful training run writes an HTML report to
   `data/reports/` (loss/accuracy curves, per-class metrics, confusion matrix) and opens
   it in your browser. Models are saved per architecture
   (`data/models/stm_classifier_<arch>.pth`, binary GBDT as `.pkl`), so switching
   architectures never overwrites another model.

### Architecture comparison

| Architecture | Params | Notes |
|---|---|---|
| ResNet-50 | 23.5M | residual baseline, Bottleneck [3,4,6,3] |
| EfficientNet-B0 | 4.0M | compound scaling + SE attention + MBConv, smallest |
| Swin-Tiny | 27.5M | shifted-window hierarchical Transformer |
| ResNet-18 | 11.7M | lightweight residual variant |

All architectures are trained from scratch (`weights=None`) on identical inputs, so
differences come purely from the network structure. For a rigorous comparison use the
CLI (single-split UI training is fast; cross-validation is the publishable number):

```bash
python scripts/compare_architectures.py                    # all four CNNs
python scripts/compare_architectures.py --folds 5 --tag cv5
python scripts/compare_architectures.py --max-samples 500  # quick smoke test
```

Results land in `data/reports/architecture_comparison_<tag>.{json,csv,md}`.

---

## Automatic Screening

After training, the right panel predicts the current image (and can batch-predict the
whole unjudged queue). Predictions show the per-class probabilities, or in binary mode
the good/defective probability with the cost-constrained decision. The operator stays in
the loop: every automatic suggestion can be accepted with one key, or overridden — and
every corrected judgment becomes new training data.

For offline benchmarking of external predictions against the fixed splits:

```bash
python scripts/benchmark_score.py --predictions <csv with seed,image,p_good> --json out.json
```

---

## Command-Line Tools

All CLI tools live in `scripts/` and are run from the system folder
(`python scripts/<tool>.py`):

| Script | Purpose |
|---|---|
| `import_annotations.py` | bulk-import annotations from another collection (dry-run by default; `--apply`, `--overwrite`) |
| `export_benchmark_splits.py` | export the fixed 5-seed train/val/test split files used by the benchmark |
| `benchmark_score.py` | score a predictions CSV against the fixed splits with the asymmetric cost |
| `compare_architectures.py` | multi-architecture / multi-fold training comparison |
| `feature_label_correlation.py` | point-biserial correlation, Mann–Whitney AUC for every descriptor |
| `export_training_report_figures.py` | export paper-style figures from a training report |
| `batch_process.py` | batch utility jobs over the archive |
| `migrate_csv_folders.py` / `migrate_json_folders.py` / `migrate_year_index.py` | one-off archive re-organization helpers |
| `learning_curve.py`, `analyze_resnet50.py`, `run_paper_eval.py` | analysis extras |

---

## Data Formats

### Annotation JSON (`data/annotations/<image name>.json`)

```json
{
  "image": "20230206-Cu111_030_grad_M-004_Z.png",
  "label": "<primary label>",
  "bad_categories": ["<reason 1>", "<reason 2>"],
  "timestamp": "2026-11-04T15:32:10",
  "annotator": "operator-1"
}
```

- `label` is one of **good**, **uncertain**, **useless**, **defective** (stored in the
  app's Chinese UI wording; the mapping is shown live in the classification panel) —
  defective images carry the concrete reason in `label` too (e.g. the wording for
  "blurry image"), with the full multi-label set in `bad_categories`. The defect-reason
  vocabulary is: instrument failure, excessive noise, tip problem, drift, blurry image,
  unstable.
- Optional fields `instrument`, `molecule`, `metal` may be present from the header JSON.
- Files are written merged-style: re-submitting an image updates its annotation without
  touching others. Files must be **UTF-8 without BOM** (a BOM silently hides annotations
  from the reader).
- The annotation filename keeps the image extension: the annotation of `X_Z.png` is
  `X_Z.png.json`.

### Year indexes

`scale_info_<year>.json` (PNG normalization windows) and `sxm_z_metadata_<year>.json`
(scan parameters) live in `data/` and `data/csv/`; the year is taken from the first four
characters of the file names. Multiple year files are merged with later years overriding
earlier ones.

### CSV

Integers normalized to **0–255**, rows = scanlines, columns = pixels, no header
(`FORMAT='matrix'`). The value 255 is the lightest level of the PNG colormap.

---

## Tips & Troubleshooting

- **A newly added image does not show up** — check that the image, its header JSON and
  its CSV are in the same bucket and that the names follow the `_Z` mapping exactly.
- **Annotations disappear after moving machines** — the usual cause is a UTF-8 BOM in
  the annotation JSONs; re-save without BOM, then use `scripts/import_annotations.py`
  to reconcile.
- **Training suddenly crashes with a cuDNN error** — the app retries automatically with
  cuDNN disabled and a halved batch; if it still fails, train on CPU or reduce
  `Config.BATCH_SIZE`.
- **Re-labeled images still train on old features** — the feature cache is keyed on file
  mtimes, so this should not happen; if in doubt delete
  `data/cache/training_features.npz` to force a full re-extraction.
- **Screening too strict / too lenient** — in binary mode adjust the good-recall floor
  in `Config` (`BINARY_MIN_GOOD_RECALL`); raising it recovers more good images at the
  price of more false alarms.
