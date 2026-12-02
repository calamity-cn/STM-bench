# STM-Bench: An Operator-Grounded Benchmark for Image-Quality Screening in Scanning Tunnelling Microscopy

End-to-end toolchain that turns the routine output of a laboratory scanning tunnelling microscope (STM) into a fully traceable, annotated image-quality benchmark:

1. **Acquisition renaming** — batch-rename raw `.sxm` scan files
2. **Format conversion** — render scans to PNG images and standardized CSV scan-line arrays, with per-image metadata
3. **Annotation & archive** — a PyQt5 workbench in which a trained operator labels every image (good / uncertain / useless / defective + multi-label defect reasons), mirrored into a three-way archive
4. **Classifier training & screening** — train CNN classifiers (or a cost-sensitive GBDT for binary good/defective screening) on the operator labels, then pre-flag likely-defective images
5. **Paper figures** — reproduce the corpus statistics and analysis figures

> Detailed documentation of the annotation system lives in [`STM Annotation_sys/readme.md`](STM%20Annotation_sys/readme.md).

---

## Repository Layout

```
.
├── supplementary py/        # conversion pipeline & analysis scripts (see table below)
├── STM Annotation_sys/      # annotation workbench, training & screening system
│   ├── main.py              # entry point (PyQt5 GUI)
│   ├── config.py            # central configuration (paths, model, training)
│   ├── core/                # annotation / training / prediction managers
│   ├── models/              # classifier backends (CNN, GBDT)
│   ├── views/               # PyQt5 widgets & dialogs
│   ├── utils/               # data loading, features, reports, archiving
│   ├── scripts/             # CLI utilities, tests, benchmark tooling
│   └── readme.md            # full system documentation
├── SXM/                     # sample raw Nanonis SXM scans for pipeline demos
└── requirements.txt
```

## Pipeline Scripts (`supplementary py/`)

| Script | Purpose | Input → Output |
|---|---|---|
| `SXM-SAVER.py` | Tkinter GUI for batch-renaming raw SXM scan files collected across sessions | selected folders → renamed `.sxm` files |
| `SXM-png.py` | Render each scan to a topography PNG (pySPM + STM_BLUE colormap, percentile contrast normalization); records the pixel scale of every image | `SXM/*.sxm` → `output/png/*.png` + `data/scale_info_<year>.json` |
| `SXM-csv.py` | Convert the Z channel of every scan to a 0–255 integer scan-line array (CSV); writes one metadata record per image | `SXM/*.sxm` → `output/csv/*_Z.csv` + `data/csv/sxm_z_metadata_<year>.json` |
| `extract_sxm_params.py` | Parse the full parameter block of a single SXM file (bias, current, scan range, pixel grid, ...) into JSON | one `.sxm` file → parameter dict / JSON |
| `backup.py` | Legacy scikit-learn classifier kept for reference (pre-PyTorch baseline) | — |
| `redraw_classification_pie.py` | Corpus composition donut chart (good / defective / useless + 25 defect-reason combinations) | annotations → `figures/classification_pie.{svg,pdf}` |
| `redraw_feature_label_correlation.py` | Single-descriptor AUC chart: interpretable image statistics vs. operator labels | report CSV → `figures/feature_label_correlation.png` |
| `redraw_feature_label_correlation_si.py` | Extended feature–label correlation analysis for the supplementary information | report CSV → `figures/si/Feature-Label Correlation Analysis.{svg,pdf,png}` |
| `redraw_metal_surface_bars.py` | Corpus composition by material system and substrate surface | annotations → `figures/new/{material,surface}_bars.{svg,pdf,png}` |
| `redraw_temperature_bars.py` | Corpus composition by sample temperature | annotations → `figures/new/temperature_bars.{svg,pdf,png}` |
| `redraw_yearly_sxm_bars.py` | Scan-file counts grouped by acquisition period | built-in statistics → `figures/yearly_sxm_bars.png` |

All scripts resolve their input/output folders **relative to the repository root** (two levels above the script), so the repository can be cloned anywhere without path edits.

## Workflow

```
 raw .sxm scans
       │
       ▼  SXM-SAVER.py          (batch rename)
 renamed .sxm files
       │
       ├──▶ SXM-png.py ──▶ PNG topography images        ┐
       ├──▶ SXM-csv.py ──▶ CSV scan-line arrays (0-255)  ├─ one record per scan
       └──▶ extract_sxm_params.py ──▶ scan metadata JSON ┘
                    │
                    ▼  STM Annotation_sys (main.py)
        operator labels: good / uncertain / useless / bad
        + multi-label defect reasons (blur, noise, tip, drift,
          instability, instrument malfunction)
                    │
          ┌─────────┴──────────┐
          ▼                    ▼
   three-way mirrored     classifier training
   archive (image /       (CNN architectures or
   annotation / raw       cost-sensitive GBDT),
   CSV, one-to-one)       automatic screening
          │                    │
          └─────────┬──────────┘
                    ▼
        redraw_*.py ──▶ corpus statistics & paper figures
```

## Installation

```bash
git clone https://github.com/<user>/STM-Bench.git
cd STM-Bench

# conversion pipeline
pip install numpy matplotlib pySPM Pillow

# annotation & classification system
pip install -r requirements.txt
```

Python 3.11 is recommended. The annotation system additionally requires **PyQt5** (included in `requirements.txt`).

## Quick Start

```bash
# 1. Rename raw scans (GUI)
python "supplementary py/SXM-SAVER.py"

# 2. Convert the sample scans shipped with this repository
python "supplementary py/SXM-png.py"
python "supplementary py/SXM-csv.py"

# 3. Inspect all acquisition parameters of one scan
python "supplementary py/extract_sxm_params.py" SXM/001.sxm

# 4. Launch the annotation workbench
cd "STM Annotation_sys"
python main.py
```

The `SXM/` folder contains nine sample Nanonis scans so that steps 2–3 can be run immediately after cloning.

## The Annotation System

The workbench presents each image with its scan-line profile and metadata; the operator assigns one of four primary labels and, for defective images, any combination of six defect reasons. Every judgment is written to a per-image JSON record and propagated to a mirrored three-way archive in which the PNG image, the annotation JSON and the CSV scan-line array share one directory tree — keeping each decision traceable and reversible.

On top of the labels, the system trains:

- **Multi-class CNNs** (ResNet18 / EfficientNet / Swin / MobileNet presets) on 307-dimensional image features
- **A cost-sensitive GBDT** for binary good/defective screening, with asymmetric misclassification costs and a minimum good-image recall constraint

See [`STM Annotation_sys/readme.md`](STM%20Annotation_sys/readme.md) for the complete manual: keyboard shortcuts, training options, automatic screening, CLI tools and troubleshooting.

## Data Availability

The annotated corpus (PNG images, annotation records, CSV scan-line arrays and metadata) is archived on Science DB: **https://doi.org/10.57760/sciencedb.01bl3** and Hugging Face **https://huggingface.co/datasets/calamity-CN/STM-bench**.

## License

Code is released under the [MIT License](LICENSE). The dataset is distributed under [CC-BY 4.0](https://creativecommons.org/licenses/by/4.0/).
