# ASD Classification Using Functional Connectivity from rs-fMRI

**Course:** CS/CE 351/363 — Artificial Intelligence  
**Author:** Shahmir Chaudhry

## Overview

This project implements a machine-learning pipeline that classifies **Autism Spectrum Disorder (ASD)** from resting-state functional MRI (rs-fMRI) brain scans. The approach follows a three-stage pipeline:

1. **Connectivity Calculation** — Pearson correlation matrices between ROI time-series  
2. **Dimensionality Reduction** — StandardScaler + PCA (95% variance retained)  
3. **Classification** — SVM, MLP (ANN), and Gaussian Naïve Bayes

Data is sourced from the **ABIDE Preprocessed** dataset (CPAC pipeline, band-pass filtered, no GSR).

## Installation

```bash
# Create a virtual environment (recommended)
python -m venv venv
venv\Scripts\activate        # Windows
# source venv/bin/activate   # Linux/macOS

# Install dependencies
pip install -r requirements.txt
```

## Usage

```bash
# Run all classifiers on the AAL atlas (default)
python main.py

# Choose atlas and classifier
python main.py --atlas harvard_oxford --classifier SVM

# Custom data directory and fold count
python main.py --data-dir ./my_data --folds 5

# See all options
python main.py --help
```

### CLI Arguments

| Argument | Default | Description |
|---|---|---|
| `--atlas` | `aal` | Brain atlas (`aal`, `dosenbach`, `cc200`, `cc400`, `ez`, `harvard_oxford`, `tt`) |
| `--classifier` | `all` | Classifier name or `all` |
| `--data-dir` | `./data/raw` | ABIDE download/cache directory |
| `--output-dir` | `./results/` | Where to save results & plots |
| `--folds` | `10` | Number of CV folds |

## Project Structure

```
AI/
├── README.md
├── requirements.txt
├── .gitignore
├── config/
│   ├── __init__.py
│   └── settings.py              # Atlas defs, classifier configs, constants
├── data/
│   ├── __init__.py
│   ├── loader.py                # ABIDE download via nilearn
│   └── preprocessing.py         # StandardScaler + PCA pipeline
├── features/
│   ├── __init__.py
│   └── connectivity.py          # FC matrix computation & flattening
├── models/
│   ├── __init__.py
│   └── classifiers.py           # SVM, MLP, GaussianNB factory
├── evaluation/
│   ├── __init__.py
│   └── metrics.py               # Stratified k-fold CV, CSV/JSON export
├── visualization/
│   ├── __init__.py
│   └── plots.py                 # Confusion matrices, bar charts, heatmaps
├── main.py                      # CLI entry point
└── results/                     # Auto-created output directory
```

## Methodology

### Data
- **ABIDE Preprocessed** (Autism Brain Imaging Data Exchange)
- Preprocessed with the **CPAC pipeline**, band-pass filtered, no global signal regression
- **7 Brain Atlases:**

| Atlas | ROIs | Type |
|---|---|---|
| **AAL** | 116 | Anatomical |
| **Dosenbach** | 160 | Functional |
| **CC200** | 200 | Functional clusters |
| **CC400** | 392 | Functional clusters |
| **EZ** (Eickhoff–Zilles) | 116 | Anatomical |
| **Harvard-Oxford** | 110 | Anatomical |
| **TT** (Talairach–Tournoux) | 97 | Anatomical |

### Feature Extraction
- Pearson correlation between all ROI pairs → functional connectivity matrix
- Upper triangle flattened into a 1D feature vector (the "neural fingerprint")
- For AAL: 116 × 115 / 2 = **6,670 features** per subject

### Classification
| Classifier | Key Hyperparameters |
|---|---|
| **SVM** | RBF kernel, C=1.0, balanced class weights |
| **MLP** | 4 hidden layers (256-128-64-32), ReLU, Adam |
| **GaussianNB** | Default (probabilistic baseline) |

### Evaluation
- **Stratified 10-fold cross-validation**
- Metrics: Accuracy, Precision, Recall, F1-score
- Preprocessing fitted inside each fold (no data leakage)

## Output

Results are saved to `./results/`:
- `results_summary.csv` — per-classifier average metrics
- `results_full.json` — complete per-fold detail
- `accuracy_comparison.png` — accuracy bar chart
- `f1_comparison.png` — F1 score bar chart
- `cm_*.png` — averaged confusion matrices

## References

- Di Martino, A., et al. (2014). The autism brain imaging data exchange: towards a large-scale evaluation of the intrinsic brain architecture in autism. *Molecular Psychiatry*, 19(6), 659-667.
- Abraham, A., et al. (2014). Machine learning for neuroimaging with scikit-learn. *Frontiers in Neuroinformatics*, 8, 14.
