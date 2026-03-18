"""
Central configuration for the ASD fMRI Classification project.
Defines atlas metadata, classifier hyperparameters, and global constants.
"""

import os
from pathlib import Path

# ─── Paths ────────────────────────────────────────────────────────────────────

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data" / "raw"
RESULTS_DIR = PROJECT_ROOT / "results"

# ─── Cross-validation ────────────────────────────────────────────────────────

CV_FOLDS = 10
RANDOM_STATE = 42

# ─── Atlas definitions ────────────────────────────────────────────────────────
# Each atlas maps to the keyword accepted by nilearn's fetch_abide_pcp and the
# approximate number of ROIs.

ATLASES = {
    "aal": {
        "nilearn_key": "aal",
        "n_rois": 116,
        "description": "Automated Anatomical Labeling (116 regions)",
    },
    "harvard_oxford": {
        "nilearn_key": "ho",
        "n_rois": 110,
        "description": "Harvard-Oxford cortical/subcortical atlas (110 regions)",
    },
}

# ─── Classifier configurations ───────────────────────────────────────────────
# Hyperparameters referenced in the project proposal.

CLASSIFIERS = {
    "SVM": {
        "class": "sklearn.svm.SVC",
        "params": {
            "kernel": "rbf",
            "C": 1.0,
            "gamma": "scale",
            "class_weight": "balanced",
            "random_state": RANDOM_STATE,
        },
    },
    "MLP": {
        "class": "sklearn.neural_network.MLPClassifier",
        "params": {
            "hidden_layer_sizes": (256, 128, 64, 32),
            "activation": "relu",
            "solver": "adam",
            "max_iter": 500,
            "random_state": RANDOM_STATE,
        },
    },
    "GaussianNB": {
        "class": "sklearn.naive_bayes.GaussianNB",
        "params": {},
    },
}
