"""
Evaluation module — stratified k-fold cross-validation and result export.
"""

import json
import logging
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedKFold

from config.settings import CV_FOLDS, RANDOM_STATE
from data.preprocessing import create_preprocessing_pipeline
from models.classifiers import get_classifiers

logger = logging.getLogger(__name__)


def evaluate_model(
    clf,
    X: np.ndarray,
    y: np.ndarray,
    n_folds: int = CV_FOLDS,
) -> Dict[str, Any]:
    """
    Evaluate a single classifier using stratified k-fold cross-validation.

    Inside each fold the preprocessing pipeline (StandardScaler → PCA) is
    fitted on the training split and applied to both train and test splits,
    preventing data leakage.

    Parameters
    ----------
    clf : sklearn estimator
        A *configured but unfitted* estimator.
    X : np.ndarray, shape (n_subjects, n_features)
        Feature matrix (flattened FC vectors).
    y : np.ndarray, shape (n_subjects,)
        Binary labels (1 = ASD, 0 = TD).
    n_folds : int
        Number of cross-validation folds.

    Returns
    -------
    dict
        ``fold_metrics`` (list of per-fold dicts), ``avg_metrics`` (dict),
        and ``confusion_matrices`` (list of 2×2 arrays).
    """
    skf = StratifiedKFold(
        n_splits=n_folds, shuffle=True, random_state=RANDOM_STATE
    )

    fold_metrics = []
    confusion_matrices = []

    for fold_idx, (train_idx, test_idx) in enumerate(skf.split(X, y), start=1):
        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]

        # Fit preprocessing on training data only
        pipeline = create_preprocessing_pipeline()
        X_train_t = pipeline.fit_transform(X_train)
        X_test_t = pipeline.transform(X_test)

        # Clone to get a fresh estimator per fold
        model = clone(clf)
        model.fit(X_train_t, y_train)
        y_pred = model.predict(X_test_t)

        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, zero_division=0)
        rec = recall_score(y_test, y_pred, zero_division=0)
        f1 = f1_score(y_test, y_pred, zero_division=0)
        cm = confusion_matrix(y_test, y_pred)

        fold_metrics.append(
            {
                "fold": fold_idx,
                "accuracy": acc,
                "precision": prec,
                "recall": rec,
                "f1": f1,
            }
        )
        confusion_matrices.append(cm)

        logger.info(
            "  Fold %2d | Acc=%.3f  Prec=%.3f  Rec=%.3f  F1=%.3f",
            fold_idx,
            acc,
            prec,
            rec,
            f1,
        )

    # Aggregate across folds
    avg_metrics = {
        metric: float(np.mean([f[metric] for f in fold_metrics]))
        for metric in ["accuracy", "precision", "recall", "f1"]
    }

    return {
        "fold_metrics": fold_metrics,
        "avg_metrics": avg_metrics,
        "confusion_matrices": confusion_matrices,
    }


def run_full_evaluation(
    X: np.ndarray,
    y: np.ndarray,
    n_folds: int = CV_FOLDS,
    classifier_names: Optional[list] = None,
) -> Dict[str, Dict[str, Any]]:
    """
    Evaluate all (or selected) classifiers on the given data.

    Parameters
    ----------
    X, y : arrays
        Feature matrix and labels.
    n_folds : int
        CV folds.
    classifier_names : list[str], optional
        Subset of classifier names; ``None`` evaluates all.

    Returns
    -------
    dict
        ``{clf_name: evaluate_model_result, …}``
    """
    all_clfs = get_classifiers()
    if classifier_names:
        all_clfs = {k: v for k, v in all_clfs.items() if k in classifier_names}

    results: Dict[str, Dict[str, Any]] = {}
    for name, clf in all_clfs.items():
        logger.info("Evaluating %s …", name)
        results[name] = evaluate_model(clf, X, y, n_folds)
        avg = results[name]["avg_metrics"]
        logger.info(
            "  ⇒ %s avg — Acc=%.3f  Prec=%.3f  Rec=%.3f  F1=%.3f",
            name,
            avg["accuracy"],
            avg["precision"],
            avg["recall"],
            avg["f1"],
        )

    return results


# ─── Export ───────────────────────────────────────────────────────────────────


def save_results(
    results: Dict[str, Dict[str, Any]],
    output_dir: str | Path,
) -> None:
    """
    Save evaluation results to CSV and JSON.

    Creates:
    - ``results_summary.csv`` — one row per classifier with average metrics.
    - ``results_full.json`` — complete per-fold detail.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # ── CSV summary ──────────────────────────────────────────────────────────
    rows = []
    for name, res in results.items():
        row = {"classifier": name, **res["avg_metrics"]}
        rows.append(row)

    df = pd.DataFrame(rows)
    csv_path = output_dir / "results_summary.csv"
    df.to_csv(csv_path, index=False)
    logger.info("Saved CSV summary → %s", csv_path)

    # ── JSON full detail ─────────────────────────────────────────────────────
    json_safe = {}
    for name, res in results.items():
        json_safe[name] = {
            "fold_metrics": res["fold_metrics"],
            "avg_metrics": res["avg_metrics"],
            "confusion_matrices": [
                cm.tolist() for cm in res["confusion_matrices"]
            ],
        }

    json_path = output_dir / "results_full.json"
    with open(json_path, "w") as f:
        json.dump(json_safe, f, indent=2)
    logger.info("Saved JSON detail → %s", json_path)
