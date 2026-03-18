#!/usr/bin/env python3
"""
ASD Classification Using Functional Connectivity from rs-fMRI
=============================================================

CLI entry point that orchestrates the full pipeline:
  Load ABIDE data → Compute FC matrices → Flatten → PCA → Classify → Evaluate → Plot

Usage examples
--------------
Run all classifiers on the AAL atlas::

    python main.py --atlas aal

Run only SVM on Harvard-Oxford::

    python main.py --atlas harvard_oxford --classifier SVM

Specify a custom data cache directory::

    python main.py --data-dir ./my_data --atlas aal
"""

import argparse
import logging
import sys
from pathlib import Path

# ── Ensure project root is on sys.path ────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.settings import ATLASES, CLASSIFIERS, CV_FOLDS, DATA_DIR, RESULTS_DIR
from data.loader import load_abide_data
from evaluation.metrics import run_full_evaluation, save_results
from features.connectivity import compute_features_for_subjects
from visualization.plots import generate_all_plots

logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="ASD-fMRI-Classifier",
        description=(
            "Diagnose Autism Spectrum Disorder from resting-state fMRI data "
            "using functional connectivity and machine learning."
        ),
    )
    parser.add_argument(
        "--atlas",
        type=str,
        default="aal",
        choices=list(ATLASES.keys()),
        help="Brain atlas for ROI parcellation (default: aal).",
    )
    parser.add_argument(
        "--classifier",
        type=str,
        default="all",
        help=(
            "Classifier to use. Pass a name (SVM, MLP, GaussianNB) or "
            "'all' to evaluate every classifier (default: all)."
        ),
    )
    parser.add_argument(
        "--data-dir",
        type=str,
        default=str(DATA_DIR),
        help="Directory where ABIDE data is cached / downloaded.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=str(RESULTS_DIR),
        help="Directory for result CSVs, JSONs, and plots (default: ./results/).",
    )
    parser.add_argument(
        "--folds",
        type=int,
        default=CV_FOLDS,
        help=f"Number of cross-validation folds (default: {CV_FOLDS}).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    # ── Logging ──────────────────────────────────────────────────────────────
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
        datefmt="%H:%M:%S",
    )

    logger.info("=" * 60)
    logger.info("ASD fMRI Classification Pipeline")
    logger.info("=" * 60)
    logger.info("Atlas        : %s", args.atlas)
    logger.info("Classifier   : %s", args.classifier)
    logger.info("CV Folds     : %d", args.folds)
    logger.info("Data dir     : %s", args.data_dir)
    logger.info("Output dir   : %s", args.output_dir)
    logger.info("-" * 60)

    # ── Step 1: Load ABIDE data ──────────────────────────────────────────────
    logger.info("[1/4] Loading ABIDE data …")
    time_series_list, labels = load_abide_data(
        atlas_name=args.atlas,
        data_dir=args.data_dir,
    )

    # ── Step 2: Compute functional connectivity features ─────────────────────
    logger.info("[2/4] Computing functional connectivity matrices …")
    X = compute_features_for_subjects(time_series_list)
    y = labels

    # Sanity check: ensure X and y have the same number of samples
    if X.shape[0] != y.shape[0]:
        logger.warning(
            "Subject count mismatch (X=%d, y=%d). Truncating to minimum.",
            X.shape[0],
            y.shape[0],
        )
        n = min(X.shape[0], y.shape[0])
        X, y = X[:n], y[:n]

    # ── Step 3: Evaluate classifiers ─────────────────────────────────────────
    logger.info("[3/4] Evaluating classifiers …")
    clf_names = (
        None
        if args.classifier.lower() == "all"
        else [args.classifier]
    )
    results = run_full_evaluation(X, y, n_folds=args.folds, classifier_names=clf_names)

    # ── Step 4: Save results & generate plots ────────────────────────────────
    output_dir = Path(args.output_dir)
    logger.info("[4/4] Saving results & generating plots …")
    save_results(results, output_dir)
    generate_all_plots(results, output_dir)

    # ── Summary ──────────────────────────────────────────────────────────────
    logger.info("=" * 60)
    logger.info("RESULTS SUMMARY")
    logger.info("=" * 60)
    for name, res in results.items():
        avg = res["avg_metrics"]
        logger.info(
            "  %-12s  Acc=%.3f  Prec=%.3f  Rec=%.3f  F1=%.3f",
            name,
            avg["accuracy"],
            avg["precision"],
            avg["recall"],
            avg["f1"],
        )
    logger.info("-" * 60)
    logger.info("Results saved to: %s", output_dir.resolve())
    logger.info("Done ✓")


if __name__ == "__main__":
    main()
