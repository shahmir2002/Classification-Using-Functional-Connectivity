"""
Visualization utilities for the ASD classification pipeline.

Generates publication-quality plots: confusion matrices, classifier
comparison bar charts, and functional connectivity heatmaps.
"""

import logging
from pathlib import Path
from typing import Any, Dict, Optional

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

logger = logging.getLogger(__name__)

# Global style
sns.set_theme(style="whitegrid", font_scale=1.1)


def plot_confusion_matrix(
    cm: np.ndarray,
    title: str = "Confusion Matrix",
    save_path: Optional[str | Path] = None,
) -> None:
    """Plot an annotated confusion matrix heatmap."""
    fig, ax = plt.subplots(figsize=(5, 4))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["TD", "ASD"],
        yticklabels=["TD", "ASD"],
        ax=ax,
    )
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(title)
    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        logger.info("Saved confusion matrix → %s", save_path)
    plt.close(fig)


def plot_accuracy_comparison(
    results: Dict[str, Dict[str, Any]],
    save_path: Optional[str | Path] = None,
) -> None:
    """
    Grouped bar chart comparing average accuracy across classifiers.
    """
    names = list(results.keys())
    accuracies = [results[n]["avg_metrics"]["accuracy"] for n in names]

    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.bar(names, accuracies, color=sns.color_palette("viridis", len(names)))

    for bar, acc in zip(bars, accuracies):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.005,
            f"{acc:.3f}",
            ha="center",
            va="bottom",
            fontweight="bold",
        )

    ax.set_ylim(0, 1.0)
    ax.set_ylabel("Average Accuracy")
    ax.set_title("Classifier Accuracy Comparison")
    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        logger.info("Saved accuracy comparison → %s", save_path)
    plt.close(fig)


def plot_f1_comparison(
    results: Dict[str, Dict[str, Any]],
    save_path: Optional[str | Path] = None,
) -> None:
    """Grouped bar chart comparing average F1 scores across classifiers."""
    names = list(results.keys())
    f1s = [results[n]["avg_metrics"]["f1"] for n in names]

    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.bar(names, f1s, color=sns.color_palette("magma", len(names)))

    for bar, f1 in zip(bars, f1s):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.005,
            f"{f1:.3f}",
            ha="center",
            va="bottom",
            fontweight="bold",
        )

    ax.set_ylim(0, 1.0)
    ax.set_ylabel("Average F1 Score")
    ax.set_title("Classifier F1 Score Comparison")
    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        logger.info("Saved F1 comparison → %s", save_path)
    plt.close(fig)


def plot_connectivity_matrix(
    matrix: np.ndarray,
    title: str = "Functional Connectivity",
    save_path: Optional[str | Path] = None,
) -> None:
    """Heatmap visualisation of a single FC matrix."""
    fig, ax = plt.subplots(figsize=(8, 7))
    sns.heatmap(
        matrix,
        cmap="RdBu_r",
        center=0,
        vmin=-1,
        vmax=1,
        square=True,
        ax=ax,
    )
    ax.set_title(title)
    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        logger.info("Saved connectivity matrix → %s", save_path)
    plt.close(fig)


def generate_all_plots(
    results: Dict[str, Dict[str, Any]],
    output_dir: str | Path,
) -> None:
    """
    Convenience wrapper — generates all standard plots and saves them
    to ``output_dir``.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Accuracy & F1 comparisons
    plot_accuracy_comparison(results, output_dir / "accuracy_comparison.png")
    plot_f1_comparison(results, output_dir / "f1_comparison.png")

    # Per-classifier average confusion matrices
    for name, res in results.items():
        cms = res["confusion_matrices"]
        avg_cm = np.round(np.mean(cms, axis=0)).astype(int)
        plot_confusion_matrix(
            avg_cm,
            title=f"{name} — Avg Confusion Matrix",
            save_path=output_dir / f"cm_{name.lower()}.png",
        )

    logger.info("All plots saved to %s", output_dir)
