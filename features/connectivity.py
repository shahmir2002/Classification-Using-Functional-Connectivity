"""
Functional connectivity feature engineering.

Computes Pearson correlation matrices between ROI time-series and
flattens the upper triangle into a feature vector ("neural fingerprint").
"""

import logging
from typing import List

import numpy as np

logger = logging.getLogger(__name__)


def compute_connectivity_matrix(time_series: np.ndarray) -> np.ndarray:
    """
    Compute the Pearson correlation matrix for a single subject.

    Parameters
    ----------
    time_series : np.ndarray, shape (n_timepoints, n_rois)
        BOLD time-series for one subject.

    Returns
    -------
    np.ndarray, shape (n_rois, n_rois)
        Symmetric correlation matrix with diagonal = 1.
    """
    # np.corrcoef expects features in rows → transpose
    corr = np.corrcoef(time_series.T)
    # Replace NaN values (constant-signal ROIs) with 0
    corr = np.nan_to_num(corr, nan=0.0)
    return corr


def flatten_connectivity(matrix: np.ndarray) -> np.ndarray:
    """
    Extract the upper triangle of a correlation matrix as a flat vector.

    Parameters
    ----------
    matrix : np.ndarray, shape (n, n)
        Symmetric connectivity matrix.

    Returns
    -------
    np.ndarray, shape (n*(n-1)/2,)
        Flattened upper-triangle entries (excluding the diagonal).
    """
    indices = np.triu_indices_from(matrix, k=1)
    return matrix[indices]


def compute_features_for_subjects(
    time_series_list: List[np.ndarray],
) -> np.ndarray:
    """
    Batch-compute connectivity feature vectors for all subjects.

    Parameters
    ----------
    time_series_list : list[np.ndarray]
        Each element is (n_timepoints, n_rois) for one subject.

    Returns
    -------
    np.ndarray, shape (n_subjects, n_features)
        Feature matrix where each row is a flattened FC upper triangle.
    """
    features = []
    for i, ts in enumerate(time_series_list):
        if ts.ndim != 2:
            logger.warning(
                "Subject %d has unexpected shape %s — skipping.", i, ts.shape
            )
            continue
        corr = compute_connectivity_matrix(ts)
        feat = flatten_connectivity(corr)
        features.append(feat)

    X = np.vstack(features)
    logger.info(
        "Computed connectivity features: %d subjects × %d features",
        X.shape[0],
        X.shape[1],
    )
    return X
