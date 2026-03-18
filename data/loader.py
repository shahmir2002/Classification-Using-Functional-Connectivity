"""
ABIDE data loader using nilearn.

Downloads and caches the ABIDE Preprocessed dataset (CPAC pipeline),
returning per-subject ROI time-series and diagnostic labels.
"""

import logging
from pathlib import Path
from typing import Tuple

import numpy as np
from nilearn import datasets

from config.settings import ATLASES, DATA_DIR

logger = logging.getLogger(__name__)


def load_abide_data(
    atlas_name: str = "aal",
    data_dir: str | Path | None = None,
) -> Tuple[list[np.ndarray], np.ndarray]:
    """
    Fetch ABIDE PCP data via nilearn and return ROI time-series + labels.

    Parameters
    ----------
    atlas_name : str
        Key into ``config.settings.ATLASES`` (e.g. ``"aal"``).
    data_dir : str or Path, optional
        Directory where nilearn will cache downloaded data.
        Defaults to ``config.settings.DATA_DIR``.

    Returns
    -------
    time_series_list : list[np.ndarray]
        Each element is a (n_timepoints, n_rois) array for one subject.
    labels : np.ndarray
        Binary array — 1 = ASD, 0 = Typical Control.
    """
    if atlas_name not in ATLASES:
        raise ValueError(
            f"Unknown atlas '{atlas_name}'. Choose from: {list(ATLASES.keys())}"
        )

    atlas_info = ATLASES[atlas_name]
    nilearn_key = atlas_info["nilearn_key"]
    data_dir = str(data_dir or DATA_DIR)

    logger.info("Fetching ABIDE data (atlas=%s) …", atlas_name)
    abide = datasets.fetch_abide_pcp(
        data_dir=data_dir,
        pipeline="cpac",
        band_pass_filtering=True,
        global_signal_regression=False,
        derivatives=[nilearn_key],
        quality_checked=True,
    )

    # Extract time-series arrays -------------------------------------------------
    raw_ts = abide[nilearn_key]  # list of file paths or arrays
    time_series_list: list[np.ndarray] = []

    for ts in raw_ts:
        if isinstance(ts, (str, Path)):
            arr = np.loadtxt(str(ts))
        else:
            arr = np.asarray(ts)
        time_series_list.append(arr)

    # Extract labels (DX_GROUP: 1 = Autism, 2 = Control) -------------------------
    dx = np.array(abide.phenotypic["DX_GROUP"])
    labels = (dx == 1).astype(int)  # 1 = ASD, 0 = TD

    logger.info(
        "Loaded %d subjects (%d ASD, %d TD)",
        len(labels),
        labels.sum(),
        (labels == 0).sum(),
    )
    return time_series_list, labels
