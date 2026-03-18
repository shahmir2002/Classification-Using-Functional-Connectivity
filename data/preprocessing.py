"""
Preprocessing utilities for the ASD classification pipeline.

Provides scikit-learn pipelines for feature scaling and dimensionality 
reduction, designed to be used inside cross-validation folds.
"""

from sklearn.decomposition import PCA
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def create_preprocessing_pipeline(n_components: float = 0.95) -> Pipeline:
    """
    Build a StandardScaler → PCA pipeline.

    Parameters
    ----------
    n_components : float or int
        If float (0 < n < 1), selects the number of principal components
        such that the explained variance ratio exceeds ``n_components``.
        If int, keeps exactly that many components.
        Default keeps 95 % of variance.

    Returns
    -------
    sklearn.pipeline.Pipeline
        Ready to ``.fit(X_train)`` and ``.transform(X_test)``.
    """
    return Pipeline(
        [
            ("scaler", StandardScaler()),
            ("pca", PCA(n_components=n_components, random_state=42)),
        ]
    )
