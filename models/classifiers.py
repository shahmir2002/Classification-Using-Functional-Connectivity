"""
Classifier factory for the ASD classification pipeline.

Provides pre-configured scikit-learn estimator instances for SVM, MLP,
and Gaussian Naive Bayes, matching the project proposal specification.
"""

from typing import Dict

from sklearn.naive_bayes import GaussianNB
from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVC

from config.settings import CLASSIFIERS, RANDOM_STATE


def _build_estimator(name: str):
    """Instantiate one classifier by name from ``CLASSIFIERS`` config."""
    if name not in CLASSIFIERS:
        raise ValueError(
            f"Unknown classifier '{name}'. Choose from: {list(CLASSIFIERS.keys())}"
        )
    cfg = CLASSIFIERS[name]
    params = cfg["params"]

    match name:
        case "SVM":
            return SVC(**params)
        case "MLP":
            return MLPClassifier(**params)
        case "GaussianNB":
            return GaussianNB(**params)
        case _:
            raise ValueError(f"No builder for classifier '{name}'")


def get_classifiers() -> Dict[str, object]:
    """
    Return a dict of name → fresh scikit-learn estimator for all
    configured classifiers.
    """
    return {name: _build_estimator(name) for name in CLASSIFIERS}


def get_classifier(name: str):
    """Return a single fresh estimator instance by name."""
    return _build_estimator(name)
