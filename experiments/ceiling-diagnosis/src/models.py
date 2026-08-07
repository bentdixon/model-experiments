"""
Model zoo and the preprocessing transformers used by stage 3.

Every entry is a fresh-estimator factory, not a shared instance, so no state
leaks between folds. Tuned entries return a GridSearchCV over a nested grouped
inner split; `needs_groups` tells the evaluation loop to forward the group
vector into fit so the inner split is grouped too.
"""
from typing import Callable, Dict

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV
from sklearn.neighbors import NearestCentroid
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import Normalizer, StandardScaler
from sklearn.svm import SVC

from .folds import inner_cv


# ----------------------------------------------------------------------
# Scoring
# ----------------------------------------------------------------------
class ScoredNearestCentroid(NearestCentroid):
    """
    NearestCentroid with a continuous score, which the base class does not
    provide. AUROC needs a ranking, so the score is d(negative centroid) minus
    d(positive centroid) -- larger means nearer the positive class.
    """

    def decision_function(self, X):
        d = np.linalg.norm(X[:, None, :] - self.centroids_[None, :, :], axis=2)
        pos = list(self.classes_).index(1)
        neg = list(self.classes_).index(0)
        return d[:, neg] - d[:, pos]


def score_samples(estimator, X: np.ndarray) -> np.ndarray:
    """Continuous score for the positive class, whichever interface exposes it."""
    if hasattr(estimator, "predict_proba"):
        return estimator.predict_proba(X)[:, 1]
    return estimator.decision_function(X)


# ----------------------------------------------------------------------
# Stage-3 preprocessing transformers
# ----------------------------------------------------------------------
class AllButTheTop(BaseEstimator, TransformerMixin):
    """
    All-but-the-top (Mu & Viswanath, 2018): mean-center, then project out the top
    k principal directions.

    Implemented as a transformer specifically so it composes into a Pipeline and
    fits on training folds only. Applied to the full matrix instead, it would
    leak test-set variance structure into every fold.
    """

    def __init__(self, k: int = 1):
        self.k = k

    def fit(self, X, y=None):
        self.mean_ = X.mean(axis=0)
        pca = PCA(n_components=self.k).fit(X - self.mean_)
        self.components_ = pca.components_
        return self

    def transform(self, X):
        Xc = X - self.mean_
        return Xc - (Xc @ self.components_.T) @ self.components_


class DropHighVarianceCoords(BaseEstimator, TransformerMixin):
    """
    Drop coordinates whose variance exceeds `factor` times the median coordinate
    variance -- the rogue dimensions characteristic of LLM embedding spaces.
    """

    def __init__(self, factor: float = 10.0):
        self.factor = factor

    def fit(self, X, y=None):
        v = X.var(axis=0)
        self.keep_ = v <= self.factor * np.median(v)
        if not self.keep_.any():  # degenerate; keep everything rather than emit an empty matrix
            self.keep_ = np.ones_like(self.keep_, dtype=bool)
        return self

    def transform(self, X):
        return X[:, self.keep_]


# ----------------------------------------------------------------------
# Stage-1 model zoo
# ----------------------------------------------------------------------
def _tuned(pipeline: Pipeline, grid: dict, cfg: dict) -> GridSearchCV:
    return GridSearchCV(pipeline, grid, scoring="roc_auc", cv=inner_cv(cfg), n_jobs=-1)


def model_zoo(cfg: dict) -> Dict[str, Callable[[], object]]:
    """
    name -> factory. The factory is called once per fold.

    Deviations from the plan, both deliberate:
      * svm_rbf uses probability=False and is scored by decision_function. AUROC
        is rank-based, so Platt scaling changes nothing about the metric while
        costing an internal 5-fold refit on every one of the 25 outer folds.
      * lda_shrunk uses solver="lsqr", which shrinkage="auto" requires; the
        default svd solver raises NotImplementedError.
    """
    return {
        "nearest_centroid": lambda: Pipeline([
            ("norm", Normalizer()),
            ("clf", ScoredNearestCentroid()),
        ]),
        "lda_shrunk": lambda: Pipeline([
            ("scale", StandardScaler()),
            ("clf", LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")),
        ]),
        "logistic_l2": lambda: _tuned(
            Pipeline([
                ("scale", StandardScaler()),
                # L2 is the default penalty; passing penalty="l2" explicitly is
                # deprecated in sklearn >= 1.8 and only produces warnings.
                ("clf", LogisticRegression(max_iter=5000)),
            ]),
            {"clf__C": [0.001, 0.01, 0.1, 1, 10]},
            cfg,
        ),
        "svm_rbf": lambda: _tuned(
            Pipeline([
                ("scale", StandardScaler()),
                ("clf", SVC(kernel="rbf", probability=False)),
            ]),
            {"clf__C": [0.1, 1, 10], "clf__gamma": ["scale", 1e-3, 1e-4]},
            cfg,
        ),
        "mlp": lambda: Pipeline([
            ("scale", StandardScaler()),
            ("clf", MLPClassifier(hidden_layer_sizes=(64,), alpha=1.0,
                                  early_stopping=True, max_iter=2000, random_state=0)),
        ]),
        "chance": lambda: DummyClassifier(strategy="stratified", random_state=0),
    }


TUNED_MODELS = {"logistic_l2", "svm_rbf"}


def preprocessing_conditions(cfg: dict) -> Dict[str, Callable[[], list]]:
    """
    Stage-3 conditions. Each factory returns the list of pipeline steps placed
    ahead of the fixed classifier.
    """
    conditions = {
        "raw": lambda: [],
        "standardize": lambda: [("scale", StandardScaler())],
        "center": lambda: [("scale", StandardScaler(with_std=False))],
        "l2norm": lambda: [("norm", Normalizer())],
        "standardize_drop_outliers": lambda: [
            ("drop", DropHighVarianceCoords(factor=10.0)),
            ("scale", StandardScaler()),
        ],
    }
    for k in [32, 64, 128, 256]:
        conditions[f"whiten_{k}"] = (
            lambda k=k: [("scale", StandardScaler()),
                         ("pca", PCA(n_components=k, whiten=True, random_state=0))]
        )
    for k in [1, 2, 3, 5]:
        conditions[f"abtt_{k}"] = (
            lambda k=k: [("abtt", AllButTheTop(k=k)), ("scale", StandardScaler())]
        )
    return conditions
