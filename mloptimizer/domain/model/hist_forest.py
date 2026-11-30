"""Histogram random forest classifier backed by the native C++/OpenMP kernel."""
import numbers

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.utils.multiclass import check_classification_targets
from sklearn.utils.validation import check_array, check_is_fitted, check_X_y


class HistRandomForestClassifier(ClassifierMixin, BaseEstimator):
    """
    Random forest on binned features (``mloptimizer._native.forest_fit``).

    Each feature is discretized once into at most ``max_bins`` quantile bins, so a split is
    found by filling a (bins x classes) histogram instead of sorting the samples at every
    node. Trees are built in parallel with OpenMP and the forest does not depend on
    ``n_jobs`` (each tree has its own counter-based random stream). Requires the compiled
    extension.

    Parameters
    ----------
    n_estimators : int, default=100
    max_depth : int or None, default=None
        None grows trees until the leaves are pure or reach ``min_samples_leaf``.
    min_samples_leaf : int, default=1
    max_features : {"sqrt", "log2"}, int or float, default="sqrt"
        Features tried per split: a count, or a fraction of the features if float.
    max_samples : float in (0, 1] or None, default=None
        Bootstrap sample size as a fraction of the rows (None = all rows).
    min_impurity_decrease : float, default=0.0
        Same definition as scikit-learn (weighted Gini decrease).
    bootstrap : bool, default=True
    max_bins : int in [2, 255], default=255
    n_jobs : int, default=0
        OpenMP threads (0 or -1 = OpenMP default).
    random_state : int or None, default=None
    """

    def __init__(self, n_estimators=100, max_depth=None, min_samples_leaf=1, max_features="sqrt",
                 max_samples=None, min_impurity_decrease=0.0, bootstrap=True, max_bins=255, n_jobs=0,
                 random_state=None):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features
        self.max_samples = max_samples
        self.min_impurity_decrease = min_impurity_decrease
        self.bootstrap = bootstrap
        self.max_bins = max_bins
        self.n_jobs = n_jobs
        self.random_state = random_state

    def _n_features_per_split(self, p):
        mf = self.max_features
        if mf == "sqrt":
            return max(1, int(np.sqrt(p)))
        if mf == "log2":
            return max(1, int(np.log2(p)))
        if isinstance(mf, numbers.Integral):
            return int(min(max(mf, 1), p))
        if isinstance(mf, numbers.Real) and 0 < mf <= 1:
            return max(1, int(mf * p))
        raise ValueError(f"max_features must be 'sqrt', 'log2', an int or a float in (0, 1], got {mf!r}")

    def _bin(self, X):
        codes = np.empty(X.shape, dtype=np.uint8)
        for f, edges in enumerate(self.bin_edges_):
            codes[:, f] = np.searchsorted(edges, X[:, f], side="right")
        return codes

    def _prepare(self, X, y):
        """Validate, learn classes and bin edges; return the args shared by forest_fit/forest_cv."""
        from mloptimizer import _native
        if not hasattr(_native, "forest_fit"):
            raise ImportError("HistRandomForestClassifier needs the compiled mloptimizer._native extension")
        if not 2 <= self.max_bins <= 255:
            raise ValueError(f"max_bins must be in [2, 255], got {self.max_bins!r}")
        X, y = check_X_y(X, y, dtype=np.float64)
        check_classification_targets(y)
        self.classes_, y_enc = np.unique(y, return_inverse=True)
        self.n_features_in_ = X.shape[1]
        # Bordes por cuantiles (únicos): el bin b agrupa los valores en (edges[b-1], edges[b]]
        qs = np.linspace(0, 1, self.max_bins + 1)[1:-1]
        self.bin_edges_ = [np.unique(np.quantile(X[:, f], qs)) for f in range(X.shape[1])]
        n_bins = np.array([len(e) + 1 for e in self.bin_edges_], dtype=np.int32)
        seed = np.random.RandomState(self.random_state).randint(2 ** 31)
        return _native, self._bin(X), y_enc.astype(np.int32), dict(
            n_bins=n_bins, n_classes=len(self.classes_), n_trees=int(self.n_estimators),
            max_depth=0 if self.max_depth is None else int(self.max_depth),
            min_samples_leaf=int(self.min_samples_leaf), max_features=self._n_features_per_split(X.shape[1]),
            max_samples=1.0 if self.max_samples is None else float(self.max_samples),
            min_impurity_decrease=float(self.min_impurity_decrease), bootstrap=bool(self.bootstrap),
            seed=int(seed), n_threads=max(0, int(self.n_jobs)))

    def fit(self, X, y):
        native, codes, y_enc, args = self._prepare(X, y)
        self.nodes_, self.values_, self.roots_ = native.forest_fit(codes, y_enc, **args)
        return self

    def _cv_predict(self, X, y, fold, n_folds):
        """
        Out-of-fold predictions of a K-fold CV in one native call (``forest_cv``).

        ``fold[i]`` is the test fold of row i. All folds' trees are built in one OpenMP
        region. The bins are computed once on the whole ``X`` (quantiles only, no labels),
        as ``lightgbm.cv`` does, so scores can differ slightly from fitting each fold
        separately. Leaves the estimator unfitted for prediction.
        """
        native, codes, y_enc, args = self._prepare(X, y)
        pred = native.forest_cv(codes, y_enc, np.asarray(fold, dtype=np.int32), int(n_folds), **args)
        return self.classes_[pred]

    def predict_proba(self, X):
        from mloptimizer import _native
        check_is_fitted(self, "nodes_")
        X = check_array(X, dtype=np.float64)
        if X.shape[1] != self.n_features_in_:
            raise ValueError(f"X has {X.shape[1]} features, expected {self.n_features_in_}")
        return _native.forest_predict_proba(self._bin(X), self.nodes_, self.values_, self.roots_,
                                            max(0, int(self.n_jobs)))

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]
