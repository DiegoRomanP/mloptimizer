"""Fase 4d: HistRandomForestClassifier (bosque por histogramas en C++/OpenMP)."""
import numpy as np
import pytest
from sklearn.base import clone
from sklearn.datasets import load_breast_cancer, load_iris
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_score

from mloptimizer import _native  # noqa: E402

if not _native.AVAILABLE:
    pytest.skip("extensión nativa no compilada o MLOPT_NATIVE=0", allow_module_level=True)
from mloptimizer.domain.hyperspace import HyperparameterSpace  # noqa: E402
from mloptimizer.domain.model import HistRandomForestClassifier  # noqa: E402
from mloptimizer.interfaces.api import GeneticSearch  # noqa: E402


def test_accuracy_close_to_sklearn_random_forest():
    X, y = load_breast_cancer(return_X_y=True)
    ours = cross_val_score(HistRandomForestClassifier(n_estimators=50, random_state=0), X, y, cv=5).mean()
    ref = cross_val_score(RandomForestClassifier(n_estimators=50, random_state=0), X, y, cv=5).mean()
    assert ours > ref - 0.02


def test_same_forest_for_any_thread_count_and_seed_matters():
    X, y = load_breast_cancer(return_X_y=True)
    fits = [HistRandomForestClassifier(n_estimators=15, random_state=3, n_jobs=t).fit(X, y) for t in (1, 2, 8)]
    for f in fits[1:]:
        np.testing.assert_array_equal(f.nodes_, fits[0].nodes_)
        np.testing.assert_array_equal(f.values_, fits[0].values_)
    other = HistRandomForestClassifier(n_estimators=15, random_state=4).fit(X, y)
    assert other.nodes_.shape != fits[0].nodes_.shape or not np.array_equal(other.nodes_, fits[0].nodes_)


def test_probabilities_labels_and_params():
    X, y = load_iris(return_X_y=True)
    labels = np.array(["setosa", "versicolor", "virginica"])[y]
    clf = HistRandomForestClassifier(n_estimators=10, max_depth=3, max_features=1.0, max_samples=0.5,
                                     min_samples_leaf=2, random_state=0).fit(X, labels)
    proba = clf.predict_proba(X)
    np.testing.assert_allclose(proba.sum(axis=1), 1.0)
    assert set(clf.predict(X)) <= set(labels) and clf.score(X, labels) > 0.9
    stump = HistRandomForestClassifier(n_estimators=3, max_depth=1, random_state=0).fit(X, y)
    assert len(stump.nodes_) <= 3 * 3
    assert clone(clf).get_params() == clf.get_params()
    with pytest.raises(ValueError):
        HistRandomForestClassifier(max_bins=300).fit(X, y)
    with pytest.raises(ValueError):
        clf.predict(X[:, :2])


def test_min_impurity_decrease_prunes():
    X, y = load_breast_cancer(return_X_y=True)
    full = HistRandomForestClassifier(n_estimators=5, random_state=0).fit(X, y)
    pruned = HistRandomForestClassifier(n_estimators=5, min_impurity_decrease=0.05, random_state=0).fit(X, y)
    assert len(pruned.nodes_) < len(full.nodes_)


@pytest.mark.parametrize("n_jobs", [1, 2])
def test_genetic_search_optimizes_hist_forest(n_jobs):
    X, y = load_breast_cancer(return_X_y=True)
    space = HyperparameterSpace.get_default_hyperparameter_space(HistRandomForestClassifier)
    gs = GeneticSearch(estimator_class=HistRandomForestClassifier, hyperparam_space=space, cv=3, seed=0,
                       generations=2, population_size=6, n_jobs=n_jobs).fit(X, y)
    assert gs.score(X, y) > 0.9
