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


def _cv_args(X, y, **params):
    est = HistRandomForestClassifier(**params)
    _, codes, y_enc, args = est._prepare(X, y)
    return codes, y_enc, args


@pytest.mark.parametrize("bootstrap", [True, False])
def test_forest_cv_ignores_thread_count_and_fold0_matches_forest_fit(bootstrap):
    X, y = load_iris(return_X_y=True)
    fold = np.arange(len(y)) % 3
    codes, y_enc, args = _cv_args(X, y, n_estimators=8, random_state=1, bootstrap=bootstrap, max_samples=0.7)
    outs = [_native.forest_cv(codes, y_enc, fold, 3, **{**args, "n_threads": t}) for t in (1, 2, 8)]
    for o in outs[1:]:
        np.testing.assert_array_equal(o, outs[0])
    # Fold 0 usa el flujo (seed, t, 0), el mismo que forest_fit sobre sus filas de entrenamiento
    train, test = fold != 0, fold == 0
    nodes, values, roots = _native.forest_fit(codes[train], y_enc[train], **args)
    proba = _native.forest_predict_proba(codes[test], nodes, values, roots)
    np.testing.assert_array_equal(outs[0][test], np.argmax(proba, axis=1))


def test_forest_cv_validates_folds():
    X, y = load_iris(return_X_y=True)
    codes, y_enc, args = _cv_args(X, y, n_estimators=2)
    for fold, k in [(np.zeros(len(y)), 1), (np.full(len(y), 5), 3), (np.zeros(len(y)), 2)]:
        with pytest.raises(ValueError):  # k < 2, id fuera de rango, fold 0 sin filas de entrenamiento
            _native.forest_cv(codes, y_enc, fold, k, **args)


def test_crossval_eval_uses_native_cv_only_for_partitions(monkeypatch):
    from sklearn.metrics import accuracy_score
    from sklearn.model_selection import ShuffleSplit, StratifiedKFold
    from mloptimizer.domain.evaluation.eval_utils import make_crossval_eval
    X, y = load_breast_cancer(return_X_y=True)
    est = HistRandomForestClassifier(n_estimators=30, random_state=0)
    metrics = {"accuracy": accuracy_score}
    fast = make_crossval_eval(StratifiedKFold(5, shuffle=True, random_state=0))(est, X, y, metrics)

    calls = []
    monkeypatch.setattr(HistRandomForestClassifier, "_cv_predict", lambda *a: calls.append(1))
    make_crossval_eval(ShuffleSplit(3, test_size=0.2, random_state=0))(est, X, y, metrics)
    assert not calls  # ShuffleSplit no es una partición: bucle normal
    monkeypatch.undo()

    # Bucle por fold (binning por fold) frente a forest_cv (binning global): solo difiere el binning
    slow = np.mean(cross_val_score(est, X, y, cv=StratifiedKFold(5, shuffle=True, random_state=0)))
    assert abs(fast["accuracy"] - slow) < 0.02
