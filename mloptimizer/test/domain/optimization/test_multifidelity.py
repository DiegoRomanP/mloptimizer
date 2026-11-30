"""Fase 3: multi-fidelidad (un escalón de successive halving por generación)."""
import pytest
from sklearn.datasets import load_breast_cancer
from sklearn.tree import DecisionTreeClassifier

from mloptimizer.domain.hyperspace import HyperparameterSpace
from mloptimizer.interfaces.api import GeneticSearch

SPACE = HyperparameterSpace.get_default_hyperparameter_space(DecisionTreeClassifier)


def _search(**kw):
    X, y = load_breast_cancer(return_X_y=True)
    kw.setdefault("use_parallel", False)
    gs = GeneticSearch(estimator_class=DecisionTreeClassifier, hyperparam_space=SPACE, cv=3, seed=3,
                       generations=3, population_size=9, **kw)
    return gs.fit(X, y)


@pytest.mark.parametrize("algorithm", ["ga", "de"])
def test_multifidelity_promotes_a_fraction_and_caps_the_rest(algorithm):
    gs = _search(algorithm=algorithm, fidelity=0.3, promote_ratio=1 / 3)
    ga = gs._optimizer_service.optimizer.genetic_algorithm
    assert ga.low_engine.evaluator.labels.shape[0] < 0.35 * 569
    assert 0 < ga.n_full_evals_ < gs.n_trials_  # solo un tercio se evaluó con todos los datos
    assert gs.score(*load_breast_cancer(return_X_y=True)) > 0.85
    assert _search(algorithm=algorithm, fidelity=0.3).best_params_ == gs.best_params_


def test_multifidelity_parallel_matches_sequential():
    seq = _search(algorithm="de", fidelity=0.5)
    par = _search(algorithm="de", fidelity=0.5, n_jobs=2)
    assert par.best_params_ == seq.best_params_


@pytest.mark.parametrize("algorithm", ["ga", "de"])
def test_surrogate_screens_candidates(algorithm):
    gs = _search(algorithm=algorithm, surrogate=True, promote_ratio=1 / 3)
    ga = gs._optimizer_service.optimizer.genetic_algorithm
    assert 0 < ga.n_full_evals_ and len(ga._archive) < gs.n_trials_
    assert gs.score(*load_breast_cancer(return_X_y=True)) > 0.85
    assert _search(algorithm=algorithm, surrogate=True).best_params_ == gs.best_params_


def test_multifidelity_rejects_bad_values():
    with pytest.raises(ValueError):
        _search(fidelity=1.5)
    with pytest.raises(ValueError):
        _search(algorithm="steady_state", async_eval=True, fidelity=0.5)
    with pytest.raises(ValueError):
        _search(fidelity=0.5, surrogate=True)
