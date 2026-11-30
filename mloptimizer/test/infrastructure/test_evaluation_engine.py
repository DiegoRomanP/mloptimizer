"""Fase 2: motor de evaluación paralelo (granularidad individuo/fold, n_jobs, límite de hilos)."""
import os

import pytest
from joblib import cpu_count
from sklearn.base import clone
from sklearn.datasets import load_iris
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.tree import DecisionTreeClassifier

from mloptimizer.domain.evaluation import Evaluator, make_crossval_eval, train_score
from mloptimizer.domain.hyperspace import HyperparameterSpace
from mloptimizer.domain.population import IndividualUtils
from mloptimizer.infrastructure.execution import EvaluationEngine, resolve_n_jobs
from mloptimizer.interfaces.api import GeneticSearch

SPACE = HyperparameterSpace.get_default_hyperparameter_space(DecisionTreeClassifier)


def _evaluator(eval_function):
    X, y = load_iris(return_X_y=True)
    utils = IndividualUtils(hyperparam_space=SPACE, estimator_class=DecisionTreeClassifier, mlopt_seed=0)
    return Evaluator(DecisionTreeClassifier, X, y, eval_function=eval_function, individual_utils=utils)


def test_resolve_n_jobs():
    assert resolve_n_jobs(None) == 1
    assert resolve_n_jobs(3) == 3
    assert resolve_n_jobs(-1) == cpu_count()
    assert resolve_n_jobs(-2) == max(1, cpu_count() - 1)
    with pytest.raises(ValueError):
        resolve_n_jobs(0)


def test_granularity_selection():
    cv_eval = make_crossval_eval(StratifiedKFold(3, shuffle=True, random_state=1))
    assert EvaluationEngine(_evaluator(cv_eval), n_jobs=2).granularity == "fold"
    assert EvaluationEngine(_evaluator(cv_eval), n_jobs=2, granularity="individual").granularity == "individual"
    assert EvaluationEngine(_evaluator(train_score), n_jobs=2).granularity == "individual"
    # Particiones no deterministas: auto cae a individual, fold explícito falla
    random_cv = make_crossval_eval(KFold(3, shuffle=True))
    assert EvaluationEngine(_evaluator(random_cv), n_jobs=2).granularity == "individual"
    with pytest.raises(ValueError):
        EvaluationEngine(_evaluator(random_cv), n_jobs=2, granularity="fold")
    with pytest.raises(ValueError):
        EvaluationEngine(_evaluator(cv_eval), n_jobs=2, granularity="bogus")


def test_fold_engine_matches_sequential_evaluation():
    ev = _evaluator(make_crossval_eval(StratifiedKFold(4, shuffle=True, random_state=3)))
    random_inds = [ev.individual_utils.init_individual(list) for _ in range(6)]
    sequential = EvaluationEngine(ev, n_jobs=1).evaluate(random_inds)
    engine = EvaluationEngine(ev, n_jobs=2, granularity="fold")
    try:
        assert engine.evaluate(random_inds) == sequential
    finally:
        engine.close()


def test_workers_limit_inner_threads():
    engine = EvaluationEngine(_evaluator(train_score), n_jobs=2)
    try:
        # lambda (no os.environ.get, que cloudpickle serializaría con el entorno del padre)
        value = engine._get_executor().submit(lambda: os.environ.get("OMP_NUM_THREADS")).result()
    finally:
        engine.close()
    assert value == str(max(1, cpu_count() // 2))


@pytest.mark.parametrize("n_jobs,granularity", [(2, "fold"), (2, "individual"), (-1, "auto")])
def test_genetic_search_parallel_matches_sequential(n_jobs, granularity):
    X, y = load_iris(return_X_y=True)

    def run(**kw):
        gs = GeneticSearch(estimator_class=DecisionTreeClassifier, hyperparam_space=SPACE, cv=3, seed=11,
                           generations=3, population_size=8, use_parallel=False, **kw)
        gs.fit(X, y)
        return gs.best_params_, gs.populations_["fitness"].tolist(), gs.n_trials_

    assert run(n_jobs=n_jobs, parallel_granularity=granularity) == run()


def test_new_params_are_sklearn_params():
    gs = GeneticSearch(estimator_class=DecisionTreeClassifier, hyperparam_space=SPACE, n_jobs=4,
                       parallel_granularity="individual")
    params = gs.get_params()
    assert params["n_jobs"] == 4 and params["parallel_granularity"] == "individual"
    cloned = clone(gs)
    assert cloned.n_jobs == 4 and cloned.parallel_granularity == "individual"
