"""Regresiones de la Fase 1: RNG, caché de fitness, early stopping al minimizar y population_2_df."""
import random

import numpy as np
import pytest
from sklearn.datasets import load_iris
from sklearn.tree import DecisionTreeClassifier

from mloptimizer.domain.evaluation import Evaluator, train_score
from mloptimizer.domain.hyperspace import Hyperparam, HyperparameterSpace
from mloptimizer.domain.optimization import GeneticAlgorithm
from mloptimizer.domain.population import IndividualUtils
from mloptimizer.infrastructure.tracking import Tracker
from mloptimizer.interfaces.api import GeneticSearch


def _space(dims=5):
    return HyperparameterSpace(
        fixed_hyperparams={},
        evolvable_hyperparams={f"x{i}": Hyperparam(f"x{i}", -512, 512, "int") for i in range(dims)},
    )


class CountingRastrigin:
    def __init__(self):
        self.calls = 0

    def evaluate_individual(self, individual):
        self.calls += 1
        x = np.asarray(individual, dtype=float) / 100
        return (-(10 * len(x) + np.sum(x * x - 10 * np.cos(2 * np.pi * x))),)


class Monotonic:
    """Cada evaluación nueva devuelve un valor estrictamente mejor que las anteriores."""

    def __init__(self, maximize):
        self.sign = 1 if maximize else -1
        self.calls = 0

    def evaluate_individual(self, individual):
        self.calls += 1
        return (self.sign * self.calls,)


def _ga(evaluator, maximize=True, seed=0, dims=5):
    tracker = Tracker("t", use_parallel=True, disable_file_output=True)
    tracker.start_optimization("t", generations=1)
    return GeneticAlgorithm(hyperparam_space=_space(dims), tracker=tracker, seed=seed,
                            evaluator=evaluator, use_parallel=False, maximize=maximize)


def _run(ga, gens, pop=30, **kw):
    return ga.custom_run(population_size=pop, n_generations=gens, cxpb=0.5, mutation_prob=0.8,
                         n_elites=3, tournsize=3, indpb=0.2, **kw)


def _unique(ga):
    return {tuple(ind) for p in ga.populations for ind, _ in p}


def test_individual_utils_does_not_reseed_global_rng():
    random.seed(1)
    expected = random.random()
    random.seed(1)
    IndividualUtils(hyperparam_space=_space(), mlopt_seed=123)
    assert random.random() == expected


def test_search_keeps_exploring_with_more_generations():
    # Antes del arreglo el RNG se reiniciaba en cada individuo y la búsqueda se congelaba.
    short, long_ = _ga(CountingRastrigin()), _ga(CountingRastrigin())
    _run(short, 20)
    _run(long_, 80)
    assert len(_unique(long_)) > 1.5 * len(_unique(short))


def test_fitness_cache_evaluates_each_genome_once():
    ev = CountingRastrigin()
    ga = _ga(ev)
    _, logbook, _ = _run(ga, 30)
    assert ev.calls == len(_unique(ga))
    assert sum(r["nevals"] for r in logbook) == ev.calls


def test_same_seed_same_result():
    a, b = _ga(CountingRastrigin(), seed=7), _ga(CountingRastrigin(), seed=7)
    _, _, hof_a = _run(a, 15)
    _, _, hof_b = _run(b, 15)
    assert list(hof_a[0]) == list(hof_b[0])
    assert a.population_2_df().equals(b.population_2_df())


@pytest.mark.parametrize("maximize", [True, False])
def test_early_stopping_respects_direction(maximize):
    ga = _ga(Monotonic(maximize), maximize=maximize)
    _run(ga, 12, pop=10, early_stopping=True, patience=2, min_delta=0.0)
    assert not ga.stopped_early_
    assert ga.generations_run_ == 12


def test_population_df_matches_full_recomputation():
    ga = _ga(CountingRastrigin())
    _run(ga, 5, pop=10)
    first = ga.population_2_df()
    utils = IndividualUtils(hyperparam_space=ga.hyperparam_space)
    rows = [{**utils.individual2dict(ind), "fitness": fit.values[0], "population": n}
            for n, p in enumerate(ga.populations) for ind, fit in p]
    assert len(first) == len(rows) == 6 * 10
    assert first.to_dict("records") == rows
    assert ga.population_2_df().equals(first)


def test_evaluator_follows_eval_function_changes():
    X, y = load_iris(return_X_y=True)
    utils = IndividualUtils(hyperparam_space=HyperparameterSpace.get_default_hyperparameter_space(
        DecisionTreeClassifier), estimator_class=DecisionTreeClassifier, mlopt_seed=0)
    ev = Evaluator(DecisionTreeClassifier, X, y, eval_function=train_score, individual_utils=utils)
    clf = DecisionTreeClassifier(random_state=0)
    assert ev.evaluate(clf, X, y)["accuracy"] == 1.0

    def new_style(estimator, X, y, metrics):
        return {k: 0.5 for k in metrics}

    ev.eval_function = new_style
    assert ev.evaluate(clf, X, y)["accuracy"] == 0.5


def test_default_hyperparam_space_when_none():
    gs = GeneticSearch(estimator_class=DecisionTreeClassifier, hyperparam_space=None)
    assert gs.hyperparam_space.evolvable_hyperparams


def test_parallel_matches_sequential():
    X, y = load_iris(return_X_y=True)
    space = HyperparameterSpace.get_default_hyperparameter_space(DecisionTreeClassifier)
    results = []
    for parallel in (False, True):
        gs = GeneticSearch(estimator_class=DecisionTreeClassifier, hyperparam_space=space, cv=3,
                           seed=7, generations=3, population_size=8, use_parallel=parallel)
        gs.fit(X, y)
        results.append((gs.best_params_, gs.populations_["fitness"].tolist()))
    assert results[0] == results[1]
