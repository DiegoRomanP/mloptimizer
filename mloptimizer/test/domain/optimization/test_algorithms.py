"""Fase 3: interfaz ask/tell, algoritmos incluidos, registro de plugins y evaluación asíncrona."""
import numpy as np
import pytest
from sklearn.base import clone
from sklearn.datasets import load_iris
from sklearn.tree import DecisionTreeClassifier

from mloptimizer.domain.hyperspace import Hyperparam, HyperparameterSpace
from mloptimizer.domain.optimization import GeneticAlgorithm
from mloptimizer.domain.optimization import algorithms as algs
from mloptimizer.domain.optimization.algorithms import registry
from mloptimizer.infrastructure.tracking import Tracker
from mloptimizer.interfaces.api import GeneticSearch

BOUNDS = (-100, 100)
DIMS = 4
ASK_TELL = ["random", "de", "cmaes", "pso", "steady_state", "mu_plus_lambda", "islands", "native_ga", "native_de"]


class Sphere:
    """Distancia al óptimo (37, -20, ...): positiva, 0 en el óptimo."""

    def __init__(self, sign=1):
        self.sign = sign
        self.target = np.array([37, -20, 5, 60][:DIMS])

    def evaluate_individual(self, individual):
        return (self.sign * float(np.sum((np.asarray(individual) - self.target) ** 2)),)


class Constant:
    def evaluate_individual(self, individual):
        return (1.0,)


def _ga(evaluator, maximize, seed=0):
    space = HyperparameterSpace(fixed_hyperparams={}, evolvable_hyperparams={
        f"x{i}": Hyperparam(f"x{i}", *BOUNDS, "int") for i in range(DIMS)})
    tracker = Tracker("t", use_parallel=True, disable_file_output=True)
    tracker.start_optimization("t", generations=1)
    return GeneticAlgorithm(hyperparam_space=space, tracker=tracker, seed=seed, evaluator=evaluator,
                            use_parallel=False, maximize=maximize)


def _run(name, maximize=True, seed=0, gens=25, pop=20, **kw):
    ga = _ga(Sphere(-1 if maximize else 1), maximize, seed)
    _, logbook, hof = ga.ask_tell_run(algs.make_algorithm(name), population_size=pop, n_generations=gens,
                                      n_elites=3, **kw)
    return ga, logbook, hof


@pytest.mark.parametrize("name", ASK_TELL)
def test_genomes_are_ints_within_bounds(name):
    algo = algs.make_algorithm(name).setup([BOUNDS] * DIMS, seed=1, population_size=10)
    for _ in range(3):
        genomes = algo.ask(10)
        assert len(genomes) == 10
        assert all(isinstance(v, int) and BOUNDS[0] <= v <= BOUNDS[1] for g in genomes for v in g)
        algo.tell(genomes, [float(-sum(abs(v) for v in g)) for g in genomes])


@pytest.mark.parametrize("name", ["de", "cmaes", "pso", "steady_state", "mu_plus_lambda", "islands", "native_ga", "native_de"])
@pytest.mark.parametrize("maximize", [True, False])
def test_algorithms_beat_random_search(name, maximize):
    sign = 1 if maximize else -1
    _, _, hof_rand = _run("random", maximize)
    ga, logbook, hof = _run(name, maximize)
    gen0_best = logbook[0]["max"] if maximize else logbook[0]["min"]
    assert sign * hof[0].fitness.values[0] > sign * gen0_best
    assert sign * hof[0].fitness.values[0] > sign * hof_rand[0].fitness.values[0]
    assert len(ga.populations) == 26 and all(len(p) == 20 for p in ga.populations)


@pytest.mark.parametrize("name", ASK_TELL)
def test_same_seed_same_result(name):
    assert list(_run(name, seed=5)[2][0]) == list(_run(name, seed=5)[2][0])


def test_fitness_cache_and_nevals():
    ga, logbook, _ = _run("de")
    unique = {tuple(ind) for p in ga.populations for ind, _ in p}
    assert sum(r["nevals"] for r in logbook) == len(unique)


def test_initial_genomes_are_used():
    algo = algs.DifferentialEvolution().setup([BOUNDS] * DIMS, seed=0, population_size=5,
                                             initial_genomes=[[1, 2, 3, 4]])
    assert algo.ask(5)[0] == [1, 2, 3, 4]


def test_early_stopping_in_ask_tell():
    ga = _ga(Constant(), maximize=True)
    ga.ask_tell_run(algs.make_algorithm("de"), population_size=10, n_generations=20,
                    early_stopping=True, patience=3, min_delta=0.0)
    assert ga.stopped_early_ and ga.generations_run_ == 3


def test_registry_names_classes_instances_and_errors():
    assert set(ASK_TELL) <= set(algs.available_algorithms()) and "ga" in algs.available_algorithms()
    assert isinstance(algs.make_algorithm(algs.DifferentialEvolution, {"F": 0.5}), algs.DifferentialEvolution)
    user_instance = algs.DifferentialEvolution(F=0.4)
    built = algs.make_algorithm(user_instance)
    assert built is not user_instance and built.F == 0.4
    with pytest.raises(ValueError, match="Available"):
        algs.make_algorithm("nope")
    with pytest.raises(ValueError):
        algs.make_algorithm(user_instance, {"F": 0.1})
    with pytest.raises(TypeError):
        algs.make_algorithm(dict)


def test_plugin_entry_point(monkeypatch):
    class MyAlgo(algs.RandomSearch):
        pass

    class FakeEntryPoint:
        name = "my_algo"

        def load(self):
            return MyAlgo

    monkeypatch.setattr(registry, "_plugin_entry_points", lambda: {"my_algo": FakeEntryPoint()})
    assert "my_algo" in algs.available_algorithms()
    assert isinstance(algs.make_algorithm("my_algo"), MyAlgo)


def test_async_requires_supporting_algorithm():
    ga = _ga(Sphere(), maximize=False)
    with pytest.raises(ValueError, match="supports_async"):
        ga.ask_tell_run(algs.make_algorithm("de"), population_size=5, n_generations=1, async_eval=True)


def test_async_sequential_is_deterministic_and_uses_budget():
    runs = [_run("steady_state", maximize=False, gens=10, pop=8, async_eval=True) for _ in range(2)]
    (ga, logbook, hof), (_, _, hof2) = runs
    assert list(hof[0]) == list(hof2[0])
    assert sum(len(p) for p in ga.populations) == 8 * 11
    assert hof[0].fitness.values[0] < logbook[0]["min"]


# --- Integración con GeneticSearch ------------------------------------------------------
SPACE = HyperparameterSpace.get_default_hyperparameter_space(DecisionTreeClassifier)


def _search(**kw):
    X, y = load_iris(return_X_y=True)
    gs = GeneticSearch(estimator_class=DecisionTreeClassifier, hyperparam_space=SPACE, cv=3, seed=3,
                       generations=4, population_size=8, use_parallel=False, **kw)
    return gs.fit(X, y)


@pytest.mark.parametrize("name", ["de", "cmaes", "pso", "steady_state", "random", "mu_plus_lambda", "islands", "native_ga", "native_de"])
def test_genetic_search_with_algorithm(name):
    gs = _search(algorithm=name)
    assert len(gs.populations_) == 8 * 5
    assert 0 < gs.n_trials_ <= 8 * 5
    assert gs.score(*load_iris(return_X_y=True)) > 0.9
    assert _search(algorithm=name).best_params_ == gs.best_params_


def test_genetic_search_async_parallel():
    gs = _search(algorithm="steady_state", async_eval=True, n_jobs=2)
    assert len(gs.populations_) == 8 * 5
    assert 0 < gs.n_trials_ <= 8 * 5


def test_genetic_search_rejects_bad_combinations():
    with pytest.raises(ValueError):
        _search(async_eval=True)
    with pytest.raises(ValueError):
        _search(algorithm_params={"F": 0.5})


def test_genetic_search_algorithm_params_are_sklearn_params():
    gs = GeneticSearch(estimator_class=DecisionTreeClassifier, hyperparam_space=SPACE, algorithm="de",
                       algorithm_params={"F": 0.5}, async_eval=False)
    cloned = clone(gs)
    assert cloned.algorithm == "de" and cloned.algorithm_params == {"F": 0.5}


def test_comma_selection_keeps_only_children():
    algo = algs.make_algorithm("mu_plus_lambda", {"comma": True}).setup([BOUNDS] * DIMS, seed=0, population_size=4)
    algo.tell(algo.ask(4), [10.0, 9.0, 8.0, 7.0])
    children = algo.ask(4)
    algo.tell(children, [1.0, 2.0, 3.0, 4.0])
    assert sorted(algo.fit) == [1.0, 2.0, 3.0, 4.0]


def test_islands_ring_migration():
    algo = algs.make_algorithm("islands", {"n_islands": 2, "migration_interval": 1}).setup(
        [BOUNDS] * DIMS, seed=0, population_size=4)
    genomes = algo.ask(4)
    algo.tell(genomes, [100.0, 1.0, 2.0, 3.0])  # el mejor está en la isla 0
    assert 100.0 in algo.islands[1].fit


def test_native_ga_same_result_with_python_fallback(monkeypatch):
    from mloptimizer import _native
    from mloptimizer._native import _fallback
    native = list(_run("native_ga", seed=2, gens=5)[2][0])
    monkeypatch.setattr(_native, "ga_next", _fallback.ga_next)
    assert list(_run("native_ga", seed=2, gens=5)[2][0]) == native


def test_native_de_same_result_with_python_fallback(monkeypatch):
    from mloptimizer import _native
    from mloptimizer._native import _fallback
    native = list(_run("native_de", seed=2, gens=5)[2][0])
    monkeypatch.setattr(_native, "de_next", _fallback.de_next)
    assert list(_run("native_de", seed=2, gens=5)[2][0]) == native


def test_genetic_algorithms_do_not_share_deap_state():
    import pickle
    ga_max, ga_min = _ga(Sphere(-1), True), _ga(Sphere(1), False)  # antes el segundo borraba la clase del primero
    a, b = ga_max.Individual([1, 2]), ga_min.Individual([1, 2])
    a.fitness.values, b.fitness.values = (1.0,), (1.0,)
    assert a.fitness.weights == (1.0,) and b.fitness.weights == (-1.0,)
    c = pickle.loads(pickle.dumps(a))  # clases de módulo: se deserializan en cualquier proceso
    assert c == a and c.fitness.values == (1.0,) and c.fitness.weights == (1.0,)


def test_nsga2_finds_a_pareto_front():
    algo = algs.make_algorithm("nsga2", {"cost": lambda g: abs(g[0])}).setup([BOUNDS] * 2, seed=0, population_size=16)
    for _ in range(30):
        genomes = algo.ask(16)
        algo.tell(genomes, [-float((g[0] - 50) ** 2 + g[1] ** 2) for g in genomes])
    front = algo.pareto_front()
    costs, fits = [c for _, _, c in front], [f for _, f, _ in front]
    assert costs == sorted(costs) and fits == sorted(fits)  # más coste solo si mejora la fitness
    assert costs[0] <= 5 and costs[-1] >= 40
    with pytest.raises(ValueError):
        algs.make_algorithm("nsga2")


def test_genetic_search_with_nsga2():
    gs = _search(algorithm="nsga2", algorithm_params={"cost": lambda g: g[0]})
    algo = gs._optimizer_service.optimizer.genetic_algorithm.algorithm_
    assert len(algo.pareto_front()) >= 1 and gs.score(*load_iris(return_X_y=True)) > 0.9
