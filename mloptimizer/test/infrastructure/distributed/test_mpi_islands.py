"""Fase 6: modelo de islas sobre MPI (una isla por rank, migración asíncrona en anillo)."""
import json
import os
import shutil
import subprocess
import sys

import pytest

pytest.importorskip("mpi4py")
from mloptimizer.infrastructure.distributed import MPIIslandModel, mpi_island_search  # noqa: E402

BOUNDS = [(-50, 50)] * 3
SCRIPT = """
import json
from sklearn.datasets import load_breast_cancer
from sklearn.tree import DecisionTreeClassifier
from mloptimizer.domain.hyperspace import HyperparameterSpace
from mloptimizer.interfaces.api import GeneticSearch
from mloptimizer.infrastructure.distributed import mpi_island_search
X, y = load_breast_cancer(return_X_y=True)
space = HyperparameterSpace.get_default_hyperparameter_space(DecisionTreeClassifier)
gs = GeneticSearch(estimator_class=DecisionTreeClassifier, hyperparam_space=space, cv=3, seed=0,
                   generations=4, population_size=6, use_parallel=False)
r = mpi_island_search(gs, X, y, migration_interval=1, n_migrants=2)
print("RESULT", json.dumps({"best": r["best_fitness"], "rank": r["best_rank"], "stats": r["stats"]}))
"""


def _mpiexec():
    local = os.path.join(os.path.dirname(sys.executable), "mpiexec")
    return local if os.path.exists(local) else shutil.which("mpiexec")


def test_single_rank_is_a_plain_mu_plus_lambda_island():
    algo = MPIIslandModel(migration_interval=1).setup(BOUNDS, seed=0, population_size=6)
    assert algo.size == 1
    for _ in range(5):
        genomes = algo.ask(6)
        algo.tell(genomes, [-float(sum(v * v for v in g)) for g in genomes])
    assert algo.n_sent_ == 0 and algo.comm_time_ == 0.0


def test_absorb_replaces_the_worst_only_if_better():
    algo = MPIIslandModel().setup(BOUNDS, seed=0, population_size=3)
    algo.tell(algo.ask(3), [1.0, 2.0, 3.0])
    algo.absorb([(0.5, [9, 9, 9])])
    assert [9, 9, 9] not in algo.island.pop
    algo.absorb([(10.0, [9, 9, 9])])
    assert [9, 9, 9] in algo.island.pop and min(algo.island.fit) == 2.0


def test_single_process_search_runs():
    from sklearn.datasets import load_iris
    from sklearn.tree import DecisionTreeClassifier
    from mloptimizer.domain.hyperspace import HyperparameterSpace
    from mloptimizer.interfaces.api import GeneticSearch
    gs = GeneticSearch(estimator_class=DecisionTreeClassifier, cv=3, seed=0, generations=2, population_size=5,
                       hyperparam_space=HyperparameterSpace.get_default_hyperparameter_space(DecisionTreeClassifier),
                       use_parallel=False)
    r = mpi_island_search(gs, *load_iris(return_X_y=True))
    assert r["best_rank"] == 0 and r["best_fitness"] > 0.9 and len(r["stats"]) == 1


@pytest.mark.skipif(_mpiexec() is None, reason="mpiexec no disponible")
def test_two_ranks_migrate_and_agree_on_the_best(tmp_path):
    script = tmp_path / "islands.py"
    script.write_text(SCRIPT)
    out = subprocess.run([_mpiexec(), "-n", "2", sys.executable, str(script)], capture_output=True, text=True,
                         timeout=300)
    assert out.returncode == 0, out.stderr[-2000:]
    results = [json.loads(line.split("RESULT ", 1)[1]) for line in out.stdout.splitlines() if "RESULT " in line]
    assert len(results) == 2 and results[0]["best"] == results[1]["best"]
    stats = results[0]["stats"]
    assert all(s["n_sent"] == 5 for s in stats) and sum(s["n_received"] for s in stats) >= 1
    assert max(s["best_fitness"] for s in stats) == results[0]["best"]
