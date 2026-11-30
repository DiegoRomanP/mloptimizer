"""Distributed island model over MPI (one island per rank, asynchronous ring migration).

Run with ``mpiexec -n P python script.py``. Each rank evolves its own (μ+λ) island with its
own seed and evaluates it with its local ``n_jobs`` workers. Every ``migration_interval``
generations a rank sends its best ``n_migrants`` genomes to the next rank with a
non-blocking ``isend`` and, without waiting, takes in whatever the previous rank has already
sent (``iprobe`` + ``recv``). No rank ever blocks on another during the search, so a slow
island does not stall the rest. Only fitness values travel (a few genomes per message): the
evaluation of a genome is never repeated on another rank.

.. code-block:: python

    from mloptimizer.infrastructure.distributed import mpi_island_search

    search = GeneticSearch(estimator_class=..., hyperparam_space=..., cv=5, seed=0,
                           generations=10, population_size=10, n_jobs=4)
    result = mpi_island_search(search, X, y, migration_interval=3, n_migrants=2)
    # every rank gets the same result["best_params"] (the best over all islands)
"""
import time

import numpy as np
from sklearn.base import clone, is_classifier

from mloptimizer.domain.optimization.algorithms import MuPlusLambda, SearchAlgorithm

_TAG = 77
#: isend pendientes de completar en este proceso (se cierran en finalize_migrations)
_PENDING_SENDS = []


def _comm():
    from mpi4py import MPI
    return MPI.COMM_WORLD


class MPIIslandModel(SearchAlgorithm):
    """
    One (μ+λ) island per MPI rank with asynchronous ring migration.

    Parameters
    ----------
    migration_interval : int, default=3
        Generations between migrations (0 = isolated islands, no communication).
    n_migrants : int, default=1
        Best genomes sent per migration.
    island_params : dict, optional
        Keyword arguments for the :class:`MuPlusLambda` island.

    Attributes
    ----------
    comm_time_ : float
        Seconds spent in MPI calls on this rank.
    n_sent_, n_received_ : int
        Messages sent and received.
    """

    def __init__(self, migration_interval=3, n_migrants=1, island_params=None):
        self.migration_interval, self.n_migrants = migration_interval, n_migrants
        self.island_params = dict(island_params or {})

    def setup(self, bounds, maximize=True, seed=None, population_size=20, initial_genomes=None):
        super().setup(bounds, maximize, seed, population_size, initial_genomes)
        comm = _comm()
        self.rank, self.size = comm.Get_rank(), comm.Get_size()
        island_seed = None if seed is None else int(np.random.SeedSequence([seed, self.rank]).generate_state(1)[0])
        self.island = MuPlusLambda(**self.island_params).setup(
            bounds, maximize, island_seed, population_size, initial_genomes if self.rank == 0 else [])
        self.generation, self.comm_time_, self.n_sent_, self.n_received_ = 0, 0.0, 0, 0
        return self

    def ask(self, n):
        return self.island.ask(n)

    def tell(self, genomes, fitnesses):
        self.island.tell(genomes, fitnesses)
        self.generation += 1
        if self.size > 1 and self.migration_interval > 0:
            t0 = time.perf_counter()
            self._receive()
            if self.generation % self.migration_interval == 0:
                self._send()
            self.comm_time_ += time.perf_counter() - t0

    def _send(self):
        isl = self.island
        best = sorted(zip(isl.fit, isl.pop), key=lambda fg: fg[0], reverse=True)[:self.n_migrants]
        # Se envía la puntuación interna (siempre a maximizar) junto al genoma
        _PENDING_SENDS.append(_comm().isend(best, dest=(self.rank + 1) % self.size, tag=_TAG))
        self.n_sent_ += 1
        _PENDING_SENDS[:] = [r for r in _PENDING_SENDS if not r.Test()]

    def _receive(self):
        comm = _comm()
        source = (self.rank - 1) % self.size
        while comm.iprobe(source=source, tag=_TAG):
            self.absorb(comm.recv(source=source, tag=_TAG))
            self.n_received_ += 1

    def absorb(self, migrants):
        """Each migrant replaces the worst genome of the island if it is better and new."""
        isl = self.island
        for score, genome in migrants:
            worst = int(np.argmin(isl.fit))
            if score > isl.fit[worst] and list(genome) not in isl.pop:
                isl.pop[worst], isl.fit[worst] = list(genome), score


def finalize_migrations(comm=None):
    """Complete this rank's pending sends and drop unread migrants; call on every rank."""
    from mpi4py import MPI
    comm = comm or _comm()
    # Mientras queden envíos sin completar se siguen leyendo los mensajes entrantes:
    # si todos esperaran sin leer, un mensaje grande (protocolo rendezvous) bloquearía a ambos
    while not MPI.Request.Testall(_PENDING_SENDS):
        while comm.iprobe(source=MPI.ANY_SOURCE, tag=_TAG):
            comm.recv(source=MPI.ANY_SOURCE, tag=_TAG)
    _PENDING_SENDS.clear()
    comm.Barrier()
    while comm.iprobe(source=MPI.ANY_SOURCE, tag=_TAG):
        comm.recv(source=MPI.ANY_SOURCE, tag=_TAG)


def mpi_island_search(search, X, y, migration_interval=3, n_migrants=1, island_params=None, comm=None):
    """
    Run ``search`` (a :class:`~mloptimizer.interfaces.api.GeneticSearch`) as one island per rank.

    The ``algorithm`` of ``search`` is replaced by :class:`MPIIslandModel`; each rank uses
    ``seed + rank``. Returns, on every rank, a dict with the global ``best_params``,
    ``best_fitness`` and ``best_rank``, this rank's fitted ``search`` and per-rank stats
    (``wall_s``, ``comm_s``, ``n_trials``, ``best_fitness``).
    """
    comm = comm or _comm()
    rank = comm.Get_rank()
    params = {"algorithm": MPIIslandModel, "async_eval": False,
              "algorithm_params": {"migration_interval": migration_interval, "n_migrants": n_migrants,
                                   "island_params": island_params}}
    if search.seed is not None:
        params["seed"] = search.seed + rank
    local = clone(search).set_params(**params)
    t0 = time.perf_counter()
    local.fit(X, y)
    wall = time.perf_counter() - t0
    finalize_migrations(comm)

    fitness = local.populations_["fitness"]
    maximize = is_classifier(local.estimator_class)
    best_local = float(fitness.max() if maximize else fitness.min())
    algo = local._optimizer_service.optimizer.genetic_algorithm.algorithm_
    stats = {"rank": rank, "wall_s": wall, "comm_s": algo.comm_time_, "n_sent": algo.n_sent_,
             "n_received": algo.n_received_, "n_trials": int(local.n_trials_), "best_fitness": best_local}
    everyone = comm.allgather((best_local, local.best_params_, stats))
    pick = (max if maximize else min)(range(len(everyone)), key=lambda r: everyone[r][0])
    return {"best_fitness": everyone[pick][0], "best_params": everyone[pick][1], "best_rank": pick,
            "search": local, "stats": [s for _, _, s in everyone]}
