Distributed island model (MPI)
==============================

:func:`~mloptimizer.infrastructure.distributed.mpi_island_search` runs one island per MPI
rank. Each rank evolves its own (μ+λ) population (seed ``seed + rank``) and evaluates it
with its own ``n_jobs`` workers; every ``migration_interval`` generations it sends its
best ``n_migrants`` genomes to the next rank (ring) with a non-blocking ``isend`` and takes
in, without waiting, whatever the previous rank already sent. Only genomes and their fitness
travel, so the communication cost is tiny compared with training models.

It needs the optional ``mpi4py`` package and an MPI runtime (``pip install mpi4py mpich``
provides both).

.. code-block:: python

    # islands.py
    from mloptimizer.infrastructure.distributed import mpi_island_search

    search = GeneticSearch(estimator_class=RandomForestClassifier, hyperparam_space=space,
                           cv=5, seed=0, generations=10, population_size=12, n_jobs=4)
    result = mpi_island_search(search, X, y, migration_interval=2, n_migrants=1)
    # On every rank: result["best_params"], result["best_fitness"], result["best_rank"],
    # result["stats"] (per rank: wall_s, comm_s, n_sent, n_received, n_trials)

.. code-block:: bash

    mpiexec -n 4 python islands.py

``migration_interval=0`` gives isolated islands (no communication). The same algorithm can
be used directly with :class:`~mloptimizer.infrastructure.distributed.MPIIslandModel` in
``GeneticSearch(algorithm=MPIIslandModel, algorithm_params={...})``; then call
:func:`~mloptimizer.infrastructure.distributed.finalize_migrations` on every rank after
``fit``. ``benchmarks/bench_mpi.py`` measures scaling and the effect of the migration
settings (results in ``benchmarks/results/phase6/``).
