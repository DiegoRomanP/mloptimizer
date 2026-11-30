Parallel processing
===================

The evaluation of individuals (training and scoring each candidate model) dominates the
runtime, so ``mloptimizer`` parallelizes it with a dedicated process pool
(:class:`~mloptimizer.infrastructure.execution.EvaluationEngine`).

.. code-block:: python

    from mloptimizer.interfaces import GeneticSearch, HyperparameterSpaceBuilder
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.datasets import load_breast_cancer

    X, y = load_breast_cancer(return_X_y=True)
    space = HyperparameterSpaceBuilder.get_default_space(RandomForestClassifier)

    opt = GeneticSearch(estimator_class=RandomForestClassifier, hyperparam_space=space,
                        cv=5, generations=10, population_size=20, seed=0,
                        n_jobs=-1,                    # all CPUs (None: use_parallel decides)
                        parallel_granularity="auto")  # "fold" | "individual" | "auto"
    opt.fit(X, y)

Parameters
----------

- ``n_jobs``: number of worker processes, with joblib conventions (``-1`` = all CPUs,
  ``-2`` = all but one). ``None`` keeps the historical behaviour: all CPUs if
  ``use_parallel=True``, sequential otherwise.
- ``parallel_granularity``:

  - ``"fold"``: one task per (individual, CV fold). With ``population_size=20`` and
    ``cv=5`` each generation has up to 100 tasks instead of 20, which balances the load
    much better on many cores. It needs ``cv=`` with a deterministic splitter (integer
    ``random_state`` or ``shuffle=False``).
  - ``"individual"``: one task per individual (any ``eval_function``).
  - ``"auto"`` (default): ``"fold"`` when possible, ``"individual"`` otherwise.

- ``async_eval``: asynchronous steady-state evaluation, see :doc:`algorithms`.

Results are identical to the sequential run with the same ``seed`` (except with
``async_eval=True``, where they depend on the completion order).

How it works
------------

- The evaluator, the data and the CV splits are serialized **once** per run to a state
  file that each worker loads on its first task; tasks only carry the genome.
- Each worker limits its BLAS/OpenMP threads to ``cpu_count // n_jobs`` to avoid
  oversubscription with multithreaded models (XGBoost, LightGBM).
- Genomes already evaluated are taken from a fitness cache and not trained again.

.. note::
   Starting the pool costs about one second. For very cheap models (e.g. a decision
   tree on a small dataset) sequential execution (``n_jobs=1``) is usually faster.

.. warning::
   CatBoost ignores the OpenMP thread limits; set its ``thread_count`` in the fixed
   hyperparameters when using ``n_jobs > 1``.

Benchmarks of the speedup are in the repository folder ``benchmarks/``.
