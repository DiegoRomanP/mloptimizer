Native extension (C++/OpenMP)
=============================

``mloptimizer._native`` holds C++17 kernels built with pybind11 and OpenMP. It is
optional: when the extension is not compiled (or ``MLOPT_NATIVE=0`` is set) the same
functions run from a pure-Python reference, so results do not depend on the build.

.. code-block:: python

    import mloptimizer._native as native
    native.AVAILABLE      # True if the compiled extension is in use
    native.max_threads()  # OpenMP threads used by default

What uses it
------------

- ``algorithm="native_ga"``: generational GA whose whole variation step (elitism,
  tournament, two-point crossover, Gaussian integer mutation) is one ``ga_next`` call.
- ``algorithm="native_de"``: Differential Evolution rand/1/bin whose trial generation is one
  ``de_next`` call (selection is the same as ``"de"``).
- The default metrics (accuracy, balanced accuracy, MAE, MSE, RMSE) for 1-D numeric labels;
  anything else (text labels, multi-output) still goes to scikit-learn.
- ``surrogate=True``: the kNN surrogate (``knn_predict``).
- :class:`~mloptimizer.domain.model.HistRandomForestClassifier`: a scikit-learn compatible
  random forest on quantile-binned features (``forest_fit``/``forest_predict_proba``), trees
  built in parallel. It has a default hyperparameter space (the same as
  ``RandomForestClassifier``), so ``GeneticSearch`` can tune it directly. It is the only
  part that needs the compiled extension.
- Cross-validation of ``HistRandomForestClassifier`` (``cv=`` in ``GeneticSearch``): when the
  splitter partitions the rows (``KFold``, ``StratifiedKFold``), ``forest_cv`` trains the
  trees of every fold in one OpenMP region and predicts each row with its fold's trees.
  The bins are computed once on all the data (quantiles only, no labels, as ``lightgbm.cv``
  does), so scores can differ slightly from fitting each fold separately. Other splitters
  (``ShuffleSplit``, ``TimeSeriesSplit``) use the per-fold loop. With
  ``parallel_granularity="fold"`` the engine splits folds across processes and this path is
  not used: prefer ``n_jobs=1`` and leave the threads to OpenMP.

Every function takes ``n_threads`` (0 = OpenMP default) and releases the GIL.

Same result with any number of threads
--------------------------------------

A single sequential random generator would make each offspring's random numbers depend
on how many numbers the threads before it consumed, so the population would change with
the number of threads. ``ga_next`` uses a **counter-based** generator instead: offspring
pair ``k`` of generation ``g`` draws from its own SplitMix64 stream seeded by
``(seed, g, k)``. ``de_next`` does the same per trial, and tree ``t`` of fold ``f`` in
``forest_cv`` draws from ``(seed, t, f)``. The output is bit-identical with 1 or 12 threads, and also identical to
the pure-Python fallback (the tests check both).

Building from source
--------------------

The package builds with ``scikit-build-core`` (CMake >= 3.18 and a C++17 compiler)::

    pip install -e .            # or: pip install --no-build-isolation -e .

Without OpenMP (e.g. Apple Clang) the kernels run on one thread. Released wheels are
built with ``cibuildwheel`` for Linux, Windows and macOS.

Performance
-----------

``benchmarks/bench_native.py`` measures the GA step against DEAP and pure Python, the DE
trial generation against the Python ``"de"``, ``forest_cv`` against one fit per fold, the
metrics against scikit-learn and the kNN against numpy, pinning each run to the first
``p`` physical cores. Results are in ``benchmarks/results/phase4/``.
