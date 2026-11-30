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
- The default metrics (accuracy, balanced accuracy, MAE, MSE, RMSE) for 1-D numeric labels;
  anything else (text labels, multi-output) still goes to scikit-learn.
- ``surrogate=True``: the kNN surrogate (``knn_predict``).
- :class:`~mloptimizer.domain.model.HistRandomForestClassifier`: a scikit-learn compatible
  random forest on quantile-binned features (``forest_fit``/``forest_predict_proba``), trees
  built in parallel. It has a default hyperparameter space (the same as
  ``RandomForestClassifier``), so ``GeneticSearch`` can tune it directly. It is the only
  part that needs the compiled extension.

Every function takes ``n_threads`` (0 = OpenMP default) and releases the GIL.

Same result with any number of threads
--------------------------------------

A single sequential random generator would make each offspring's random numbers depend
on how many numbers the threads before it consumed, so the population would change with
the number of threads. ``ga_next`` uses a **counter-based** generator instead: offspring
pair ``k`` of generation ``g`` draws from its own SplitMix64 stream seeded by
``(seed, g, k)``. The output is bit-identical with 1 or 12 threads, and also identical to
the pure-Python fallback (the tests check both).

Building from source
--------------------

The package builds with ``scikit-build-core`` (CMake >= 3.18 and a C++17 compiler)::

    pip install -e .            # or: pip install --no-build-isolation -e .

Without OpenMP (e.g. Apple Clang) the kernels run on one thread. Released wheels are
built with ``cibuildwheel`` for Linux, Windows and macOS.

Performance
-----------

``benchmarks/bench_native.py`` measures the GA step against DEAP and pure Python, the
metrics against scikit-learn and the kNN against numpy, pinning each run to the first
``p`` physical cores. Results are in ``benchmarks/results/phase4/``.
