Search algorithms
=================

By default ``GeneticSearch`` uses the original generational genetic algorithm
(``algorithm="ga"``). Other algorithms are available through an **ask/tell** interface
and are selected with the ``algorithm`` parameter:

.. list-table::
   :header-rows: 1

   * - Name
     - Algorithm
     - ``algorithm_params``
     - Async
   * - ``"ga"`` (default)
     - Generational GA with elitism (DEAP)
     - use ``cxpb``, ``mutpb``, ``tournsize``, ``indpb``, ``n_elites``
     - no
   * - ``"de"``
     - Differential Evolution rand/1/bin
     - ``F=0.7``, ``CR=0.9``
     - no
   * - ``"cmaes"``
     - CMA-ES
     - ``sigma=0.3``
     - no
   * - ``"pso"``
     - Particle Swarm Optimization (global best)
     - ``w=0.7``, ``c1=1.5``, ``c2=1.5``
     - no
   * - ``"steady_state"``
     - Steady-state GA (each result replaces the worst individual)
     - ``tournsize=3``, ``cxpb=0.5``, ``indpb=0.2``, ``sigma=0.3``
     - yes
   * - ``"mu_plus_lambda"``
     - (μ+λ) evolution strategy, or (μ,λ) with ``comma=True``
     - ``comma=False`` plus the ``"steady_state"`` operators
     - no
   * - ``"islands"``
     - Island model: (μ+λ) subpopulations with ring migration
     - ``n_islands=4``, ``migration_interval=3``, ``n_migrants=1``, ``island_params={}``
     - no
   * - ``"native_ga"``
     - Generational GA with the variation step in C++/OpenMP (see :doc:`native`)
     - ``n_elites=2``, ``tournsize=3``, ``cxpb=0.5``, ``mutpb=0.8``, ``indpb=0.2``, ``sigma=0.3``, ``n_threads=0``
     - no
   * - ``"native_de"``
     - Differential Evolution rand/1/bin with trial generation in C++/OpenMP (see :doc:`native`)
     - ``F=0.7``, ``CR=0.9``, ``n_threads=0``
     - no
   * - ``"nsga2"``
     - NSGA-II: fitness (max) and a genome ``cost`` (min); see ``pareto_front()``
     - ``cost`` (required), ``cxpb=0.9``, ``indpb=0.2``, ``sigma=0.3``
     - no
   * - ``"random"``
     - Random search (baseline)
     -
     - yes

.. code-block:: python

    opt = GeneticSearch(estimator_class=RandomForestClassifier, hyperparam_space=space, cv=5,
                        algorithm="de", algorithm_params={"F": 0.8, "CR": 0.9},
                        generations=10, population_size=20)

Every algorithm uses the same budget (``population_size * (generations + 1)`` candidates),
fitness cache, parallel engine, early stopping, ``initial_params``/``include_default``
seeding and results (``logbook_``, ``populations_``, ``n_trials_``).

Asynchronous evaluation
-----------------------

With ``async_eval=True`` (only for ``"steady_state"`` and ``"random"``) there is no
generation barrier: as soon as any worker finishes, the algorithm receives the result and
a new candidate is submitted. This keeps every core busy when training times vary a lot
between candidates (e.g. ``n_estimators`` from 5 to 250). Each block of
``population_size`` results is recorded as one generation.

.. code-block:: python

    opt = GeneticSearch(..., algorithm="steady_state", async_eval=True, n_jobs=-1)

Multi-fidelity evaluation
-------------------------

With ``fidelity=f`` (``0 < f < 1``) each generation's new candidates are first evaluated
on a fixed (stratified) fraction ``f`` of the rows, and only the best ``promote_ratio``
(default 1/3) are evaluated on the full data: one rung of successive halving per
generation. The others keep their low-fidelity score, capped so that it never beats a
promoted candidate, so the reported best is always a full-fidelity result. It works with
``"ga"`` and every ask/tell algorithm, but not with ``async_eval``.

.. code-block:: python

    opt = GeneticSearch(..., fidelity=0.25, promote_ratio=1/3, n_jobs=-1)

The saving grows with the training cost per row (large datasets, many trees); the price is
a noisier selection, so check the score on held-out data.

Multi-objective search (NSGA-II)
--------------------------------

``"nsga2"`` trades the fitness against a cost you compute from the genome (genes follow
the order of the evolvable hyperparameters), for instance a proxy of the training time:

.. code-block:: python

    names = list(space.evolvable_hyperparams)          # e.g. [..., "n_estimators", "max_depth", ...]
    cost = lambda g: g[names.index("n_estimators")] * g[names.index("max_depth")]
    opt = GeneticSearch(..., algorithm="nsga2", algorithm_params={"cost": cost}).fit(X, y)
    front = opt._optimizer_service.optimizer.genetic_algorithm.algorithm_.pareto_front()
    # [(genome, fitness, cost), ...] sorted by cost

Surrogate-assisted screening
----------------------------

With ``surrogate=True`` the screening uses no data at all: a kNN regressor (native kernel,
inverse-distance weighting over the 5 nearest genomes in the normalized space) fitted on
every candidate already evaluated predicts the fitness of the new ones. The top
``promote_ratio`` plus a random 10% (exploration, so the surrogate does not only confirm
its own bias) are trained; the rest keep the capped prediction. The first generation is
always evaluated in full. Not compatible with ``fidelity`` or ``async_eval``.

.. code-block:: python

    opt = GeneticSearch(..., surrogate=True, promote_ratio=1/3, n_jobs=-1)

Writing your own algorithm
--------------------------

Subclass :class:`~mloptimizer.domain.optimization.algorithms.SearchAlgorithm` and
implement ``ask(n)`` (return ``n`` integer genomes) and ``tell(genomes, fitnesses)``.
After ``setup`` the instance has ``self.low``/``self.high`` (gene bounds), ``self.rng``
(a local ``numpy.random.Generator``), ``self.maximize`` and helpers ``_decode``/``_encode``
(normalized ``[0, 1]^d`` <-> genome) and ``_score`` (fitness as a value to maximize).

.. code-block:: python

    from mloptimizer.domain.optimization.algorithms import SearchAlgorithm

    class HillClimber(SearchAlgorithm):
        def ask(self, n):
            if not hasattr(self, "best"):
                return [self._decode(u) for u in self._initial_points(n)]
            noise = self.rng.normal(0, 0.05, (n, self.dim))
            return [self._decode(self._encode(self.best) + e) for e in noise]

        def tell(self, genomes, fitnesses):
            i = max(range(len(genomes)), key=lambda k: self._score(fitnesses[k]))
            if not hasattr(self, "best") or self._score(fitnesses[i]) > self.best_score:
                self.best, self.best_score = genomes[i], self._score(fitnesses[i])

    opt = GeneticSearch(..., algorithm=HillClimber)  # class, instance or registered name

To make it available by name, register it as an entry point in your package::

    # pyproject.toml of your package
    [project.entry-points."mloptimizer.algorithms"]
    hill_climber = "my_package.algorithms:HillClimber"

and use ``GeneticSearch(..., algorithm="hill_climber")``. See also the example
``examples/plot_custom_algorithm.py``.
