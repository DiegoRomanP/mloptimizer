"""Ask/tell interface for search algorithms.

An algorithm only decides *which* genomes to evaluate next. Evaluation (sequential,
parallel, asynchronous), the fitness cache, tracking and early stopping live in the
runner (:meth:`GeneticAlgorithm.ask_tell_run`), so every algorithm gets them for free.

Genomes use the library's encoding: a list of ints, gene ``i`` in ``[low_i, high_i]``
(the ``min_value``/``max_value`` of each evolvable hyperparameter).
"""
import numpy as np


class SearchAlgorithm:
    """
    Base class for ask/tell search algorithms.

    Subclasses take their own hyperparameters in ``__init__`` and implement
    :meth:`ask` and :meth:`tell`. Internally they always **maximize**: use
    :meth:`_score` to turn the fitness the runner reports into a value to maximize.

    Attributes set by :meth:`setup`
    -------------------------------
    low, high : np.ndarray
        Integer bounds of each gene.
    maximize : bool
        Whether the runner's fitness must be maximized.
    population_size : int
        Number of genomes the runner asks for per generation.
    rng : np.random.Generator
        Local random generator (independent of the global ``random`` state).
    initial_genomes : list of list of int
        Genomes the initial population must include (``initial_params``,
        ``include_default``).
    """

    #: True if the algorithm accepts ``ask(1)``/``tell`` one result at a time in any
    #: order, which allows asynchronous evaluation (``async_eval=True``).
    supports_async = False

    def setup(self, bounds, maximize=True, seed=None, population_size=20, initial_genomes=None):
        bounds = np.asarray(bounds, dtype=float).reshape(-1, 2)
        self.low, self.high = bounds[:, 0], bounds[:, 1]
        self.dim = len(bounds)
        self.maximize = maximize
        self.population_size = int(population_size)
        self.rng = np.random.default_rng(seed)
        self.initial_genomes = [list(g) for g in (initial_genomes or [])]
        return self

    def ask(self, n):
        """Return ``n`` genomes to evaluate."""
        raise NotImplementedError

    def tell(self, genomes, fitnesses):
        """Report the fitness of genomes previously returned by :meth:`ask`."""
        raise NotImplementedError

    # Helpers -------------------------------------------------------------------------
    def _score(self, fitness):
        """Fitness as a value to maximize."""
        return fitness if self.maximize else -fitness

    def _decode(self, u):
        """Normalized point in [0, 1]^d -> integer genome within bounds."""
        x = self.low + np.clip(u, 0.0, 1.0) * (self.high - self.low)
        return [int(v) for v in np.clip(np.rint(x), self.low, self.high)]

    def _encode(self, genome):
        """Integer genome -> normalized point in [0, 1]^d."""
        span = np.where(self.high > self.low, self.high - self.low, 1.0)
        return (np.asarray(genome, dtype=float) - self.low) / span

    def _initial_points(self, n):
        """n normalized points: the initial genomes first, then uniform random ones."""
        seeds = [self._encode(g) for g in self.initial_genomes[:n]]
        rand = self.rng.random((n - len(seeds), self.dim))
        return np.vstack(seeds + [rand]) if seeds else rand
