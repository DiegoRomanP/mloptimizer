"""Built-in ask/tell algorithms: random search, DE, CMA-ES, PSO, steady-state GA, (μ+λ) and islands."""
import numpy as np
from deap import base, cma

from .base import SearchAlgorithm


class RandomSearch(SearchAlgorithm):
    """Uniform random sampling of the search space (baseline)."""

    supports_async = True

    def ask(self, n):
        if not hasattr(self, "_asked"):
            self._asked = True
            return [self._decode(u) for u in self._initial_points(n)]
        return [self._decode(u) for u in self.rng.random((n, self.dim))]

    def tell(self, genomes, fitnesses):
        pass


class DifferentialEvolution(SearchAlgorithm):
    """
    Differential Evolution, rand/1/bin, in the normalized space [0, 1]^d.

    Parameters
    ----------
    F : float, default=0.7
        Differential weight.
    CR : float, default=0.9
        Crossover probability.
    """

    def __init__(self, F=0.7, CR=0.9):
        self.F = F
        self.CR = CR

    def ask(self, n):
        if not hasattr(self, "pop"):
            self._trials = self._initial_points(n)
            return [self._decode(u) for u in self._trials]
        size = len(self.pop)
        trials = np.empty((n, self.dim))
        for k in range(n):
            i = k % size
            others = [j for j in range(size) if j != i]
            r1, r2, r3 = self.rng.choice(others, 3, replace=len(others) < 3)
            mutant = self.pop[r1] + self.F * (self.pop[r2] - self.pop[r3])
            cross = self.rng.random(self.dim) < self.CR
            cross[self.rng.integers(self.dim)] = True  # al menos un gen del mutante
            trials[k] = np.clip(np.where(cross, mutant, self.pop[i]), 0.0, 1.0)
        self._trials = trials
        return [self._decode(u) for u in trials]

    def tell(self, genomes, fitnesses):
        scores = np.array([self._score(f) for f in fitnesses], dtype=float)
        if not hasattr(self, "pop"):
            self.pop, self.fit = self._trials.copy(), scores
            return
        for k, s in enumerate(scores):
            i = k % len(self.pop)
            if s >= self.fit[i]:  # selección uno a uno: el trial reemplaza a su objetivo
                self.pop[i], self.fit[i] = self._trials[k], s


class NativeDE(DifferentialEvolution):
    """
    Differential Evolution rand/1/bin whose trial generation runs in C++ with OpenMP
    (``mloptimizer._native.de_next``). Same scheme and selection as ``"de"``; its
    counter-based RNG gives the same trials for any ``n_threads``. Without the compiled
    extension it uses the bit-identical Python version.

    Parameters
    ----------
    F, CR : float
        As in :class:`DifferentialEvolution`.
    n_threads : int, default=0
        OpenMP threads for the trial generation (0 = OpenMP default).
    """

    def __init__(self, F=0.7, CR=0.9, n_threads=0):
        super().__init__(F, CR)
        self.n_threads = n_threads

    def setup(self, *args, **kwargs):
        super().setup(*args, **kwargs)
        self._seed = int(self.rng.integers(2 ** 63))
        self._gen = 0
        return self

    def ask(self, n):
        from mloptimizer import _native
        if not hasattr(self, "pop"):
            return super().ask(n)
        self._gen += 1
        self._trials = _native.de_next(self.pop, self.F, self.CR, n, self._seed, self._gen, self.n_threads)
        return [self._decode(u) for u in self._trials]


class _Fitness(base.Fitness):
    weights = (1.0,)


class _CMAIndividual(list):
    def __init__(self, values, score):
        super().__init__(values)
        self.fitness = _Fitness((score,))


class CMAES(SearchAlgorithm):
    """
    CMA-ES (DEAP's strategy update) in the normalized space [0, 1]^d.

    Sampling uses the algorithm's local RNG instead of DEAP's global ``numpy.random``.
    The first initial genome, if any, is used as the starting centroid.

    Parameters
    ----------
    sigma : float, default=0.3
        Initial step size in the normalized space.
    """

    def __init__(self, sigma=0.3):
        self.sigma = sigma

    def ask(self, n):
        if not hasattr(self, "strategy"):
            centroid = self._encode(self.initial_genomes[0]) if self.initial_genomes else np.full(self.dim, 0.5)
            self.strategy = cma.Strategy(centroid=list(centroid), sigma=self.sigma, lambda_=n)
        s = self.strategy
        z = self.rng.standard_normal((n, self.dim))
        self._samples = s.centroid + s.sigma * z @ s.BD.T
        return [self._decode(x) for x in self._samples]

    def tell(self, genomes, fitnesses):
        # La estrategia se actualiza con las muestras sin recortar (el recorte solo afecta al decode)
        pop = [_CMAIndividual(x, self._score(f)) for x, f in zip(self._samples, fitnesses)]
        self.strategy.update(pop)


class ParticleSwarm(SearchAlgorithm):
    """
    Global-best Particle Swarm Optimization in the normalized space [0, 1]^d.

    Parameters
    ----------
    w : float, default=0.7
        Inertia weight.
    c1, c2 : float, default=1.5
        Cognitive and social coefficients.
    """

    def __init__(self, w=0.7, c1=1.5, c2=1.5):
        self.w, self.c1, self.c2 = w, c1, c2

    def ask(self, n):
        if not hasattr(self, "x"):
            self.x = self._initial_points(n)
            self.v = np.zeros_like(self.x)
        return [self._decode(u) for u in self.x]

    def tell(self, genomes, fitnesses):
        scores = np.array([self._score(f) for f in fitnesses], dtype=float)
        if not hasattr(self, "pbest"):
            self.pbest, self.pbest_fit = self.x.copy(), scores
        better = scores > self.pbest_fit
        self.pbest[better], self.pbest_fit[better] = self.x[better], scores[better]
        gbest = self.pbest[np.argmax(self.pbest_fit)]
        r1, r2 = self.rng.random(self.x.shape), self.rng.random(self.x.shape)
        self.v = self.w * self.v + self.c1 * r1 * (self.pbest - self.x) + self.c2 * r2 * (gbest - self.x)
        self.x = np.clip(self.x + self.v, 0.0, 1.0)


class SteadyStateGA(SearchAlgorithm):
    """
    Steady-state genetic algorithm: each new result replaces the worst individual.

    It accepts results one at a time and in any order, so it supports asynchronous
    evaluation (``async_eval=True``): a new child is generated as soon as any worker
    finishes, with no generation barrier.

    Parameters
    ----------
    tournsize : int, default=3
        Tournament size for parent selection.
    cxpb : float, default=0.5
        Probability of two-point crossover.
    indpb : float, default=0.2
        Per-gene mutation probability.
    sigma : float, default=0.3
        Gaussian mutation standard deviation as a fraction of each gene's range.
    """

    supports_async = True

    def __init__(self, tournsize=3, cxpb=0.5, indpb=0.2, sigma=0.3):
        self.tournsize, self.cxpb, self.indpb, self.sigma = tournsize, cxpb, indpb, sigma

    def setup(self, *args, **kwargs):
        super().setup(*args, **kwargs)
        self.pop, self.fit = [], []
        self._pending_random = [self._decode(u) for u in self._initial_points(self.population_size)]
        return self

    def ask(self, n):
        out = []
        for _ in range(n):
            # Hasta tener una población evaluada se muestrea al azar (más las semillas)
            if self._pending_random:
                out.append(self._pending_random.pop(0))
            elif len(self.pop) < 2:
                out.append(self._decode(self.rng.random(self.dim)))
            else:
                out.append(self._child())
        return out

    def _tournament(self):
        idx = self.rng.choice(len(self.pop), min(self.tournsize, len(self.pop)), replace=False)
        return self.pop[max(idx, key=lambda i: self.fit[i])]

    def _child(self):
        a, b = list(self._tournament()), list(self._tournament())
        if self.dim > 1 and self.rng.random() < self.cxpb:
            i, j = sorted(self.rng.choice(self.dim + 1, 2, replace=False))
            a[i:j] = b[i:j]
        span = self.high - self.low
        for g in range(self.dim):
            if span[g] > 0 and self.rng.random() < self.indpb:
                delta = int(round(self.rng.normal(0, self.sigma * span[g]))) or int(self.rng.choice([-1, 1]))
                a[g] = int(min(self.high[g], max(self.low[g], a[g] + delta)))
        return a

    def tell(self, genomes, fitnesses):
        for g, f in zip(genomes, fitnesses):
            s = self._score(f)
            if len(self.pop) < self.population_size:
                self.pop.append(list(g))
                self.fit.append(s)
            else:
                worst = int(np.argmin(self.fit))
                if s > self.fit[worst]:
                    self.pop[worst], self.fit[worst] = list(g), s


class MuPlusLambda(SteadyStateGA):
    """
    Generational (μ+λ) or (μ,λ) evolution strategy with the steady-state GA operators.

    Each generation creates λ children (the number of genomes asked) from the μ parents
    (``population_size``). With ``comma=False`` the next μ parents are the best of parents
    and children; with ``comma=True`` only the children compete (needs λ >= μ).

    Parameters
    ----------
    comma : bool, default=False
        Use (μ,λ) instead of (μ+λ) selection.
    tournsize, cxpb, indpb, sigma
        As in :class:`SteadyStateGA`.
    """

    supports_async = False

    def __init__(self, comma=False, tournsize=3, cxpb=0.5, indpb=0.2, sigma=0.3):
        super().__init__(tournsize, cxpb, indpb, sigma)
        self.comma = comma

    def ask(self, n):
        if not self.pop:
            return [self._decode(u) for u in self._initial_points(n)]
        return [self._child() for _ in range(n)]

    def tell(self, genomes, fitnesses):
        children = [(list(g), self._score(f)) for g, f in zip(genomes, fitnesses)]
        pool = children if (self.comma and self.pop) else list(zip(self.pop, self.fit)) + children
        pool.sort(key=lambda gf: gf[1], reverse=True)
        best = pool[:self.population_size]
        self.pop, self.fit = [g for g, _ in best], [f for _, f in best]


class IslandModel(SearchAlgorithm):
    """
    Island model: independent (μ+λ) subpopulations with ring migration.

    The genomes asked each generation are split evenly among the islands. Every
    ``migration_interval`` generations, the best ``n_migrants`` of each island replace
    the worst of the next one (ring topology). Islands keep diversity longer than a
    single population and are the basis for distributed (multi-node) runs.

    Parameters
    ----------
    n_islands : int, default=4
    migration_interval : int, default=3
        Generations between migrations.
    n_migrants : int, default=1
    island_params : dict, optional
        Keyword arguments for each :class:`MuPlusLambda` island.
    """

    def __init__(self, n_islands=4, migration_interval=3, n_migrants=1, island_params=None):
        self.n_islands, self.migration_interval, self.n_migrants = n_islands, migration_interval, n_migrants
        self.island_params = dict(island_params or {})

    def setup(self, bounds, maximize=True, seed=None, population_size=20, initial_genomes=None):
        super().setup(bounds, maximize, seed, population_size, initial_genomes)
        if population_size < self.n_islands:
            raise ValueError(f"population_size ({population_size}) must be >= n_islands ({self.n_islands})")
        sizes = np.diff(np.linspace(0, population_size, self.n_islands + 1).astype(int))
        seeds = self.rng.integers(2 ** 32, size=self.n_islands)
        genomes = self.initial_genomes
        self.islands = [MuPlusLambda(**self.island_params).setup(
            bounds, maximize, int(s), int(size), genomes[k::self.n_islands])
            for k, (s, size) in enumerate(zip(seeds, sizes))]
        self.generation = 0
        return self

    def _split(self, n):
        return np.diff(np.linspace(0, n, self.n_islands + 1).astype(int))

    def ask(self, n):
        return [g for isl, k in zip(self.islands, self._split(n)) for g in isl.ask(int(k))]

    def tell(self, genomes, fitnesses):
        start = 0
        for isl, k in zip(self.islands, self._split(len(genomes))):
            isl.tell(genomes[start:start + k], fitnesses[start:start + k])
            start += k
        self.generation += 1
        if self.generation % self.migration_interval == 0:
            self._migrate()

    def _migrate(self):
        # Se copian todos los emigrantes antes de insertar para que la migración sea simultánea
        emigrants = [sorted(zip(isl.fit, isl.pop), key=lambda fg: fg[0], reverse=True)[:self.n_migrants]
                     for isl in self.islands]
        for k, isl in enumerate(self.islands):
            for f, g in emigrants[k - 1]:  # anillo: la isla k recibe de la k-1
                worst = int(np.argmin(isl.fit))
                if f > isl.fit[worst] and list(g) not in isl.pop:
                    isl.pop[worst], isl.fit[worst] = list(g), f


class NativeGA(SearchAlgorithm):
    """
    Generational GA whose variation step runs in C++ with OpenMP (``mloptimizer._native``).

    Same scheme as ``"ga"`` (elitism, tournament, two-point crossover, Gaussian integer
    mutation), but each generation is produced by one call to ``_native.ga_next`` over the
    whole population. Its counter-based RNG gives the same population for any
    ``n_threads``. Without the compiled extension it uses the bit-identical Python version.

    Parameters
    ----------
    n_elites : int, default=2
    tournsize, cxpb, mutpb, indpb, sigma
        Selection and variation parameters, as in the original GA.
    n_threads : int, default=0
        OpenMP threads for the variation step (0 = OpenMP default).
    """

    def __init__(self, n_elites=2, tournsize=3, cxpb=0.5, mutpb=0.8, indpb=0.2, sigma=0.3, n_threads=0):
        self.n_elites, self.tournsize, self.cxpb, self.mutpb = n_elites, tournsize, cxpb, mutpb
        self.indpb, self.sigma, self.n_threads = indpb, sigma, n_threads

    def setup(self, *args, **kwargs):
        super().setup(*args, **kwargs)
        self._seed = int(self.rng.integers(2 ** 63))
        self._gen = 0
        self.pop = None
        return self

    def ask(self, n):
        from mloptimizer import _native
        if self.pop is None:
            return [self._decode(u) for u in self._initial_points(n)]
        self._gen += 1
        nxt = _native.ga_next(self.pop, self.fit, self.low.astype(np.int32), self.high.astype(np.int32),
                              min(self.n_elites, len(self.pop)), self.tournsize, self.cxpb, self.mutpb,
                              self.indpb, self.sigma, self._seed, self._gen, self.n_threads)
        if n != len(nxt):
            raise ValueError(f"NativeGA is generational: ask({n}) must match the population size {len(nxt)}")
        return nxt.tolist()

    def tell(self, genomes, fitnesses):
        self.pop = np.asarray(genomes, dtype=np.int32).reshape(len(genomes), self.dim)
        self.fit = np.array([self._score(f) for f in fitnesses], dtype=float)


class _Fitness2(base.Fitness):
    weights = (1.0, -1.0)  # puntuación a maximizar, coste a minimizar


class _Ind2(list):
    def __init__(self, genome, score, cost):
        super().__init__(genome)
        self.fitness = _Fitness2((score, cost))


class NSGA2(SteadyStateGA):
    """
    NSGA-II for two objectives: the fitness (maximized as usual) and a ``cost`` of the
    genome (minimized), e.g. a proxy of training time or model size.

    Survivors are chosen from parents + children by non-dominated sorting and crowding
    distance (DEAP's ``selNSGA2``); parents by binary tournament on (front, crowding).
    The runner's logbook and hall of fame still use the fitness alone; the trade-off is
    in :meth:`pareto_front`.

    Parameters
    ----------
    cost : callable
        ``cost(genome) -> float`` on the integer genome (genes in the order of the
        evolvable hyperparameters), to minimize.
    tournsize, cxpb, indpb, sigma
        Variation operators, as in :class:`SteadyStateGA` (``tournsize`` is not used).
    """

    supports_async = False

    def __init__(self, cost=None, tournsize=2, cxpb=0.9, indpb=0.2, sigma=0.3):
        if not callable(cost):
            raise ValueError("NSGA2 needs cost=callable(genome) -> float, the objective to minimize")
        super().__init__(tournsize, cxpb, indpb, sigma)
        self.cost = cost

    def ask(self, n):
        if not self.pop:
            return [self._decode(u) for u in self._initial_points(n)]
        return [self._child() for _ in range(n)]

    def _tournament(self):
        # Binario: gana el de mejor frente; en empate, el de mayor distancia de crowding
        i, j = self.rng.choice(len(self.pop), 2, replace=len(self.pop) < 2)
        key = lambda k: (-self._front[k], self._crowd[k])  # noqa: E731
        return self.pop[i if key(i) >= key(j) else j]

    def tell(self, genomes, fitnesses):
        from deap import tools
        pool = [_Ind2(g, self._score(f), float(self.cost(list(g)))) for g, f in zip(genomes, fitnesses)]
        pool += [_Ind2(g, s, c) for g, s, c in zip(self.pop, self.fit, getattr(self, "_cost", []))]
        survivors = tools.selNSGA2(pool, min(self.population_size, len(pool)))
        front_of = {id(ind): r for r, front in enumerate(tools.sortNondominated(survivors, len(survivors)))
                    for ind in front}
        self.pop = [list(ind) for ind in survivors]
        self.fit = [ind.fitness.values[0] for ind in survivors]
        self._cost = [ind.fitness.values[1] for ind in survivors]
        self._front = [front_of[id(ind)] for ind in survivors]
        self._crowd = [getattr(ind.fitness, "crowding_dist", 0.0) for ind in survivors]

    def pareto_front(self):
        """Non-dominated genomes of the current population as ``(genome, fitness, cost)``."""
        sign = 1 if self.maximize else -1
        return sorted(((g, sign * s, c) for g, s, c, r in zip(self.pop, self.fit, self._cost, self._front) if r == 0),
                      key=lambda t: t[2])
