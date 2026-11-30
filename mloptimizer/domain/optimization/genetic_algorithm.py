import logging
import random
import os
import copy
from concurrent.futures import FIRST_COMPLETED, wait

import joblib
import numpy as np
import pandas as pd
from sklearn.base import is_classifier
from deap import base, tools, algorithms
from deap.algorithms import eaSimple, varAnd

from mloptimizer.domain.hyperspace import HyperparameterSpace

logger = logging.getLogger(__name__)
from matplotlib import pyplot as plt
from mloptimizer.application.reporting.plots import plotly_search_space, plotly_logbook, plot_logbook
from mloptimizer.infrastructure.tracking import Tracker
from mloptimizer.infrastructure.execution import EvaluationEngine
from mloptimizer.domain.evaluation import Evaluator
from mloptimizer.domain.population import IndividualUtils

def mutGaussianInt(individual, low, up, indpb, sigma=0.3):
    """
    Gaussian mutation for integer-encoded individuals with bounds.

    Unlike mutUniformInt (which does random replacement), this mutation
    makes perturbations around the current value. Uses Gaussian distribution
    so small changes are more likely but large jumps are still possible.

    Parameters
    ----------
    individual : list
        The individual to mutate
    low : list
        Lower bounds for each gene
    up : list
        Upper bounds for each gene
    indpb : float
        Probability of mutating each gene
    sigma : float
        Standard deviation as fraction of range (default 0.3 = 30% of range)

    Returns
    -------
    tuple
        A tuple containing the mutated individual
    """
    for i, (xl, xu) in enumerate(zip(low, up)):
        if random.random() < indpb:
            range_size = xu - xl
            if range_size <= 0:
                continue
            # Gaussian perturbation: small changes more likely, large still possible
            delta = int(round(random.gauss(0, sigma * range_size)))
            # Ensure at least some change when mutation occurs
            if delta == 0:
                delta = random.choice([-1, 1])
            new_val = individual[i] + delta
            # Clamp to bounds
            individual[i] = max(xl, min(xu, new_val))
    return individual,

# Clases de módulo en lugar de deap.creator: creator es estado global (dos GA con distinto
# sentido de optimización en el mismo proceso se pisaban) y sus clases dinámicas no se pueden
# deserializar en un proceso que no las haya creado.
class FitnessMax(base.Fitness):
    weights = (1.0,)


class FitnessMin(base.Fitness):
    weights = (-1.0,)


class IndividualMax(list):
    def __init__(self, iterable=()):
        super().__init__(iterable)
        self.fitness = FitnessMax()


class IndividualMin(list):
    def __init__(self, iterable=()):
        super().__init__(iterable)
        self.fitness = FitnessMin()


class GeneticAlgorithm:
    def __init__(self, hyperparam_space: HyperparameterSpace = None, tracker: Tracker = None,
                 seed=None, evaluator: Evaluator=None, use_parallel=False, maximize=True,
                 estimator_class=None, n_jobs=None, parallel_granularity="auto",
                 fidelity=None, promote_ratio=1 / 3, surrogate=False):
        """
        Class to run the genetic algorithm (combined functionality from DeapOptimizer and GeneticAlgorithmRunner)

        Parameters
        ----------
        hyperparam_space : HyperparameterSpace
            Hyperparameter space for optimization
        tracker : Tracker
            Tracker for logging and checkpointing
        seed : int
            Seed for random operations
        evaluator : Evaluator
            Function to evaluate an individual
        use_parallel : bool
            Flag for parallel processing
        maximize : bool
            Whether to maximize or minimize the objective function
        estimator_class : class
            The estimator class being optimized (used for default individual seeding)
        n_jobs : int, optional
            Number of worker processes for evaluation (joblib conventions). None means
            all CPUs if use_parallel else sequential.
        parallel_granularity : {"auto", "fold", "individual"}
            Parallel task unit, see :class:`~mloptimizer.infrastructure.execution.EvaluationEngine`.
        fidelity : float in (0, 1), optional
            Multi-fidelity screening (one successive-halving rung per generation): new genomes
            are first evaluated on this fraction of the rows, and only the best
            ``promote_ratio`` of them are evaluated on the full data. The rest get their
            low-fidelity score, capped so it never beats a promoted genome.
        promote_ratio : float in (0, 1], default=1/3
            Fraction of each generation's new genomes promoted to full fidelity.
        surrogate : bool, default=False
            Surrogate-assisted screening: instead of a data subsample, new genomes are
            ranked by a kNN regressor (``mloptimizer._native.knn_predict``) fitted on every
            genome evaluated so far. Only the top ``promote_ratio`` plus a random 10% are
            really evaluated. Generations with fewer known genomes than new ones are
            evaluated in full. Not compatible with ``fidelity``.
        """
        self.hyperparam_space = hyperparam_space
        self.tracker = tracker
        self.evaluator = evaluator
        self.use_parallel = use_parallel
        self.maximize = maximize
        self.seed = seed
        self.estimator_class = estimator_class
        random.seed(seed)
        np.random.seed(seed)
        self.populations = []
        # Una sola instancia: crear una por individuo era costoso (y re-sembraba el RNG)
        self.individual_utils = IndividualUtils(hyperparam_space=self.hyperparam_space, mlopt_seed=self.seed)
        self._df_rows = []
        self._df_pops_done = 0

        # Toolbox setup (from DeapOptimizer)
        self.toolbox = base.Toolbox()
        # Caché de fitness: tuple(genoma) -> fitness. La evaluación es determinista (random_state=seed),
        # así que un genoma repetido no se vuelve a entrenar.
        self.eval_dict = {}
        self.logbook = None
        self.stats = None
        self.setup()
        if n_jobs is None:
            n_jobs = -1 if use_parallel else 1
        self.engine = EvaluationEngine(self.evaluator, n_jobs=n_jobs, granularity=parallel_granularity)
        self.low_engine = None
        self.surrogate = surrogate
        self.promote_ratio = promote_ratio
        self._archive = {}  # genoma -> fitness de evaluaciones reales (datos del surrogate)
        if surrogate and fidelity is not None:
            raise ValueError("surrogate=True and fidelity cannot be combined")
        if surrogate and not 0 < promote_ratio <= 1:
            raise ValueError(f"promote_ratio must be in (0, 1], got {promote_ratio!r}")
        if fidelity is not None:
            if not 0 < fidelity < 1 or not 0 < promote_ratio <= 1:
                raise ValueError(f"fidelity must be in (0, 1) and promote_ratio in (0, 1], "
                                 f"got {fidelity!r} and {promote_ratio!r}")
            self.low_engine = EvaluationEngine(self._subsampled_evaluator(fidelity), n_jobs=n_jobs,
                                               granularity=parallel_granularity)

        self.generations_run_ = 0
        self.stopped_early_ = False

    def _subsampled_evaluator(self, fidelity):
        """Copy of the evaluator on a fixed (stratified for classifiers) subsample of the rows."""
        from sklearn.model_selection import train_test_split
        ev = copy.copy(self.evaluator)
        idx = np.arange(len(ev.labels))
        stratify = ev.labels if is_classifier(ev.estimator_class) else None
        idx, _ = train_test_split(idx, train_size=fidelity, stratify=stratify, random_state=self.seed)
        ev.features, ev.labels = ev.features[idx], ev.labels[idx]
        ev.tracker = None  # solo se registran las evaluaciones con fidelidad completa
        return ev

    def setup(self):
        """
        Set up DEAP's toolbox and statistics (from DeapOptimizer)
        """
        self.stats = tools.Statistics(lambda ind: ind.fitness.values)
        self.stats.register("avg", np.mean)
        self.stats.register("min", np.min)
        self.stats.register("max", np.max)
        self.stats.register("med", np.median)

        self.Individual = IndividualMax if self.maximize else IndividualMin

        if self.use_parallel:
            try:
                from joblib import Parallel, delayed

                def joblib_map(func, iterable):
                    """
                    Wrapper to make joblib.Parallel compatible with DEAP's toolbox.map.
                    Uses loky backend which can handle closures and complex objects.

                    Parameters
                    ----------
                    func : callable
                        Function to apply to each item
                    iterable : iterable
                        Items to process

                    Returns
                    -------
                    list
                        Results from applying func to each item
                    """
                    # Use loky backend for better pickling support (can handle closures)
                    # n_jobs=-1 uses all available CPU cores
                    # verbose=0 suppresses joblib progress messages
                    return Parallel(n_jobs=-1, backend='loky', verbose=0)(
                        delayed(func)(item) for item in iterable
                    )

                self.toolbox.register("map", joblib_map)
                if self.tracker:
                    logger.debug("Parallelization enabled using joblib with loky backend")
            except ImportError:
                print("joblib not available, falling back to sequential execution")
                self.use_parallel = False

        self.toolbox.register("individual", self.individual_utils.init_individual, self.Individual)
        self.toolbox.register("population", tools.initRepeat, list, self.toolbox.individual)
        self.toolbox.register("evaluate", self.evaluator.evaluate_individual)
        self.toolbox.register("clone", copy.deepcopy)

    def simple_run(self, population_size: int, n_generations: int, cxpb: float = 0.5, mutation_prob: float = 0.5,
                   n_elites: int = 10, tournsize: int = 3, indpb: float = 0.05):
        """
        Run the genetic algorithm using DEAP's eaSimple method (from GeneticAlgorithmRunner)
        """
        hof, pop = self._pre_run(indpb=indpb, n_elites=n_elites, population_size=population_size, tournsize=tournsize)
        population, logbook = eaSimple(population=pop, toolbox=self.toolbox, cxpb=cxpb, mutpb=mutation_prob,
                                       ngen=n_generations, stats=self.stats, halloffame=hof, verbose=True)
        return population, logbook, hof

    def _pre_run(self, indpb: float = 0.5, n_elites: int = 10, population_size: int = 10, tournsize: int = 4,
                  initial_params: list = None, include_default: bool = False):
        """
        Initialize the population and hall of fame (from GeneticAlgorithmRunner)

        Parameters
        ----------
        indpb : float
            Independent probability for each attribute to be mutated
        n_elites : int
            Number of elites in hall of fame
        population_size : int
            Size of the population
        tournsize : int
            Tournament size for selection
        initial_params : list of dict, optional
            List of hyperparameter dictionaries to seed the population with
        include_default : bool, optional
            If True, include an individual representing sklearn defaults
        """
        # Sembrar al inicio de cada ejecución: con la misma semilla, cada run es reproducible
        # aunque otro GA haya consumido el RNG global entre la construcción y la ejecución.
        # shortcut: los operadores de DEAP usan el RNG global; pasar a un RNG local requiere operadores propios (Fase 3/4).
        random.seed(self.seed)
        np.random.seed(self.seed)

        # Create initial individuals from user-provided params and/or defaults
        seed_individuals = self._seed_individuals(initial_params, include_default)

        # Create remaining random individuals
        n_random = max(0, population_size - len(seed_individuals))
        pop = self.toolbox.population(n=n_random)

        # Combine seeded and random individuals
        pop = seed_individuals + pop

        hof = tools.HallOfFame(n_elites)
        self.toolbox.register("mate", tools.cxTwoPoint)
        # Use Gaussian mutation (small perturbations) instead of Uniform (random replacement)
        # This allows fine-tuning good solutions while still enabling exploration
        self.toolbox.register("mutate", mutGaussianInt,
                              low=[x.min_value for x in self.hyperparam_space.evolvable_hyperparams.values()],
                              up=[x.max_value for x in self.hyperparam_space.evolvable_hyperparams.values()],
                              indpb=indpb)
        self.toolbox.register("select", tools.selTournament, tournsize=tournsize)
        hist = tools.History()
        self.toolbox.decorate("mate", hist.decorator)
        self.toolbox.decorate("mutate", hist.decorator)
        hist.update(pop)
        return hof, pop

    def _seed_individuals(self, initial_params=None, include_default=False):
        """Individuals that must be in the initial population (sklearn defaults and/or user params)."""
        seed_individuals = []
        if include_default and self.estimator_class is not None:
            seed_individuals.append(self.individual_utils.get_default_individual(
                self.estimator_class, pcls=self.Individual))
        for params in initial_params or []:
            seed_individuals.append(self.individual_utils.params_to_individual(params, pcls=self.Individual))
        return seed_individuals

    def _best_of(self, population):
        fits = [ind.fitness.values[0] for ind in population]
        return max(fits) if self.maximize else min(fits)

    def _is_improvement(self, value, best, min_delta):
        # Respeta la dirección: los regresores minimizan
        if best is None:
            return True
        return value > best + min_delta if self.maximize else value < best - min_delta

    def _log_early_stop(self, gen, ngen, best_fitness, no_improve, patience):
        logger.info("=" * 70)
        logger.info(f"⚠️  Early Stopping Triggered")
        logger.info(f"  Generation: {gen}/{ngen}")
        logger.info(f"  Best fitness: {best_fitness:.6f}")
        logger.info(f"  No improvement for {no_improve} generations (patience={patience})")
        logger.info(f"  Stopping optimization early to avoid wasted evaluations")
        logger.info("=" * 70)

    def ask_tell_run(self, algorithm, population_size: int, n_generations: int, n_elites: int = 10,
                     early_stopping: bool = False, patience: int = 10, min_delta: float = 0.01,
                     initial_params: list = None, include_default: bool = False, async_eval: bool = False):
        """
        Run an ask/tell :class:`~mloptimizer.domain.optimization.algorithms.SearchAlgorithm`.

        Each generation asks the algorithm for ``population_size`` genomes, evaluates them
        (fitness cache + parallel engine) and tells it the results. With ``async_eval=True``
        (only for algorithms with ``supports_async``) there is no generation barrier: a new
        genome is requested as soon as any evaluation finishes, and each block of
        ``population_size`` results is recorded as one "generation" in the logbook.
        The total budget is ``population_size * (n_generations + 1)`` genomes in both modes.

        Returns
        -------
        population, logbook, halloffame
            The last generation (or block of results), the logbook and the hall of fame.
        """
        if async_eval and (self.low_engine is not None or self.surrogate):
            raise ValueError("fidelity and surrogate need generation batches; they cannot be used with async_eval=True")
        if async_eval and not algorithm.supports_async:
            raise ValueError(f"async_eval=True requires an algorithm with supports_async=True "
                             f"(e.g. 'steady_state'), got {type(algorithm).__name__}")
        random.seed(self.seed)
        np.random.seed(self.seed)
        self.algorithm_ = algorithm  # instancia usada (estado final, estadísticas como las de MPI)
        bounds = [(hp.min_value, hp.max_value) for hp in self.hyperparam_space.evolvable_hyperparams.values()]
        algorithm.setup(bounds, maximize=self.maximize, seed=self.seed, population_size=population_size,
                        initial_genomes=[list(i) for i in self._seed_individuals(initial_params, include_default)])

        hof = tools.HallOfFame(n_elites)
        logbook = tools.Logbook()
        logbook.header = ['gen', 'nevals'] + self.stats.fields
        state = {"best": None, "no_improve": 0, "last": []}

        def record(gen, population, nevals):
            """Register one generation; return True if early stopping triggers."""
            hof.update(population)
            rec = self.stats.compile(population)
            logbook.record(gen=gen, nevals=nevals, **rec)
            self.tracker.log_generation_metrics(gen, rec)
            self.populations.append([[ind, ind.fitness] for ind in population])
            if not self.tracker.disable_file_output:
                self.tracker.write_population_file(self.population_2_df())
            self.tracker.write_logbook_file(logbook)
            state["last"] = population
            value = self._best_of(population)
            if self._is_improvement(value, state["best"], min_delta):
                state.update(best=value, no_improve=0)
            else:
                state["no_improve"] += 1
            if early_stopping and gen > 0 and state["no_improve"] >= patience:
                self._log_early_stop(gen, n_generations, state["best"], state["no_improve"], patience)
                self.stopped_early_ = True
                self.generations_run_ = gen
                return True
            return False

        try:
            if async_eval:
                self._async_loop(algorithm, population_size, n_generations, record)
            else:
                for gen in range(n_generations + 1):
                    self.tracker.start_progress_file(gen)
                    population = [self.Individual(g) for g in algorithm.ask(population_size)]
                    nevals = self._evaluate_invalid(population, self.toolbox, gen, n_generations)
                    algorithm.tell([list(ind) for ind in population], [ind.fitness.values[0] for ind in population])
                    if record(gen, population, nevals):
                        break
        finally:
            self.engine.close()
            if self.low_engine is not None:
                self.low_engine.close()

        if not self.stopped_early_:
            self.generations_run_ = n_generations
        self.logbook = logbook
        self._log_and_visualize_results(logbook)
        return state["last"], logbook, hof

    def _async_loop(self, algorithm, population_size, n_generations, record):
        """Steady-state evaluation: keep every worker busy, no generation barrier."""
        budget = population_size * (n_generations + 1)
        capacity = self.engine.n_workers
        pending = {}  # id(ind) -> (ind, futures)
        chunk, chunk_nevals, gen, launched, stop = [], 0, 0, 0, False

        def finish(ind, fit, new_eval):
            nonlocal chunk, chunk_nevals, gen, stop
            ind.fitness.values = fit
            algorithm.tell([list(ind)], [fit[0]])
            chunk.append(ind)
            chunk_nevals += new_eval
            self.tracker.append_progress_file(gen, n_generations, len(chunk), population_size,
                                              self.individual_utils.individual2dict(ind), fit)
            if len(chunk) == population_size:
                stop = record(gen, chunk, chunk_nevals)
                chunk, chunk_nevals, gen = [], 0, gen + 1
                if not stop and gen <= n_generations:
                    self.tracker.start_progress_file(gen)

        self.tracker.start_progress_file(0)
        try:
            while not stop and (launched < budget or pending):
                while not stop and launched < budget and len(pending) < capacity:
                    ind = self.Individual(algorithm.ask(1)[0])
                    launched += 1
                    if tuple(ind) in self.eval_dict:
                        finish(ind, self.eval_dict[tuple(ind)], 0)
                    else:
                        pending[id(ind)] = (ind, self.engine.submit(ind))
                if not pending:
                    continue
                wait([f for _, futures in pending.values() for f in futures], return_when=FIRST_COMPLETED)
                for key, (ind, futures) in list(pending.items()):
                    if all(f.done() for f in futures):
                        del pending[key]
                        fit = self.engine.collect(ind, futures)
                        self.eval_dict[tuple(ind)] = fit
                        finish(ind, fit, 1)
                        if stop:
                            break
        finally:
            for _, futures in pending.values():
                for f in futures:
                    f.cancel()
        if chunk and not stop:
            record(gen, chunk, chunk_nevals)

    def _log_and_visualize_results(self, logbook):
        """
        Log and visualize the results of the genetic algorithm.
        """
        # Skip visualization if file output is disabled
        if self.tracker.disable_file_output:
            return

        hyperparam_names = list(self.hyperparam_space.evolvable_hyperparams.keys())
        hyperparam_names.append("fitness")
        population_df = self.population_2_df()
        df = population_df[hyperparam_names]
        # Use lower resolution (40) for smaller HTML files (~500KB vs 4MB)
        g = plotly_search_space(df, kde_resolution=40, max_scatter_points=500)
        g.write_html(os.path.join(self.tracker.graphics_path, "search_space.html"),
                     full_html=False, include_plotlyjs='cdn', include_mathjax=False)
        plt.close()

        g2 = plotly_logbook(logbook, population_df)
        g2.write_html(os.path.join(self.tracker.graphics_path, "logbook.html"),
                     full_html=False, include_plotlyjs='cdn', include_mathjax=False)
        plt.close()

        g3 = plot_logbook(logbook)
        g3.savefig(os.path.join(self.tracker.graphics_path, "logbook_s.png"))
        plt.close()

    def custom_run(self, population_size: int, n_generations: int, cxpb: float = 0.5, mutation_prob: float = 0.5,
                   n_elites: int = 10, tournsize: int = 3, indpb: float = 0.05, checkpoint: str = None,
                   early_stopping: bool = False, patience: int = 10, min_delta: float = 0.01,
                   initial_params: list = None, include_default: bool = False):
        """
        Run the genetic algorithm with tracking of each generation (from GeneticAlgorithmRunner)

        Parameters
        ----------
        population_size : int
            Size of the population
        n_generations : int
            Number of generations to run
        cxpb : float
            Crossover probability
        mutation_prob : float
            Mutation probability
        n_elites : int
            Number of elites in hall of fame
        tournsize : int
            Tournament size for selection
        indpb : float
            Independent probability for each attribute to be mutated
        checkpoint : str
            Path to checkpoint file
        early_stopping : bool
            Whether to use early stopping
        patience : int
            Number of generations without improvement before stopping
        min_delta : float
            Minimum improvement to consider as progress
        initial_params : list of dict, optional
            List of hyperparameter dictionaries to seed the population with
        include_default : bool, optional
            If True, include an individual representing sklearn defaults
        """
        hof, pop = self._pre_run(indpb=indpb, n_elites=n_elites, population_size=population_size, tournsize=tournsize,
                                  initial_params=initial_params, include_default=include_default)
        try:
            population, logbook, hof = self.custom_ea_simple(population=pop, toolbox=self.toolbox, cxpb=cxpb,
                                                             mutpb=mutation_prob, ngen=n_generations, halloffame=hof,
                                                             checkpoint_path=self.tracker.opt_run_checkpoint_path,
                                                             stats=self.stats, early_stopping=early_stopping,
                                                             patience=patience, min_delta=min_delta,
                                                             n_elites=n_elites)
        finally:
            self.engine.close()
            if self.low_engine is not None:
                self.low_engine.close()
        self.logbook = logbook
        self._log_and_visualize_results(logbook)

        return population, logbook, hof

    def custom_ea_simple(self, population: list, toolbox: base.Toolbox, cxpb: float = 0.5, mutpb: float = 0.5,
                         start_gen: int = 0, ngen: int = 4, checkpoint_path: str = None, stats: tools.Statistics = None,
                         halloffame: tools.HallOfFame = None, verbose: bool = True,
                         early_stopping: bool = False, patience: int = 10, min_delta: float = 0.01,
                         n_elites: int = 3):
        """
        Custom evolution algorithm with tracking, checkpointing, and proper elitism.

        Parameters
        ----------
        n_elites : int
            Number of elite individuals to preserve each generation. These individuals
            are copied directly to the next generation without modification.
        """
        logbook = tools.Logbook()
        logbook.header = ['gen', 'nevals'] + (stats.fields if stats else [])

        # Early stopping variables
        best_fitness = None
        no_improve = 0

        # Evaluate the initial population first (generation 0)
        self.tracker.start_progress_file(0)
        nevals = self._evaluate_invalid(population, toolbox, 0, ngen)

        halloffame.update(population)
        record = stats.compile(population) if stats else {}
        logbook.record(gen=0, nevals=nevals, **record)

        # Log generation 0 metrics to MLflow (Phase 1 improvement)
        if self.tracker:
            self.tracker.log_generation_metrics(0, record)

        self.populations.append([[ind, ind.fitness] for ind in population])

        for gen in range(max(1, start_gen), ngen + 1):
            self.tracker.start_progress_file(gen)

            # ELITISM: Preserve the best n_elites individuals
            elites = tools.selBest(population, n_elites)
            # Clone elites to avoid modifying them
            elites = [toolbox.clone(ind) for ind in elites]

            # Select parents for offspring (excluding elites spots)
            n_offspring = len(population) - n_elites
            offspring = toolbox.select(population, n_offspring)
            offspring = [toolbox.clone(ind) for ind in offspring]

            # Apply crossover and mutation to offspring
            offspring = varAnd(offspring, toolbox, cxpb, mutpb)

            # Combine elites with offspring
            population = elites + offspring

            # Evaluate individuals with invalid fitness
            nevals = self._evaluate_invalid(population, toolbox, gen, ngen)

            halloffame.update(population)
            record = stats.compile(population) if stats else {}
            logbook.record(gen=gen, nevals=nevals, **record)

            # Log generation metrics to MLflow (Phase 1 improvement)
            if self.tracker:
                self.tracker.log_generation_metrics(gen, record)

            self.populations.append([[ind, ind.fitness] for ind in population])

            if checkpoint_path and not self.tracker.disable_file_output:
                cp = dict(population=population, generation=gen, halloffame=halloffame, logbook=logbook,
                          rndstate=self.seed)
                cp_file = os.path.join(checkpoint_path, "cp_gen_{}.pkl".format(gen))
                joblib.dump(cp, cp_file)
            if not self.tracker.disable_file_output:
                self.tracker.write_population_file(self.population_2_df())
            self.tracker.write_logbook_file(logbook)
            self.tracker.log_clfs([], gen, [])

            # Early stopping logic
            gen_best_fitness = self._best_of(population)
            if self._is_improvement(gen_best_fitness, best_fitness, min_delta):
                best_fitness = gen_best_fitness
                no_improve = 0
            else:
                no_improve += 1

            if early_stopping and no_improve >= patience:
                self.generations_run_ = gen
                self._log_early_stop(gen, ngen, best_fitness, no_improve, patience)
                self.stopped_early_ = True
                break

        if not self.stopped_early_:
            self.generations_run_ = ngen

        return population, logbook, halloffame

    def _evaluate_invalid(self, population, toolbox, gen, ngen):
        """
        Evaluate the individuals without a valid fitness, reusing the fitness cache for
        genomes already seen. Each distinct new genome is evaluated once.

        Returns
        -------
        int
            Number of real evaluations (new genomes).
        """
        invalid_ind = [ind for ind in population if not ind.fitness.valid]
        pending = {}
        for ind in invalid_ind:
            key = tuple(ind)
            if key not in self.eval_dict:
                pending.setdefault(key, ind)
        if self.low_engine is None and not (self.surrogate and len(self._archive) >= len(pending)):
            fitnesses = self.engine.evaluate(pending.values())
            self._archive.update(zip(pending.keys(), (f[0] for f in fitnesses)))
        else:
            fitnesses = self._evaluate_multifidelity(list(pending.values()))
        self.eval_dict.update(zip(pending.keys(), fitnesses))

        for c, ind in enumerate(invalid_ind, start=1):
            fit = self.eval_dict[tuple(ind)]
            ind.fitness.values = fit
            self.tracker.append_progress_file(gen, ngen, c, len(invalid_ind),
                                              self.individual_utils.individual2dict(ind), fit)
        return len(pending)

    def _surrogate_scores(self, individuals):
        """kNN prediction of the fitness from the archive, in the normalized genome space."""
        from mloptimizer import _native
        bounds = np.array([(hp.min_value, hp.max_value)
                           for hp in self.hyperparam_space.evolvable_hyperparams.values()], dtype=float)
        span = np.where(bounds[:, 1] > bounds[:, 0], bounds[:, 1] - bounds[:, 0], 1.0)
        def norm(genomes):
            return (np.asarray(genomes, dtype=float).reshape(len(genomes), -1) - bounds[:, 0]) / span
        return list(_native.knn_predict(norm(list(self._archive)), np.fromiter(self._archive.values(), float),
                                        norm(individuals), k=5))

    def _evaluate_multifidelity(self, individuals):
        """Screen with the subsample or the surrogate, evaluate the top ``promote_ratio`` on the full data."""
        if not individuals:
            return []
        if self.low_engine is not None:
            low = [f[0] for f in self.low_engine.evaluate(individuals)]
        else:
            low = self._surrogate_scores(individuals)
        order = np.argsort(low, kind="stable")
        n_promote = max(1, int(np.ceil(len(individuals) * self.promote_ratio)))
        promoted = list(order[-n_promote:] if self.maximize else order[:n_promote])
        rest = sorted(set(range(len(individuals))) - set(promoted))
        if self.surrogate and rest:
            # Exploración: un 10% al azar para que el surrogate no se quede con su propio sesgo
            promoted += random.sample(rest, min(len(rest), int(np.ceil(0.1 * len(individuals)))))
        n_promote = len(promoted)
        full = dict(zip(promoted, self.engine.evaluate([individuals[i] for i in promoted])))
        self._archive.update((tuple(individuals[i]), f[0]) for i, f in full.items())
        # El rechazado conserva su orden relativo pero nunca supera al peor promovido
        bound = (min if self.maximize else max)(f[0] for f in full.values())
        clip = min if self.maximize else max
        self.n_full_evals_ = getattr(self, "n_full_evals_", 0) + n_promote
        return [full[i] if i in full else (clip(low[i], bound),) for i in range(len(individuals))]

    def population_2_df(self):
        """
        Convert the population to a pandas dataframe (from GeneticAlgorithmRunner)
        """
        # Incremental: las poblaciones registradas no cambian, solo se convierten las nuevas.
        # Antes se reconstruía toda la historia en cada generación (coste O(G^2)).
        if self._df_pops_done > len(self.populations):
            self._df_rows, self._df_pops_done = [], 0
        for n in range(self._df_pops_done, len(self.populations)):
            for ind, fit in self.populations[n]:
                row = self.individual_utils.individual2dict(ind)
                row['fitness'] = fit.values[0]
                row['population'] = n
                self._df_rows.append(row)
        self._df_pops_done = len(self.populations)
        return pd.DataFrame(self._df_rows)
