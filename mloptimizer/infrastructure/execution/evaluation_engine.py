"""Parallel evaluation of GA individuals.

Design:

- A dedicated loky process pool per optimization run. The evaluator (with X and y)
  and the CV splits are serialized **once** to a state file that each worker loads on
  its first task; each task only carries the file path, the genome and the fold index.
- Granularity ``fold``: one task per (individual, fold). With pop=20 and cv=5 that is
  100 tasks instead of 20, which balances 12 cores better and reduces the idle time
  at the generation barrier.
- Each worker limits its BLAS/OpenMP threads to ``cpu_count // n_workers`` to avoid
  oversubscription (12 processes x 12 XGBoost threads).
"""
import numbers
import os
from concurrent.futures import Future
import pickle
import shutil
import tempfile

import numpy as np
from joblib import cpu_count
try:
    import cloudpickle  # joblib >= 1.5 lo usa como dependencia externa
except ImportError:  # joblib antiguo lo trae incluido
    from joblib.externals import cloudpickle
from joblib.externals.loky.backend.context import get_context
from joblib.externals.loky.process_executor import ProcessPoolExecutor
from sklearn.base import clone, is_classifier

from mloptimizer.domain.evaluation.model_evaluation import score_metrics

GRANULARITIES = ("auto", "fold", "individual")
_THREAD_ENV_VARS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS")

# Estado del proceso worker, cargado una vez desde el archivo de estado de la ejecución.
# No se usa `initializer` de loky: con él los workers arrancan en serie (el padre espera a que
# cada hijo deserialice los argumentos, lo que implica importar sklearn/mloptimizer: ~0.6 s por worker).
_WORKER_STATE = {}


def _worker_state(state_path):
    if _WORKER_STATE.get("path") != state_path:
        with open(state_path, "rb") as f:
            evaluator, splits = pickle.load(f)
        _WORKER_STATE.update(path=state_path, evaluator=evaluator, splits=splits)
    return _WORKER_STATE


def _eval_individual_task(state_path, individual):
    return _worker_state(state_path)["evaluator"].evaluate_individual(individual)


def _eval_fold_task(state_path, individual, fold):
    # Mismo cálculo que make_crossval_eval para un solo fold
    state = _worker_state(state_path)
    ev = state["evaluator"]
    train_idx, test_idx = state["splits"][fold]
    model = clone(ev.individual_utils.get_clf(individual))
    model.fit(ev.features[train_idx], ev.labels[train_idx])
    preds = model.predict(ev.features[test_idx])
    return score_metrics(ev.labels[test_idx], preds, ev.metrics)


def resolve_n_jobs(n_jobs):
    """Translate an ``n_jobs`` value with joblib conventions into a number of workers."""
    if n_jobs is None:
        return 1
    if not isinstance(n_jobs, numbers.Integral) or n_jobs == 0:
        raise ValueError(f"n_jobs must be a non-zero integer or None, got {n_jobs!r}")
    if n_jobs < 0:
        return max(1, cpu_count() + 1 + n_jobs)
    return int(n_jobs)


def _has_deterministic_splits(cv):
    # Las particiones se calculan una vez en el padre; solo es equivalente al modo secuencial
    # (que llama cv.split en cada evaluación) si el splitter devuelve siempre las mismas.
    random_state = getattr(cv, "random_state", None)
    shuffles = getattr(cv, "shuffle", True)  # ShuffleSplit & co. no tienen 'shuffle': siempre barajan
    return isinstance(random_state, numbers.Integral) or not shuffles


class EvaluationEngine:
    """
    Evaluates lists of individuals, sequentially or with a process pool.

    Parameters
    ----------
    evaluator : Evaluator
        The evaluator holding the data, metrics and the evaluation function.
    n_jobs : int or None
        Number of worker processes (joblib conventions, -1 = all CPUs). None or 1 = sequential.
    granularity : {"auto", "fold", "individual"}
        Parallel task unit. "auto" uses "fold" when the evaluation function exposes a
        deterministic ``cv`` splitter (``make_crossval_eval``) and "individual" otherwise.
    """

    def __init__(self, evaluator, n_jobs=None, granularity="auto"):
        if granularity not in GRANULARITIES:
            raise ValueError(f"parallel_granularity must be one of {GRANULARITIES}, got {granularity!r}")
        self.evaluator = evaluator
        self.n_workers = resolve_n_jobs(n_jobs)
        self.splits = self._fold_splits(granularity)
        self.granularity = "fold" if self.splits is not None else "individual"
        self._executor = None

    def _fold_splits(self, granularity):
        if self.n_workers == 1 or granularity == "individual":
            return None
        cv = getattr(self.evaluator.eval_function, "cv", None)
        if cv is None or not _has_deterministic_splits(cv):
            if granularity == "fold":
                raise ValueError("parallel_granularity='fold' requires cv= with a deterministic splitter "
                                 "(integer random_state or shuffle=False)")
            return None
        return list(cv.split(self.evaluator.features, self.evaluator.labels))

    def _get_executor(self):
        if self._executor is None:
            # Datos enviados una sola vez: se serializan a un archivo que cada worker lee en su
            # primera tarea (cloudpickle admite closures como make_crossval_eval).
            self._state_dir = tempfile.mkdtemp(prefix="mloptimizer_")
            self._state_path = os.path.join(self._state_dir, "state.pkl")
            with open(self._state_path, "wb") as f:
                cloudpickle.dump((self.evaluator, self.splits), f)
            inner_threads = str(max(1, cpu_count() // self.n_workers))
            # env solo se aplica con el contexto 'loky' (no con el contexto por defecto de multiprocessing)
            self._executor = ProcessPoolExecutor(
                max_workers=self.n_workers, context=get_context("loky"),
                env={var: inner_threads for var in _THREAD_ENV_VARS})
        return self._executor

    def submit(self, individual):
        """
        Start the evaluation of one individual and return its futures.

        Sequential engines evaluate immediately and return an already resolved future.
        Pass the result to :meth:`collect` to get the fitness tuple.
        """
        if self.n_workers == 1:
            done = Future()
            done.set_result(self.evaluator.evaluate_individual(individual))
            return [done]
        executor = self._get_executor()
        path = self._state_path
        if self.splits is None:
            return [executor.submit(_eval_individual_task, path, individual)]
        return [executor.submit(_eval_fold_task, path, individual, f) for f in range(len(self.splits))]

    def collect(self, individual, futures):
        """Wait for the futures of one individual and return its fitness tuple."""
        if self.splits is None:
            return futures[0].result()
        folds = [fut.result() for fut in futures]
        metrics = {m: np.mean([fold[m] for fold in folds]) for m in folds[0]}
        ev = self.evaluator
        score = metrics[ev.fitness_score]
        if ev.tracker is not None:
            ev.tracker.log_evaluation(ev.individual_utils.get_clf(individual), metrics, fitness_score=score,
                                      greater_is_better=is_classifier(ev.estimator_class))
        return (score,)

    def evaluate(self, individuals):
        """Return the fitness tuple of each individual, in the same order."""
        individuals = list(individuals)
        # Se envían todas las tareas de golpe: el pool las reparte dinámicamente
        handles = [self.submit(ind) for ind in individuals]
        return [self.collect(ind, h) for ind, h in zip(individuals, handles)]

    def close(self):
        if self._executor is not None:
            self._executor.shutdown(wait=True)
            self._executor = None
            shutil.rmtree(self._state_dir, ignore_errors=True)
