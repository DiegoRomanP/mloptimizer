"""Ejecuta una GeneticSearch del experimento del paper (Tabla 1) con una versión concreta de mloptimizer.

Las dos versiones se llaman ``mloptimizer``, así que cada ejecución va en su propio proceso:

    python run_ga.py --impl baseline --seed 42 --parallel 1   # librería original (commit 3e460da)
    python run_ga.py --impl current  --seed 42 --parallel 1   # librería con las mejoras (HEAD)

Imprime una línea JSON con las métricas de la ejecución.
"""
import argparse
import json
import os
import sys
import time
import warnings

HERE = os.path.dirname(os.path.abspath(__file__))
ROOTS = {"baseline": os.path.join(HERE, "baseline"), "current": os.path.dirname(HERE)}

p = argparse.ArgumentParser()
p.add_argument("--impl", choices=ROOTS, required=True)
p.add_argument("--seed", type=int, default=42)
p.add_argument("--parallel", type=int, default=1)
p.add_argument("--holdout", type=int, default=0, help="1: buscar en el 80%% de entrenamiento y medir en el 20%% de test")
args = p.parse_args()

sys.path.insert(0, ROOTS[args.impl])
if args.impl == "baseline":
    # La instalación editable (scikit-build-core) redirige "import mloptimizer" a HEAD; se quita ese finder
    sys.meta_path[:] = [f for f in sys.meta_path if "editable" not in type(f).__module__]
warnings.filterwarnings("ignore")

import numpy as np  # noqa: E402
from sklearn.model_selection import StratifiedKFold  # noqa: E402
from xgboost import XGBClassifier  # noqa: E402

import mloptimizer  # noqa: E402
from mloptimizer.domain.hyperspace import HyperparameterSpace, Hyperparam  # noqa: E402
from mloptimizer.interfaces import GeneticSearch  # noqa: E402
from common import load_data, test_metrics  # noqa: E402

# Garantiza que se ejecuta la versión pedida y no la otra
assert os.path.dirname(os.path.dirname(mloptimizer.__file__)) == ROOTS[args.impl], mloptimizer.__file__

X_tr, X_te, y_tr, y_te = load_data(args.holdout)

# Espacio y configuración idénticos al notebook del paper (breast_cancer_optimization_comparison.ipynb)
space = HyperparameterSpace({}, {
    'colsample_bytree': Hyperparam('colsample_bytree', 3, 10, 'float', 10),
    'gamma': Hyperparam('gamma', 0, 20, 'int'),
    'learning_rate': Hyperparam('learning_rate', 1, 100, 'float', 1000),
    'max_depth': Hyperparam('max_depth', 2, 20, 'int'),
    'n_estimators': Hyperparam('n_estimators', 100, 500, 'int'),
    'subsample': Hyperparam('subsample', 700, 1000, 'float', 1000),
})
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=args.seed)
opt = GeneticSearch(
    estimator_class=XGBClassifier, hyperparam_space=space, cv=cv, scoring="balanced_accuracy",
    disable_file_output=True, generations=11, population_size=20, n_elites=1, tournsize=2,
    cxpb=0.5, mutpb=0.6, indpb=0.3, early_stopping=False, seed=args.seed,
    use_parallel=bool(args.parallel),
)

t0 = time.perf_counter()
opt.fit(X_tr, y_tr)
wall = time.perf_counter() - t0

pop = opt.populations_
keys = list(space.evolvable_hyperparams)
best_cv = float(pop["fitness"].max())
out = {
    "impl": args.impl, "seed": args.seed, "parallel": args.parallel, "holdout": args.holdout,
    "best_cv": best_cv, "time_opt": float(opt.optimization_time_), "time_wall": wall,
    "evaluations": int(opt.n_trials_),
    "individuals": int(len(pop)),
    "unique_configs": int(pop[keys].drop_duplicates().shape[0]),
    "gen_max": [float(r["max"]) for r in opt.logbook_],
    "gen_avg": [float(r["avg"]) for r in opt.logbook_],
    "best_params": {k: (v.item() if hasattr(v, "item") else v) for k, v in opt.best_params_.items() if k in keys},
}
if args.holdout:
    out.update(test_metrics(opt.best_estimator_, X_te, y_te))
print("RESULT " + json.dumps(out))
