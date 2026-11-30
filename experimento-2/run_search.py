"""Ejecuta una GeneticSearch sobre Covertype con una versión concreta de mloptimizer.

Las dos versiones se llaman ``mloptimizer``, así que cada ejecución va en su propio proceso:

    python run_search.py --impl baseline --model rf  --n 10000 --seed 42
    python run_search.py --impl current  --model hrf --n 50000 --seed 42 --fidelity 0.25

Imprime una línea JSON con las métricas de la ejecución.
"""
import argparse
import json
import os
import sys
import time
import warnings

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
# Se reutiliza el código original extraído en el experimento 1 (commit 3e460da)
ROOTS = {"baseline": os.path.join(REPO, "experimento-1", "baseline"), "current": REPO}

p = argparse.ArgumentParser()
p.add_argument("--impl", choices=ROOTS, required=True)
p.add_argument("--model", choices=("xgb", "rf", "hrf"), required=True)
p.add_argument("--n", type=int, required=True, help="filas de entrenamiento")
p.add_argument("--seed", type=int, default=42)
p.add_argument("--fidelity", type=float, default=0.0, help="multi-fidelidad (solo current); 0 = desactivada")
args = p.parse_args()
assert not (args.impl == "baseline" and (args.model == "hrf" or args.fidelity)), "solo existe en la versión mejorada"

sys.path.insert(0, ROOTS[args.impl])
if args.impl == "baseline":
    # La instalación editable (scikit-build-core) redirige "import mloptimizer" a HEAD; se quita ese finder
    sys.meta_path[:] = [f for f in sys.meta_path if "editable" not in type(f).__module__]
sys.path.insert(1, HERE)
warnings.filterwarnings("ignore")

from sklearn.ensemble import RandomForestClassifier  # noqa: E402
from sklearn.model_selection import StratifiedKFold  # noqa: E402
from xgboost import XGBClassifier  # noqa: E402

import mloptimizer  # noqa: E402
from mloptimizer.domain.hyperspace import HyperparameterSpace, Hyperparam  # noqa: E402
from mloptimizer.interfaces import GeneticSearch  # noqa: E402
from common import load_data, test_metrics  # noqa: E402

assert os.path.dirname(os.path.dirname(mloptimizer.__file__)) == ROOTS[args.impl], mloptimizer.__file__

if args.model == "xgb":
    estimator = XGBClassifier
    # Espacio del artículo (Tabla 1)
    hp = {'colsample_bytree': Hyperparam('colsample_bytree', 3, 10, 'float', 10),
          'gamma': Hyperparam('gamma', 0, 20, 'int'),
          'learning_rate': Hyperparam('learning_rate', 1, 100, 'float', 1000),
          'max_depth': Hyperparam('max_depth', 2, 20, 'int'),
          'n_estimators': Hyperparam('n_estimators', 100, 500, 'int'),
          'subsample': Hyperparam('subsample', 700, 1000, 'float', 1000)}
else:
    if args.model == "rf":
        estimator = RandomForestClassifier
    else:
        from mloptimizer.domain.model import HistRandomForestClassifier
        estimator = HistRandomForestClassifier
    # Espacio por defecto de RandomForestClassifier en ambas versiones (igual al de HistRandomForestClassifier)
    hp = {'max_features': Hyperparam('max_features', 1, 100, 'float', 100),
          'n_estimators': Hyperparam('n_estimators', 5, 250, 'int'),
          'max_samples': Hyperparam('max_samples', 10, 100, 'float', 100),
          'max_depth': Hyperparam('max_depth', 2, 1000, 'int'),
          'min_impurity_decrease': Hyperparam('min_impurity_decrease', 0, 150, 'float', 1000)}
space = HyperparameterSpace({}, hp)

X_tr, X_te, y_tr, y_te = load_data(args.n)
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=args.seed)
extra = {"fidelity": args.fidelity} if args.fidelity else {}
# Configuración del GA del artículo: 20 individuos x 11 generaciones
opt = GeneticSearch(
    estimator_class=estimator, hyperparam_space=space, cv=cv, scoring="balanced_accuracy",
    disable_file_output=True, generations=11, population_size=20, n_elites=1, tournsize=2,
    cxpb=0.5, mutpb=0.6, indpb=0.3, early_stopping=False, seed=args.seed, use_parallel=True, **extra,
)

t0 = time.perf_counter()
opt.fit(X_tr, y_tr)
wall = time.perf_counter() - t0

pop = opt.populations_
keys = list(hp)
out = {
    "impl": args.impl, "model": args.model, "n": args.n, "seed": args.seed, "fidelity": args.fidelity,
    "best_cv": float(pop["fitness"].max()), "time_wall": wall, "time_opt": float(opt.optimization_time_),
    "evaluations": int(opt.n_trials_), "individuals": int(len(pop)),
    "unique_configs": int(pop[keys].drop_duplicates().shape[0]),
    "gen_max": [float(r["max"]) for r in opt.logbook_],
    "best_params": {k: (v.item() if hasattr(v, "item") else v) for k, v in opt.best_params_.items() if k in keys},
}
out.update(test_metrics(opt.best_estimator_, X_te, y_te))
print("RESULT " + json.dumps(out))
