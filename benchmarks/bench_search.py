"""Benchmark de búsqueda real (GeneticSearch) con escalado fuerte por número de CPUs.

Cada configuración corre en un subproceso con afinidad de CPU limitada a `p` núcleos
(os.sched_setaffinity). loky y OpenMP (XGBoost) respetan esa máscara, así se mide S(p)
sin cambiar la API. p=1 usa la ruta secuencial (use_parallel=False) como T1.

    python benchmarks/bench_search.py --estimators tree rf --datasets breast_cancer synth10k \
        --cpus 1 2 4 8 12 --repeats 3 --out benchmarks/results/search.csv
"""
import argparse
import csv
import itertools
import json
import os
import subprocess
import sys
import time

ESTIMATORS = {
    "tree": ("sklearn.tree", "DecisionTreeClassifier"),
    "rf": ("sklearn.ensemble", "RandomForestClassifier"),
    "xgb": ("xgboost", "XGBClassifier"),
    "hrf": ("mloptimizer.domain.model", "HistRandomForestClassifier"),  # Fase 4d, nativo
}


def load_dataset(name):
    from sklearn.datasets import load_breast_cancer, make_classification
    if name == "breast_cancer":
        return load_breast_cancer(return_X_y=True)
    if name.startswith("synth"):  # synth1k, synth10k, synth100k
        n = int(name[5:].replace("k", "000"))
        return make_classification(n_samples=n, n_features=20, n_informative=10, random_state=0)
    raise ValueError(f"dataset desconocido: {name}")


def cpu_order():
    """CPUs lógicas ordenadas: primero un hilo por núcleo físico, luego los hermanos de hyperthreading.

    Con range(p), p=2 caería en los dos hilos del mismo núcleo físico y mediría hyperthreading,
    no paralelismo real.
    """
    def core_of(cpu):
        base = f"/sys/devices/system/cpu/cpu{cpu}/topology/"
        try:
            with open(base + "physical_package_id") as f1, open(base + "core_id") as f2:
                return int(f1.read()), int(f2.read())
        except OSError:
            return 0, cpu
    seen, order = {}, []
    for cpu in sorted(os.sched_getaffinity(0)):
        rank = seen[core_of(cpu)] = seen.get(core_of(cpu), -1) + 1
        order.append((rank, cpu))
    return [cpu for _, cpu in sorted(order)]


def run_single(cfg):
    """Ejecuta una búsqueda dentro de este proceso e imprime una línea JSON."""
    import importlib
    import numpy as np

    os.sched_setaffinity(0, set(cpu_order()[:cfg["cpus"]]))
    from mloptimizer.domain.hyperspace import HyperparameterSpace
    from mloptimizer.interfaces.api import GeneticSearch

    module, cls = ESTIMATORS[cfg["estimator"]]
    estimator_class = getattr(importlib.import_module(module), cls)
    X, y = load_dataset(cfg["dataset"])
    space = HyperparameterSpace.get_default_hyperparameter_space(estimator_class)
    gs = GeneticSearch(estimator_class=estimator_class, hyperparam_space=space, cv=cfg["cv"],
                       seed=cfg["seed"], generations=cfg["gens"], population_size=cfg["pop"],
                       use_parallel=cfg["cpus"] > 1, disable_file_output=True, verbose=0,
                       # solo se pasa si no es "auto", para poder medir versiones sin este parámetro
                       **({} if cfg.get("granularity", "auto") == "auto"
                          else {"parallel_granularity": cfg["granularity"]}))
    t0 = time.perf_counter()
    gs.fit(X, y)
    wall = time.perf_counter() - t0
    print(json.dumps({**cfg,
                      "wall_s": round(wall, 4),
                      "opt_s": round(gs.optimization_time_, 4),
                      "n_trials": int(gs.n_trials_),
                      "best_fitness": float(np.max(gs.populations_["fitness"]))}))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--single", help=argparse.SUPPRESS)
    ap.add_argument("--estimators", nargs="+", default=["tree", "rf"], choices=list(ESTIMATORS))
    ap.add_argument("--datasets", nargs="+", default=["breast_cancer"])
    ap.add_argument("--cpus", type=int, nargs="+", default=[1, 2, 4, 8, os.cpu_count()])
    ap.add_argument("--pop", type=int, default=20)
    ap.add_argument("--gens", type=int, default=5)
    ap.add_argument("--cv", type=int, default=5)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--granularity", nargs="+", default=["auto"], choices=["auto", "fold", "individual"])
    ap.add_argument("--out", default="benchmarks/results/search.csv")
    args = ap.parse_args()

    if args.single:
        run_single(json.loads(args.single))
        return

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    rows = []
    grid = itertools.product(args.estimators, args.datasets, args.granularity, args.cpus, range(args.repeats))
    for est, ds, gran, p, r in grid:
        cfg = {"estimator": est, "dataset": ds, "granularity": gran, "cpus": p, "pop": args.pop,
               "gens": args.gens, "cv": args.cv, "seed": 42, "repeat": r}
        out = subprocess.run([sys.executable, __file__, "--single", json.dumps(cfg)],
                             capture_output=True, text=True)
        if out.returncode != 0:
            print(f"FALLÓ {cfg}:\n{out.stderr[-2000:]}", file=sys.stderr)
            continue
        row = json.loads(out.stdout.strip().splitlines()[-1])
        rows.append(row)
        print(row, flush=True)
        # se reescribe cada vez para no perder resultados si se interrumpe
        with open(args.out, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)


if __name__ == "__main__":
    main()
