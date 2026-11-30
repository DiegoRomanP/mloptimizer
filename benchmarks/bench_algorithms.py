"""Calidad frente a tiempo de los algoritmos de búsqueda, con varias semillas.

Cada configuración corre en su propio subproceso (afinidad por núcleo físico, como bench_search).
Sufijos: "+async" (evaluación asíncrona, p. ej. "steady_state+async"), "+mf" (multi-fidelidad
con --fidelity y --promote-ratio, p. ej. "de+mf") y "+sur" (screening con surrogate kNN nativo
y --promote-ratio, p. ej. "ga+sur"). Con --holdout > 0 se reserva esa fracción
estratificada y se reporta el accuracy del mejor modelo en ella (test_score): sirve para comparar
la calidad real, ya que la fitness de CV con multi-fidelidad la eligió una selección más ruidosa.

    python benchmarks/bench_algorithms.py --estimator rf --dataset breast_cancer --cpus 12 \
        --algorithms ga de cmaes pso steady_state steady_state+async random --seeds 0 1 2 3 4 \
        --out benchmarks/results/phase3/algorithms.csv

    python benchmarks/bench_algorithms.py --estimator rf --dataset synth10k --cpus 12 \
        --algorithms ga ga+mf de de+mf --seeds 0 1 2 --holdout 0.25 \
        --out benchmarks/results/phase3/multifidelity_synth10k.csv
"""
import argparse
import csv
import itertools
import json
import os
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bench_search import ESTIMATORS, cpu_order, load_dataset  # noqa: E402


def run_single(cfg):
    import importlib
    import numpy as np
    from mloptimizer.domain.hyperspace import HyperparameterSpace
    from mloptimizer.interfaces.api import GeneticSearch

    os.sched_setaffinity(0, set(cpu_order()[:cfg["cpus"]]))
    module, cls = ESTIMATORS[cfg["estimator"]]
    estimator_class = getattr(importlib.import_module(module), cls)
    X, y = load_dataset(cfg["dataset"])
    holdout = cfg.get("holdout", 0)
    if holdout:
        from sklearn.model_selection import train_test_split
        X, X_test, y, y_test = train_test_split(X, y, test_size=holdout, stratify=y, random_state=1000)
    name, _, mode = cfg["algorithm"].partition("+")
    gs = GeneticSearch(estimator_class=estimator_class,
                       hyperparam_space=HyperparameterSpace.get_default_hyperparameter_space(estimator_class),
                       cv=cfg["cv"], seed=cfg["seed"], generations=cfg["gens"], population_size=cfg["pop"],
                       n_jobs=cfg["cpus"], algorithm=name, async_eval=(mode == "async"),
                       fidelity=cfg["fidelity"] if mode == "mf" else None, promote_ratio=cfg["promote_ratio"],
                       surrogate=(mode == "sur"),
                       disable_file_output=True, verbose=0)
    t0 = time.perf_counter()
    gs.fit(X, y)
    print(json.dumps({**cfg, "wall_s": round(time.perf_counter() - t0, 4),
                      "n_trials": int(gs.n_trials_),
                      "best_fitness": float(np.max(gs.populations_["fitness"])),
                      "test_score": round(float(gs.score(X_test, y_test)), 4) if holdout else None}))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--single", help=argparse.SUPPRESS)
    ap.add_argument("--estimator", default="rf", choices=list(ESTIMATORS))
    ap.add_argument("--dataset", default="breast_cancer")
    ap.add_argument("--algorithms", nargs="+",
                    default=["ga", "de", "cmaes", "pso", "steady_state", "steady_state+async", "random"])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--cpus", type=int, default=os.cpu_count())
    ap.add_argument("--pop", type=int, default=20)
    ap.add_argument("--gens", type=int, default=5)
    ap.add_argument("--cv", type=int, default=5)
    ap.add_argument("--fidelity", type=float, default=0.25)
    ap.add_argument("--promote-ratio", type=float, default=1 / 3)
    ap.add_argument("--holdout", type=float, default=0)
    ap.add_argument("--out", default="benchmarks/results/phase3/algorithms.csv")
    args = ap.parse_args()
    if args.single:
        run_single(json.loads(args.single))
        return

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    rows = []
    for algo, seed in itertools.product(args.algorithms, args.seeds):
        cfg = {"estimator": args.estimator, "dataset": args.dataset, "algorithm": algo, "seed": seed,
               "cpus": args.cpus, "pop": args.pop, "gens": args.gens, "cv": args.cv,
               "fidelity": args.fidelity, "promote_ratio": round(args.promote_ratio, 4), "holdout": args.holdout}
        out = subprocess.run([sys.executable, __file__, "--single", json.dumps(cfg)], capture_output=True, text=True)
        if out.returncode != 0:
            print(f"FALLÓ {cfg}:\n{out.stderr[-2000:]}", file=sys.stderr)
            continue
        rows.append(json.loads(out.stdout.strip().splitlines()[-1]))
        print(rows[-1], flush=True)
        with open(args.out, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)

    import pandas as pd
    summary = pd.DataFrame(rows).groupby("algorithm").agg(
        best_mean=("best_fitness", "mean"), best_std=("best_fitness", "std"),
        wall_mean=("wall_s", "mean"), trials_mean=("n_trials", "mean"),
        test_mean=("test_score", "mean"), test_std=("test_score", "std")).sort_values("best_mean", ascending=False)
    summary["s_per_trial"] = summary["wall_mean"] / summary["trials_mean"]
    print(summary.round(4).to_string())


if __name__ == "__main__":
    main()
