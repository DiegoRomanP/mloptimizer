"""Coste del motor GA puro, con un fitness barato (Rastrigin), aislado del entrenamiento de modelos.

Sirve para medir la sobrecarga de Python/DEAP por generación (selección, cruce, mutación,
registro de la población) y su crecimiento con el número de generaciones.

    python benchmarks/bench_ga_core.py --dims 5 20 --pop 50 --gens 25 50 100 200 --out benchmarks/results/ga_core.csv
"""
import argparse
import csv
import os
import time

import numpy as np

from mloptimizer.domain.hyperspace import Hyperparam, HyperparameterSpace
from mloptimizer.domain.optimization import GeneticAlgorithm
from mloptimizer.infrastructure.tracking import Tracker

SCALE = 100  # genes enteros en [-512, 512] -> x en [-5.12, 5.12]


class RastriginEvaluator:
    """Imita la interfaz de Evaluator (evaluate_individual) con un fitness de microsegundos."""

    def evaluate_individual(self, individual):
        x = np.asarray(individual, dtype=float) / SCALE
        # Rastrigin cambiado de signo: el GA maximiza y el óptimo es 0 en x = 0
        return (-(10 * len(x) + np.sum(x * x - 10 * np.cos(2 * np.pi * x))),)


def run(dims, pop, gens, seed):
    space = HyperparameterSpace(
        fixed_hyperparams={},
        evolvable_hyperparams={f"x{i}": Hyperparam(f"x{i}", -512, 512, "int") for i in range(dims)},
    )
    # use_parallel=True en el Tracker solo desactiva la barra tqdm
    tracker = Tracker("bench", use_parallel=True, disable_file_output=True)
    tracker.start_optimization("bench", generations=gens, population_size=pop)
    ga = GeneticAlgorithm(hyperparam_space=space, tracker=tracker, seed=seed,
                          evaluator=RastriginEvaluator(), use_parallel=False, maximize=True)
    t0 = time.perf_counter()
    _, logbook, hof = ga.custom_run(population_size=pop, n_generations=gens, cxpb=0.5,
                                    mutation_prob=0.8, n_elites=max(1, pop // 10),
                                    tournsize=3, indpb=0.2)
    wall = time.perf_counter() - t0
    return {
        "dims": dims, "pop": pop, "gens": gens, "seed": seed,
        "wall_s": round(wall, 6),
        "ms_per_gen": round(1000 * wall / (gens + 1), 4),
        "evals": sum(r["nevals"] for r in logbook),
        "best_fitness": float(hof[0].fitness.values[0]),
        "unique_genomes": len({tuple(ind) for p in ga.populations for ind, _ in p}),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dims", type=int, nargs="+", default=[5, 20])
    ap.add_argument("--pop", type=int, nargs="+", default=[50])
    ap.add_argument("--gens", type=int, nargs="+", default=[25, 50, 100, 200])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--out", default="benchmarks/results/ga_core.csv")
    args = ap.parse_args()

    rows = [run(d, p, g, s) for d in args.dims for p in args.pop for g in args.gens for s in args.seeds]
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print(r)


if __name__ == "__main__":
    main()
