"""Fase 6: modelo de islas sobre MPI (mpi4py). Cada configuración se lanza con mpiexec -n P.

- scaling:   RF en synth10k con presupuesto total fijo (población total --pop repartida entre P
             islas). Cada rank evalúa su isla con 12/P núcleos propios (afinidad disjunta).
             Mide reloj, tiempo en llamadas MPI y calidad, frente a P=1 (una sola isla).
- migration: Rastrigin (fitness de microsegundos, la comunicación pesa más) con P islas:
             efecto del intervalo y del número de migrantes en la calidad, y coste de comunicar.

    python benchmarks/bench_mpi.py --parts scaling migration --out-dir benchmarks/results/phase6
"""
import argparse
import csv
import itertools
import json
import os
import subprocess
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bench_search import cpu_order, load_dataset  # noqa: E402

MPIEXEC = os.path.join(os.path.dirname(sys.executable), "mpiexec")


class Rastrigin:
    def evaluate_individual(self, individual):
        x = np.asarray(individual, dtype=float) / 100
        return (-(10 * len(x) + np.sum(x * x - 10 * np.cos(2 * np.pi * x))),)


def run_rank(cfg):
    from mpi4py import MPI
    comm = MPI.COMM_WORLD
    rank, size = comm.Get_rank(), comm.Get_size()
    cores = cpu_order()[:cfg["cpus"]]
    per = max(1, len(cores) // size)
    os.sched_setaffinity(0, set(cores[rank * per:(rank + 1) * per]))
    from mloptimizer.infrastructure.distributed import finalize_migrations, mpi_island_search

    if cfg["part"] == "scaling":
        import importlib
        from mloptimizer.domain.hyperspace import HyperparameterSpace
        from mloptimizer.interfaces.api import GeneticSearch
        from bench_search import ESTIMATORS
        module, cls = ESTIMATORS[cfg["estimator"]]
        est = getattr(importlib.import_module(module), cls)
        X, y = load_dataset(cfg["dataset"])
        gs = GeneticSearch(estimator_class=est, hyperparam_space=HyperparameterSpace.get_default_hyperparameter_space(est),
                           cv=5, seed=cfg["seed"], generations=cfg["gens"], population_size=cfg["pop"] // size,
                           n_jobs=per, disable_file_output=True, verbose=0)
        comm.Barrier()
        t0 = time.perf_counter()
        r = mpi_island_search(gs, X, y, migration_interval=cfg["interval"], n_migrants=cfg["migrants"])
        wall = time.perf_counter() - t0
        stats = r["stats"]
        best = r["best_fitness"]
    else:
        from mloptimizer.domain.hyperspace import Hyperparam, HyperparameterSpace
        from mloptimizer.domain.optimization import GeneticAlgorithm
        from mloptimizer.infrastructure.distributed import MPIIslandModel
        from mloptimizer.infrastructure.tracking import Tracker
        space = HyperparameterSpace(fixed_hyperparams={}, evolvable_hyperparams={
            f"x{i}": Hyperparam(f"x{i}", -512, 512, "int") for i in range(cfg["dims"])})
        tracker = Tracker("bench", use_parallel=True, disable_file_output=True)
        tracker.start_optimization("bench", generations=cfg["gens"])
        ga = GeneticAlgorithm(hyperparam_space=space, tracker=tracker, seed=cfg["seed"] * 1000 + rank,
                              evaluator=Rastrigin(), use_parallel=False, maximize=True)
        algo = MPIIslandModel(migration_interval=cfg["interval"], n_migrants=cfg["migrants"])
        comm.Barrier()
        t0 = time.perf_counter()
        _, _, hof = ga.ask_tell_run(algo, population_size=cfg["pop"], n_generations=cfg["gens"], n_elites=1)
        finalize_migrations(comm)
        wall = time.perf_counter() - t0
        local = {"rank": rank, "wall_s": wall, "comm_s": algo.comm_time_, "n_sent": algo.n_sent_,
                 "n_received": algo.n_received_, "best_fitness": float(hof[0].fitness.values[0])}
        stats = comm.allgather(local)
        best = max(s["best_fitness"] for s in stats)
    walls = comm.allgather(wall)
    if rank == 0:
        print("RESULT " + json.dumps({**cfg, "ranks": size, "wall_s": max(walls), "best_fitness": best,
                                      "comm_s_max": max(s["comm_s"] for s in stats),
                                      "comm_frac": max(s["comm_s"] / s["wall_s"] for s in stats),
                                      "n_trials": sum(s.get("n_trials", 0) for s in stats),
                                      "messages": sum(s["n_sent"] for s in stats)}))


def configs(args):
    if "scaling" in args.parts:
        for p, seed in itertools.product(args.ranks, args.seeds):
            yield p, {"part": "scaling", "estimator": "rf", "dataset": "synth10k", "seed": seed, "cpus": 12,
                      "pop": 24, "gens": 5, "interval": 2, "migrants": 1}
    if "migration" in args.parts:
        for (interval, migrants), seed in itertools.product(
                [(0, 1), (1, 1), (5, 1), (20, 1), (1, 5), (5, 5)], args.seeds_migration):
            yield 4, {"part": "migration", "seed": seed, "cpus": 4, "dims": 10, "pop": 20, "gens": 100,
                      "interval": interval, "migrants": migrants}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rank", help=argparse.SUPPRESS)
    ap.add_argument("--parts", nargs="+", default=["scaling", "migration"], choices=["scaling", "migration"])
    ap.add_argument("--ranks", type=int, nargs="+", default=[1, 2, 4])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--seeds-migration", type=int, nargs="+", default=list(range(8)))
    ap.add_argument("--out-dir", default="benchmarks/results/phase6")
    args = ap.parse_args()
    if args.rank:
        run_rank(json.loads(args.rank))
        return
    os.makedirs(args.out_dir, exist_ok=True)
    rows = {}
    for p, cfg in configs(args):
        out = subprocess.run([MPIEXEC, "-n", str(p), sys.executable, __file__, "--rank", json.dumps(cfg)],
                             capture_output=True, text=True)
        lines = [ln for ln in out.stdout.splitlines() if ln.startswith("RESULT ")]
        if out.returncode != 0 or not lines:
            print(f"FALLÓ {p} {cfg}:\n{out.stderr[-2000:]}", file=sys.stderr)
            continue
        row = json.loads(lines[0][len("RESULT "):])
        print(row, flush=True)
        rows.setdefault(cfg["part"], []).append(row)
        with open(os.path.join(args.out_dir, f"mpi_{cfg['part']}.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[cfg["part"]][0]))
            w.writeheader()
            w.writerows(rows[cfg["part"]])

    import pandas as pd
    if "scaling" in rows:
        df = pd.DataFrame(rows["scaling"])
        s = df.groupby("ranks").agg(wall=("wall_s", "mean"), wall_std=("wall_s", "std"), best=("best_fitness", "mean"),
                                    trials=("n_trials", "mean"), comm_ms=("comm_s_max", lambda v: 1000 * v.mean()),
                                    comm_frac=("comm_frac", "mean"))
        s["speedup_vs_1"] = s.loc[1, "wall"] / s["wall"]
        print("\nEscalado (presupuesto total fijo, 12 núcleos repartidos entre las islas):")
        print(s.round(4).to_string())
    if "migration" in rows:
        df = pd.DataFrame(rows["migration"])
        s = df.groupby(["interval", "migrants"]).agg(
            best_mean=("best_fitness", "mean"), best_std=("best_fitness", "std"), wall=("wall_s", "mean"),
            comm_ms=("comm_s_max", lambda v: 1000 * v.mean()), comm_frac=("comm_frac", "mean"),
            messages=("messages", "mean"))
        print("\nMigración (4 islas, Rastrigin d=10, óptimo 0; interval=0 = islas aisladas):")
        print(s.round(4).to_string())


if __name__ == "__main__":
    main()
