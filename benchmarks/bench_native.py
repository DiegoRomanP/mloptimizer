"""Fase 4: kernels nativos (C++/OpenMP) frente a DEAP, Python puro, sklearn y numpy.

Partes (cada medida corre en su propio subproceso, fijado a los p primeros núcleos físicos):

- ga:     un paso de variación del GA (elitismo + torneo + cruce + mutación) sobre una población
          N x d. Nativo con p hilos, DEAP (lo que usa "ga") y la referencia en Python puro.
          Comprueba que la población nativa es idéntica con cualquier p.
- metrics: accuracy y MSE, nativo (1 y p hilos) frente a sklearn.
- knn:    predicción kNN del surrogate, nativo frente a numpy.
- de:     generación de trials de Differential Evolution (rand/1/bin) sobre N x d: de_next con p
          hilos frente a DifferentialEvolution.ask en Python. Comprueba trials idénticos con cualquier p.
- cv:     validación cruzada estratificada de 5 folds de HistRandomForestClassifier (50 árboles):
          forest_cv (todos los folds en una región OpenMP, make_crossval_eval) frente a un fit
          nativo por fold (cross_val_score), ambos con p hilos.
- forest: entrenamiento de HistRandomForestClassifier con p hilos frente a
          sklearn.RandomForestClassifier(n_jobs=p), con accuracy en un 25% reservado.

    python benchmarks/bench_native.py --parts ga metrics knn --threads 1 2 4 6 8 12 \\
        --out-dir benchmarks/results/phase4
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
from bench_search import cpu_order  # noqa: E402

GA_PARAMS = dict(tournsize=3, cxpb=0.5, mutpb=0.8, indpb=0.2, sigma=0.3)


def _best_time(fn, min_total=0.5, max_reps=200):
    """Mejor tiempo de varias repeticiones (descarta ruido del sistema), al menos min_total s en total."""
    fn()  # calentamiento (crea el pool de OpenMP, cachés)
    times, start = [], time.perf_counter()
    while len(times) < 3 or (time.perf_counter() - start < min_total and len(times) < max_reps):
        t0 = time.perf_counter()
        fn()
        times.append(time.perf_counter() - t0)
    return min(times)


def _population(n, d, seed=0):
    rng = np.random.default_rng(seed)
    return rng.integers(-512, 513, (n, d)).astype(np.int32), rng.random(n)


def _deap_step(pop, score, low, high, n_elites):
    from deap import base, creator, tools
    from mloptimizer.domain.optimization.genetic_algorithm import mutGaussianInt
    if not hasattr(creator, "BenchInd"):
        creator.create("BenchFit", base.Fitness, weights=(1.0,))
        creator.create("BenchInd", list, fitness=creator.BenchFit)
    inds = [creator.BenchInd(row) for row in pop.tolist()]
    for ind, s in zip(inds, score):
        ind.fitness.values = (s,)
    low, high = low.tolist(), high.tolist()
    toolbox = base.Toolbox()
    toolbox.register("clone", __import__("copy").deepcopy)
    p = GA_PARAMS

    def step():
        # Lo mismo que GeneticAlgorithm.custom_ea_simple: élites + torneo + clone + varAnd
        elites = tools.selBest(inds, n_elites)
        off = [toolbox.clone(i) for i in tools.selTournament(inds, len(inds) - n_elites, tournsize=p["tournsize"])]
        for a, b in zip(off[::2], off[1::2]):
            if np.random.random() < p["cxpb"]:
                tools.cxTwoPoint(a, b)
        for ind in off:
            if np.random.random() < p["mutpb"]:
                mutGaussianInt(ind, low, high, p["indpb"], p["sigma"])
        return elites + off
    return step


def run_single(cfg):
    os.sched_setaffinity(0, set(cpu_order()[:cfg["cpus"]]))
    from mloptimizer._native import _core as core, _fallback as py
    part, impl, t = cfg["part"], cfg["impl"], cfg["cpus"]
    out = dict(cfg)
    if part == "ga":
        n, d = cfg["n"], cfg["d"]
        pop, score = _population(n, d)
        low, high = np.full(d, -512, np.int32), np.full(d, 512, np.int32)
        e = max(1, n // 10)
        args = (pop, score, low, high, e, *GA_PARAMS.values())
        if impl == "native":
            fn = lambda: core.ga_next(*args, seed=1, gen=1, n_threads=t)  # noqa: E731
            ref = core.ga_next(*args, seed=1, gen=1, n_threads=1)
            out["identical_to_1_thread"] = bool(np.array_equal(fn(), ref))
        elif impl == "python":
            fn = lambda: py.ga_next(*args, seed=1, gen=1)  # noqa: E731
        else:
            fn = _deap_step(pop, score, low, high, e)
        out["ms"] = 1000 * _best_time(fn)
    elif part == "metrics":
        from sklearn.metrics import accuracy_score, mean_squared_error
        rng = np.random.default_rng(0)
        n = cfg["n"]
        yt, yp = rng.integers(0, 3, n), rng.integers(0, 3, n)
        ft, fp = rng.random(n), rng.random(n)
        if impl == "native":
            fns = {"accuracy": lambda: core.accuracy(yt, yp, t), "mse": lambda: core.mean_error(ft, fp, 2, t)}
        else:
            fns = {"accuracy": lambda: accuracy_score(yt, yp), "mse": lambda: mean_squared_error(ft, fp)}
        for name, fn in fns.items():
            out[f"{name}_ms"] = 1000 * _best_time(fn)
    elif part == "knn":
        rng = np.random.default_rng(0)
        X, y, Q = rng.random((cfg["n"], 10)), rng.random(cfg["n"]), rng.random((1000, 10))
        fn = (lambda: core.knn_predict(X, y, Q, 5, t)) if impl == "native" else (lambda: py.knn_predict(X, y, Q, 5))
        out["ms"] = 1000 * _best_time(fn)
    elif part == "de":
        n, d = cfg["n"], cfg["d"]
        pop = np.random.default_rng(0).random((n, d))
        if impl == "native":
            fn = lambda: core.de_next(pop, 0.7, 0.9, n, seed=1, gen=1, n_threads=t)  # noqa: E731
            out["identical_to_1_thread"] = bool(np.array_equal(fn(), core.de_next(pop, 0.7, 0.9, n, 1, 1, 1)))
        else:
            from mloptimizer.domain.optimization.algorithms import DifferentialEvolution
            alg = DifferentialEvolution().setup([(0, 1000)] * d, seed=0, population_size=n)
            alg.pop, alg.fit = pop, np.zeros(n)
            fn = lambda: alg.ask(n)  # noqa: E731
        out["ms"] = 1000 * _best_time(fn)
    elif part == "cv":
        from sklearn.datasets import make_classification
        from sklearn.metrics import accuracy_score
        from sklearn.model_selection import StratifiedKFold, cross_val_score
        from mloptimizer.domain.evaluation.eval_utils import make_crossval_eval
        from mloptimizer.domain.model import HistRandomForestClassifier
        X, y = make_classification(n_samples=cfg["n"], n_features=20, n_informative=10, random_state=0)
        skf = StratifiedKFold(5, shuffle=True, random_state=0)
        model = HistRandomForestClassifier(n_estimators=50, random_state=0, n_jobs=t)
        if impl == "native":
            ev = make_crossval_eval(skf)
            fn = lambda: ev(model, X, y, {"accuracy": accuracy_score})["accuracy"]  # noqa: E731
        else:
            fn = lambda: float(np.mean(cross_val_score(model, X, y, cv=skf)))  # noqa: E731
        out["accuracy"] = fn()
        out["s"] = _best_time(fn, min_total=0, max_reps=3)
    elif part == "forest":
        from sklearn.datasets import make_classification
        from sklearn.ensemble import RandomForestClassifier
        from sklearn.model_selection import train_test_split
        from mloptimizer.domain.model import HistRandomForestClassifier
        X, y = make_classification(n_samples=cfg["n"], n_features=20, n_informative=10, random_state=0)
        Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, random_state=0, stratify=y)
        model = (HistRandomForestClassifier(n_estimators=100, random_state=0, n_jobs=t) if impl == "native"
                 else RandomForestClassifier(n_estimators=100, random_state=0, n_jobs=t))
        fit_times = []
        for _ in range(3):
            t0 = time.perf_counter()
            model.fit(Xtr, ytr)
            fit_times.append(time.perf_counter() - t0)
        out["fit_s"] = min(fit_times)
        out["accuracy"] = float(model.score(Xte, yte))
    print(json.dumps(out))


def configs(args):
    tmax = max(args.threads)
    if "ga" in args.parts:
        for n in args.ga_sizes:
            for t in args.threads:
                yield {"part": "ga", "impl": "native", "n": n, "d": 20, "cpus": t}
            yield {"part": "ga", "impl": "deap", "n": n, "d": 20, "cpus": 1}
            if n <= 10000:  # la referencia en Python puro es muy lenta con poblaciones grandes
                yield {"part": "ga", "impl": "python", "n": n, "d": 20, "cpus": 1}
    if "metrics" in args.parts:
        for n in args.metric_sizes:
            for impl, t in [("native", 1), ("native", tmax), ("sklearn", 1)]:
                yield {"part": "metrics", "impl": impl, "n": n, "cpus": t}
    if "knn" in args.parts:
        for n in args.knn_sizes:
            for impl, t in [("native", 1), ("native", tmax), ("numpy", 1)]:
                yield {"part": "knn", "impl": impl, "n": n, "cpus": t}
    if "de" in args.parts:
        for n in args.ga_sizes:
            for t in args.threads:
                yield {"part": "de", "impl": "native", "n": n, "d": 20, "cpus": t}
            if n <= 10000:
                yield {"part": "de", "impl": "python", "n": n, "d": 20, "cpus": 1}
    if "cv" in args.parts:
        for n in args.cv_sizes:
            for impl, t in itertools.product(["native", "per_fold"], args.threads):
                yield {"part": "cv", "impl": impl, "n": n, "cpus": t}
    if "forest" in args.parts:
        for n in args.forest_sizes:
            for impl, t in itertools.product(["native", "sklearn"], args.threads):
                yield {"part": "forest", "impl": impl, "n": n, "cpus": t}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--single", help=argparse.SUPPRESS)
    ap.add_argument("--parts", nargs="+", default=["ga", "metrics", "knn"], choices=["ga", "metrics", "knn", "forest", "de", "cv"])
    ap.add_argument("--threads", type=int, nargs="+", default=[1, 2, 4, 6, 8, 12])
    ap.add_argument("--ga-sizes", type=int, nargs="+", default=[100, 1000, 10000, 100000])
    ap.add_argument("--metric-sizes", type=int, nargs="+", default=[1000, 100000, 10000000])
    ap.add_argument("--knn-sizes", type=int, nargs="+", default=[1000, 10000])
    ap.add_argument("--cv-sizes", type=int, nargs="+", default=[10000, 50000])
    ap.add_argument("--forest-sizes", type=int, nargs="+", default=[10000, 100000])
    ap.add_argument("--out-dir", default="benchmarks/results/phase4")
    args = ap.parse_args()
    if args.single:
        run_single(json.loads(args.single))
        return

    os.makedirs(args.out_dir, exist_ok=True)
    rows = {}
    for cfg in configs(args):
        out = subprocess.run([sys.executable, __file__, "--single", json.dumps(cfg)], capture_output=True, text=True)
        if out.returncode != 0:
            print(f"FALLÓ {cfg}:\n{out.stderr[-2000:]}", file=sys.stderr)
            continue
        row = json.loads(out.stdout.strip().splitlines()[-1])
        print(row, flush=True)
        rows.setdefault(row["part"], []).append(row)
    for part, part_rows in rows.items():
        keys = list(dict.fromkeys(itertools.chain.from_iterable(part_rows)))
        with open(os.path.join(args.out_dir, f"native_{part}.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            w.writerows(part_rows)

    import pandas as pd
    if "ga" in rows:
        df = pd.DataFrame(rows["ga"])
        nat = df[df.impl == "native"].pivot(index="n", columns="cpus", values="ms")
        print("\nGA, ms por generación (nativo por nº de hilos):")
        print(nat.round(3).to_string())
        print("\nSpeedup S(p) = T(1)/T(p) del nativo:")
        print((nat.rdiv(nat[1], axis=0)).round(2).to_string())
        base = df[df.impl != "native"].pivot(index="n", columns="impl", values="ms")
        base["native_1"], base["native_max"] = nat[1], nat[nat.columns.max()]
        base["deap/native_1"] = base["deap"] / base["native_1"]
        base["deap/native_max"] = base["deap"] / base["native_max"]
        print("\nFrente a DEAP y Python puro (ms):")
        print(base.round(3).to_string())
        print("\nPoblación idéntica a la de 1 hilo:", bool(df[df.impl == "native"].identical_to_1_thread.all()))
    if "forest" in rows:
        df = pd.DataFrame(rows["forest"])
        fit = df.pivot(index=["n", "impl"], columns="cpus", values="fit_s")
        print("\nBosque, segundos de entrenamiento (100 árboles) por nº de hilos:")
        print(fit.round(3).to_string())
        print("\nSpeedup S(p) por implementación:")
        print(fit.rdiv(fit[1], axis=0).round(2).to_string())
        print("\nsklearn / nativo con los mismos hilos:")
        print((fit.xs("sklearn", level="impl") / fit.xs("native", level="impl")).round(2).to_string())
        print("\nAccuracy en test:")
        print(df.pivot_table(index="n", columns="impl", values="accuracy").round(4).to_string())
    if "de" in rows:
        df = pd.DataFrame(rows["de"])
        df["impl"] = df.impl + "_" + df.cpus.astype(str)
        tab = df.pivot(index="n", columns="impl", values="ms")
        print("\nDE, ms por generación de trials:")
        print(tab.round(3).to_string())
        if "python_1" in tab:
            print("\nPython / nativo:")
            print(tab.drop(columns="python_1").rdiv(tab["python_1"], axis=0).round(1).to_string())
        print("\nTrials idénticos a los de 1 hilo:", bool(df[df.impl.str.startswith("native")].identical_to_1_thread.all()))
    if "cv" in rows:
        df = pd.DataFrame(rows["cv"])
        tab = df.pivot(index=["n", "impl"], columns="cpus", values="s")
        print("\nCV 5 folds, segundos por nº de hilos:")
        print(tab.round(3).to_string())
        print("\nper_fold / native con los mismos hilos:")
        print((tab.xs("per_fold", level="impl") / tab.xs("native", level="impl")).round(2).to_string())
        print("\nAccuracy media de CV:")
        print(df.pivot_table(index="n", columns="impl", values="accuracy").round(4).to_string())
    for part in ("metrics", "knn"):
        if part in rows:
            df = pd.DataFrame(rows[part])
            df["impl"] = df.impl + "_" + df.cpus.astype(str)
            cols = [c for c in df.columns if c.endswith("ms")]
            print(f"\n{part} (ms):")
            print(df.pivot(index="n", columns="impl", values=cols).round(4).to_string())


if __name__ == "__main__":
    main()
