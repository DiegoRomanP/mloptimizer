"""Métricas de escalado a partir del CSV de bench_search.py.

S(p) = T1/Tp, E(p) = S/p, Karp-Flatt e(p) = (1/S - 1/p) / (1 - 1/p),
fracción serial de Amdahl f ajustada por mínimos cuadrados sobre T(p)/T1 = f + (1-f)/p.

    python benchmarks/analyze.py benchmarks/results/search.csv --plot benchmarks/results/speedup.png
"""
import argparse

import numpy as np
import pandas as pd

KEYS = ["estimator", "dataset"]


def scaling_table(df):
    med = df.groupby(KEYS + ["cpus"], as_index=False).agg(
        wall_s=("wall_s", "median"), wall_std=("wall_s", "std"),
        best_fitness=("best_fitness", "mean"), n_trials=("n_trials", "mean"))
    out = []
    for _, g in med.groupby(KEYS):
        g = g.sort_values("cpus").copy()
        if 1 not in set(g["cpus"]):
            continue
        t1 = g.loc[g["cpus"] == 1, "wall_s"].iloc[0]
        p = g["cpus"].to_numpy(float)
        s = t1 / g["wall_s"].to_numpy()
        g["speedup"] = s
        g["efficiency"] = s / p
        with np.errstate(divide="ignore", invalid="ignore"):
            g["karp_flatt"] = np.where(p > 1, (1 / s - 1 / p) / (1 - 1 / p), np.nan)
        mask = p > 1
        a = g["wall_s"].to_numpy()[mask] / t1 - 1 / p[mask]
        b = 1 - 1 / p[mask]
        g["amdahl_f"] = float(np.clip((a @ b) / (b @ b), 0, 1)) if mask.any() else np.nan
        out.append(g)
    return pd.concat(out) if out else med


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("csv")
    ap.add_argument("--plot", help="ruta PNG para la gráfica de speedup")
    args = ap.parse_args()

    df = pd.read_csv(args.csv)
    if "granularity" in df:
        global KEYS
        KEYS = ["estimator", "dataset", "granularity"]
    table = scaling_table(df)
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(table.round(3).to_string(index=False))

    if args.plot:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(6, 4))
        pmax = table["cpus"].max()
        ax.plot([1, pmax], [1, pmax], "k--", lw=1, label="ideal")
        for key, g in table.groupby(KEYS):
            ax.plot(g["cpus"], g["speedup"], "o-", label=" / ".join(map(str, key)))
        ax.set_xlabel("CPUs (p)")
        ax.set_ylabel("Speedup S(p)")
        ax.legend()
        ax.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(args.plot, dpi=150)
        print(f"gráfica: {args.plot}")


if __name__ == "__main__":
    main()
