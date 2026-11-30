"""Fase 7: figuras y tablas del informe de rendimiento a partir de benchmarks/results/.

    python benchmarks/report.py            # escribe benchmarks/results/report/*.png y tables.md

Cada figura tiene su tabla en tables.md (la misma información en texto).
"""
import os

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
OUT = os.path.join(ROOT, "report")
# Paleta categórica validada (orden fijo, nunca ciclado); el texto va en tinta neutra
C = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300"]
INK, MUTED, SURFACE = "#0b0b0b", "#52514e", "#fcfcfb"
MARKERS = ["o", "s", "^", "D", "v", "P"]

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
    "xtick.color": MUTED, "ytick.color": MUTED, "text.color": INK, "axes.grid": True, "grid.color": "#e4e3df",
    "grid.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 2,
    "lines.markersize": 7, "font.size": 10, "legend.frameon": False,
})


def _csv(*parts):
    path = os.path.join(ROOT, *parts)
    return pd.read_csv(path) if os.path.exists(path) else None


def _md(df, floatfmt=3):
    df = df.copy()
    for c in df.select_dtypes("number"):
        df[c] = df[c].round(floatfmt)
    cols = [str(c) for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join("" if pd.isna(v) else str(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join(lines)


def _speedup(df, keys):
    med = df.groupby(keys + ["cpus"], as_index=False)["wall_s"].median()
    out = []
    for key, g in med.groupby(keys):
        g = g.sort_values("cpus").copy()
        t1 = g.loc[g.cpus == 1, "wall_s"].iloc[0]
        g["speedup"] = t1 / g.wall_s
        g["efficiency"] = g.speedup / g.cpus
        p = g.cpus.to_numpy(float)
        with np.errstate(divide="ignore", invalid="ignore"):
            g["karp_flatt"] = np.where(p > 1, (1 / g.speedup - 1 / p) / (1 - 1 / p), np.nan)
        out.append(g)
    return pd.concat(out)


def fig_scaling(sections):
    series = []
    for label, df, keys in [("Antes (original)", _csv("before", "search.csv"), ["estimator"]),
                            ("Fase 1 (correcciones)", _csv("after", "search.csv"), ["estimator"]),
                            ("Fase 2, por fold", _csv("phase2", "search.csv"), ["estimator", "granularity"]),
                            ("Fase 2, por individuo", _csv("phase2", "search.csv"), ["estimator", "granularity"])]:
        if df is None:
            continue
        df = df[df.estimator == "rf"]
        if "granularity" in df:
            df = df[df.granularity == ("fold" if "fold" in label else "individual")]
        s = _speedup(df, ["estimator"])
        s.insert(0, "nivel", label)
        series.append(s)
    if not series:
        return
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    pmax = max(s.cpus.max() for s in series)
    ax.plot([1, pmax], [1, pmax], ls="--", lw=1, color=MUTED, label="Ideal S(p) = p")
    for i, s in enumerate(series):
        ax.plot(s.cpus, s.speedup, marker=MARKERS[i], color=C[i], label=s.nivel.iloc[0])
    # Solo se rotulan el mejor y el peor final (el resto se solapan; están en la tabla)
    finals = sorted(((s.speedup.iloc[-1], s.cpus.iloc[-1]) for s in series))
    for (sp, p), dy in ((finals[0], -10), (finals[-1], 8)):
        ax.annotate(f"{sp:.2f}×", (p, sp), xytext=(6, dy), textcoords="offset points", va="center", fontsize=9)
    ax.set(xlabel="Procesos (p)", ylabel="Speedup S(p) = T(1) / T(p)", ylim=(0, None),
           title="RandomForest en breast_cancer: escalado por nivel")
    ax.legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig1_scaling.png"), dpi=150)
    plt.close(fig)
    table = pd.concat(series)[["nivel", "cpus", "wall_s", "speedup", "efficiency", "karp_flatt"]]
    sections.append(("Figura 1: escalado por nivel (RF, breast_cancer)", "fig1_scaling.png", _md(table)))


def fig_native_ga(sections):
    df = _csv("phase4", "native_ga.csv")
    if df is None:
        return
    tmax = df[df.impl == "native"].cpus.max()
    lines = [("DEAP (algorithm='ga')", df[df.impl == "deap"]), ("Python puro (referencia)", df[df.impl == "python"]),
             ("Nativo, 1 hilo", df[(df.impl == "native") & (df.cpus == 1)]),
             (f"Nativo, {tmax} hilos", df[(df.impl == "native") & (df.cpus == tmax)])]
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    for i, (label, d) in enumerate(lines):
        d = d.sort_values("n")
        ax.plot(d.n, d.ms, marker=MARKERS[i], color=C[i], label=label)
    ax.set(xscale="log", yscale="log", xlabel="Tamaño de la población N (d = 20 genes)",
           ylabel="ms por generación (escala log)", title="Paso de variación del GA")
    ax.legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig2_native_ga.png"), dpi=150)
    plt.close(fig)
    t = df.assign(impl=np.where(df.impl == "native", "nativo_" + df.cpus.astype(str), df.impl))
    t = t.pivot_table(index="n", columns="impl", values="ms").reset_index()
    t["deap/nativo_1"] = t["deap"] / t["nativo_1"]
    t[f"deap/nativo_{tmax}"] = t["deap"] / t[f"nativo_{tmax}"]
    sections.append(("Figura 2: paso del GA, nativo frente a DEAP y Python (ms)", "fig2_native_ga.png", _md(t)))


def fig_thread_scaling(sections):
    ga, forest = _csv("phase4", "native_ga.csv"), _csv("phase4", "native_forest.csv")
    if ga is None or forest is None:
        return
    series = []
    for n in (10000, 100000):
        d = ga[(ga.impl == "native") & (ga.n == n)].sort_values("cpus")
        series.append((f"GA nativo, N={n:,}", d.cpus, d.ms.iloc[0] / d.ms))
    for impl, label in [("native", "Bosque nativo"), ("sklearn", "sklearn RandomForest")]:
        d = forest[(forest.impl == impl) & (forest.n == 100000)].sort_values("cpus")
        series.append((f"{label}, 100k filas", d.cpus, d.fit_s.iloc[0] / d.fit_s))
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    pmax = max(s[1].max() for s in series)
    ax.plot([1, pmax], [1, pmax], ls="--", lw=1, color=MUTED, label="Ideal")
    for i, (label, x, y) in enumerate(series):
        ax.plot(x, y, marker=MARKERS[i], color=C[i], label=label)
    ax.set(xlabel="Hilos OpenMP / n_jobs (p)", ylabel="Speedup S(p)", ylim=(0, None),
           title="Escalado con hilos (i7-1355U: 2 P-cores con HT + 8 E-cores)")
    ax.legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig3_threads.png"), dpi=150)
    plt.close(fig)
    t = forest.pivot_table(index=["n", "impl"], columns="cpus", values="fit_s").reset_index()
    sections.append(("Figura 3: escalado con hilos de los kernels nativos (segundos de entrenamiento del bosque)",
                     "fig3_threads.png", _md(t)))


def fig_quality_time(sections):
    frames = []
    for parts, prefix in [(("phase3", "multifidelity_synth10k.csv"), "RF "),
                          (("phase4", "surrogate_synth10k.csv"), "RF "),
                          (("phase4", "hrf_synth10k.csv"), "HRF ")]:
        df = _csv(*parts)
        if df is not None:
            frames.append(df.assign(config=prefix + df.algorithm))
    if not frames:
        return
    df = pd.concat(frames)
    # ga y de se midieron en dos tandas (Fase 3 y 4) con las mismas semillas: se promedian las 6 corridas
    s = df.groupby("config").agg(wall=("wall_s", "mean"), wall_sd=("wall_s", "std"), test=("test_score", "mean"),
                                 test_sd=("test_score", "std"), runs=("seed", "size")).reset_index()
    s = s.sort_values("wall")
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    families = [("HRF", 2, "HistRandomForest (nativo)"), ("native", 3, "RF, native_ga"), ("RF de", 1, "RF, DE"),
                ("RF ga", 0, "RF, GA")]
    seen = set()
    # Desplazamientos a mano para las etiquetas que caen casi en el mismo punto
    nudge = {"RF ga+mf": (6, -13), "RF ga+sur": (-24, 11)}
    for _, r in s.iterrows():
        prefix, fam, fam_label = next(f for f in families if f[0] in r.config)  # HRF va primero: "HRF ga" contiene "RF ga"
        ax.errorbar(r.wall, r.test, xerr=r.wall_sd, yerr=r.test_sd, fmt=MARKERS[fam], color=C[fam], ms=8,
                    elinewidth=1, capsize=2, label=None if fam in seen else fam_label)
        seen.add(fam)
        ax.annotate(r.config, (r.wall, r.test), xytext=nudge.get(r.config, (6, 5)), textcoords="offset points",
                    fontsize=8.5, color=INK)
    ax.legend(loc="lower left", fontsize=8.5)
    ax.set(xlabel="Tiempo de reloj medio (s), barras = desviación entre semillas",
           ylabel="Accuracy en el 25% reservado",
           title="Calidad frente a tiempo: RF en synth10k, 12 CPUs, 3 semillas")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig4_quality_time.png"), dpi=150)
    plt.close(fig)
    base = s.set_index("config").loc["RF ga", "wall"]
    s["vs_RF_ga"] = base / s.wall
    sections.append(("Figura 4: calidad frente a tiempo de cada configuración", "fig4_quality_time.png", _md(s, 4)))


def fig_mpi(sections):
    sc, mig = _csv("phase6", "mpi_scaling.csv"), _csv("phase6", "mpi_migration.csv")
    if sc is None and mig is None:
        return
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.0))
    tables = []
    if sc is not None:
        s = sc.groupby("ranks").agg(wall=("wall_s", "mean"), wall_sd=("wall_s", "std"), best=("best_fitness", "mean"),
                                    comm_ms=("comm_s_max", lambda v: 1000 * v.mean()),
                                    comm_frac=("comm_frac", "mean")).reset_index()
        axes[0].errorbar(s.ranks, s.wall, yerr=s.wall_sd, marker="o", color=C[0], capsize=3)
        for _, r in s.iterrows():
            axes[0].annotate(f"{r.wall:.0f} s", (r.ranks, r.wall), xytext=(6, 4), textcoords="offset points", fontsize=9)
        axes[0].set(xlabel="Islas (ranks MPI), 12 núcleos repartidos", ylabel="Tiempo de reloj (s)",
                    title="RF synth10k, presupuesto total fijo", ylim=(0, None), xticks=s.ranks)
        tables.append(_md(s, 4))
    if mig is not None:
        m = mig.groupby(["interval", "migrants"]).agg(best=("best_fitness", "mean"), sd=("best_fitness", "std"),
                                                      comm_ms=("comm_s_max", lambda v: 1000 * v.mean()),
                                                      comm_frac=("comm_frac", "mean")).reset_index()
        labels = [("aisladas" if r.interval == 0 else f"cada {r.interval}") + f", {r.migrants} migr." for r in m.itertuples()]
        y = np.arange(len(m))
        axes[1].errorbar(m.best, y, xerr=m.sd, fmt="o", color=C[1], capsize=3)
        axes[1].set_yticks(y, labels)
        axes[1].set(xlabel="Mejor fitness global (Rastrigin, óptimo 0)", title="4 islas: efecto de la migración")
        tables.append(_md(m, 4))
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig5_mpi.png"), dpi=150)
    plt.close(fig)
    sections.append(("Figura 5: modelo de islas MPI", "fig5_mpi.png", "\n\n".join(tables)))


def table_bandwidth(sections):
    m = _csv("phase4", "native_metrics.csv")
    if m is None:
        return
    # accuracy lee 2 arrays int64 y MSE 2 arrays float64: 16 bytes por fila
    m = m[m.impl == "native"].copy()
    for k in ("accuracy", "mse"):
        m[f"{k}_GB_s"] = 16 * m.n / (m[f"{k}_ms"] / 1000) / 1e9
    sections.append(("Tabla: ancho de banda efectivo de los kernels de métricas (16 B/fila)", None,
                     _md(m[["n", "cpus", "accuracy_ms", "accuracy_GB_s", "mse_ms", "mse_GB_s"]], 3)))


def main():
    os.makedirs(OUT, exist_ok=True)
    sections = []
    for fn in (fig_scaling, fig_native_ga, fig_thread_scaling, fig_quality_time, fig_mpi, table_bandwidth):
        fn(sections)
    with open(os.path.join(OUT, "tables.md"), "w") as f:
        for title, img, table in sections:
            f.write(f"### {title}\n\n" + (f"![{title}]({img})\n\n" if img else "") + table + "\n\n")
    print("\n".join(t for t, _, _ in sections))


if __name__ == "__main__":
    main()
