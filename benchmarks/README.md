# Benchmarks

| Script | Mide |
|---|---|
| `bench_ga_core.py` | Coste del motor GA puro con un fitness barato (Rastrigin): sobrecarga por generación de Python/DEAP. |
| `bench_search.py` | Búsqueda real con `GeneticSearch`, escalado fuerte limitando la afinidad de CPU a `p` núcleos. |
| `analyze.py` | Speedup, eficiencia, Karp–Flatt y fracción serial de Amdahl a partir del CSV de `bench_search.py`. |

```bash
.venv/bin/python benchmarks/bench_ga_core.py --out benchmarks/results/ga_core.csv
.venv/bin/python benchmarks/bench_search.py --estimators tree rf --cpus 1 2 4 8 12 \
    --out benchmarks/results/search.csv
.venv/bin/python benchmarks/analyze.py benchmarks/results/search.csv --plot benchmarks/results/speedup.png
```

Para que las mediciones sean comparables: no ejecutes otra carga pesada a la vez, deja el portátil
enchufado y usa el perfil de energía de rendimiento.

## Perfilado de bajo nivel

```bash
# Muestreo Python + frames nativos (C/C++), flamegraph SVG
py-spy record --native --subprocesses -o prof.svg -- .venv/bin/python benchmarks/bench_ga_core.py --gens 200 --seeds 0
# Separación tiempo Python / nativo / memoria
scalene benchmarks/bench_ga_core.py --gens 200 --seeds 0
# Perfil determinista por función
.venv/bin/python -m cProfile -o ga.prof benchmarks/bench_ga_core.py --gens 200 --seeds 0 && snakeviz ga.prof
# Contadores hardware: IPC, fallos de caché, cambios de contexto, migraciones de CPU
perf stat -e task-clock,context-switches,cpu-migrations,cycles,instructions,cache-misses \
    .venv/bin/python benchmarks/bench_search.py --estimators tree --cpus 12 --repeats 1
```
