![mloptimizer_banner](https://raw.githubusercontent.com/Caparrini/mloptimizer-static/main/logos/mloptimizer_banner_readme.png)

[![Documentation Status](https://readthedocs.org/projects/mloptimizer/badge/?version=master)](https://mloptimizer.readthedocs.io/en/master/?badge=master)
[![PyPI version](https://badge.fury.io/py/mloptimizer.svg)](https://badge.fury.io/py/mloptimizer)
[![PyPI pyversions](https://img.shields.io/pypi/pyversions/mloptimizer.svg)](https://pypi.python.org/pypi/mloptimizer/)
[![Tests](https://github.com/Caparrini/mloptimizer/actions/workflows/CI.yml/badge.svg)](https://github.com/Caparrini/mloptimizer/actions/workflows/CI.yml)
[![Coverage Status](http://codecov.io/github/Caparrini/mloptimizer/coverage.svg?branch=master)](https://app.codecov.io/gh/Caparrini/mloptimizer)
[![Shield: Buy me a coffee](https://img.shields.io/badge/Buy%20me%20a%20coffee-Support-yellow?logo=buymeacoffee)](https://www.buymeacoffee.com/caparrini)
[![DOI](https://img.shields.io/badge/DOI-10.1016/j.softx.2026.102567-blue)](https://doi.org/10.1016/j.softx.2026.102567)



**mloptimizer** is a Python library for optimizing hyperparameters of machine learning algorithms using genetic algorithms. 
With mloptimizer, you can find the optimal set of hyperparameters for a given machine learning model and dataset, which can significantly improve the performance of the model. 
The library supports several popular machine learning algorithms, including decision trees, random forests, and gradient boosting classifiers. 
The genetic algorithm used in mloptimizer provides an efficient and flexible approach to search for the optimal hyperparameters in a large search space.

## Este fork: paralelización de mloptimizer

Este repositorio es un fork de [mloptimizer](https://github.com/Caparrini/mloptimizer) (A. Caparrini, J. Arroyo; MIT) trabajado para el curso de Programación Paralela (UNI) por Diego Roman, en la rama `perf/fase-0-1`. El objetivo fue acelerar la búsqueda de hiperparámetros midiendo cada paso. Todas las cifras son medidas en un i7-1355U (12 hilos: 2 núcleos de rendimiento con hyperthreading + 8 de eficiencia), casi siempre con 3 semillas. El análisis completo está en [`benchmarks/REPORT.md`](benchmarks/REPORT.md).

**Resultado principal:** la búsqueda con GA sobre un Random Forest en `synth10k` pasa de **94.6 s a 14.0 s (6.7×)** sin perder accuracy en datos reservados.

### Qué se cambió, fase por fase

| Fase | Aporte | Resultado medido |
|---|---|---|
| 0 | Banco de pruebas en `benchmarks/`: afinidad por núcleo físico, speedup, eficiencia, Karp–Flatt y ajuste de Amdahl | Línea base: 12 procesos daban 2.22×, fracción serial f = 0.45 |
| 1 | Correcciones del GA (elitismo, semillas, parada temprana), caché de fitness, historial de poblaciones incremental | Motor del GA 24× más rápido (51.3 → 2.1 ms por generación); 90 → 69 modelos entrenados |
| 2 | `EvaluationEngine`: pool propio, tareas por (individuo, fold), `n_jobs` y sin sobresuscripción de hilos | 2.16× → 3.07× con 12 procesos; f de 0.38 a 0.25 |
| 3 | Interfaz ask/tell con plugins: DE, CMA-ES, PSO, steady-state, (μ+λ), islas y NSGA-II; evaluación asíncrona; multi-fidelidad (`fidelity=`) | Asíncrono −17 %; multi-fidelidad −15 % (GA) y −7 % (DE), con la misma calidad |
| 4 | Extensión C++17/OpenMP opcional (`mloptimizer._native`): paso del GA, métricas, surrogate kNN (`surrogate=True`) y `HistRandomForestClassifier` | Motor del GA 56–177× frente a DEAP; métricas 15–100× frente a sklearn; surrogate −26 % (DE); bosque 3.3–11.7× frente a sklearn |
| 5 | Integración: sin estado global de DEAP, `pyproject.toml` con scikit-build-core, CI con y sin extensión nativa, wheels con cibuildwheel | 374 tests pasan con la extensión y 345 sin ella |
| 6 | Modelo de islas sobre MPI (`mloptimizer.infrastructure.distributed`) con migración asíncrona en anillo | Comunicación < 0.001 % del tiempo; migrar mejora la búsqueda (−5.99 → −1.88 en Rastrigin) |
| 7 | Informe con figuras (`benchmarks/report.py`) y presentación de clase en [`presentacion/`](presentacion/) | — |

Todas las aceleraciones son reproducibles: la misma semilla da el mismo resultado en secuencial y en paralelo, y los kernels nativos dan resultados idénticos con 1 o 12 hilos.

### Experimentos con datos reales

| Experimento | Datos | Resultado |
|---|---|---|
| [`experimento-1`](experimento-1/Results.md) | WDBC (569 filas), réplica de la Tabla 1 del artículo, 10 semillas | Misma calidad, −14 % de evaluaciones, speedup 1.06× (entrenar dura milisegundos) |
| [`experimento-2`](experimento-2/Results.md) | Covertype (10k y 50k filas), 3 semillas | Igual o mejor calidad en test; 1.94× y 1.87× con `HistRandomForestClassifier`, 1.48× con XGBoost; el RF de sklearn con 50k no ahorra tiempo (0.89×) porque el GA visita bosques más grandes y mejores |

### Hasta dónde llega

- **Lo que no aceleró:**
  - **Islas MPI en una sola máquina.** Son más lentas que un pool compartido (199 s con 1 isla, 306 s con 4): cada isla tiene sus propios núcleos y no puede ayudar a la que va atrasada. Tienen sentido entre varias máquinas.
  - **`algorithm="native_ga"` de punta a punta.** Su motor es muy rápido, pero el tiempo está en entrenar modelos.
- **Límites medidos:** con 12 hilos el escalado se queda entre 2.3× y 4.2×, por la CPU híbrida y porque los kernels de métricas están limitados por la memoria (~68 GB/s).
- **No implementado:** CUDA (no había GPU). El DE nativo (`algorithm="native_de"`) acelera la generación de trials pero, igual que `native_ga`, no la búsqueda completa. La CV nativa (`forest_cv`) solo se aplica a `HistRandomForestClassifier` con splitters que formen una partición (KFold, StratifiedKFold).
- **Simplificado:** el segundo objetivo de NSGA-II es un coste calculado sobre el genoma, no el tiempo de entrenamiento medido. `algorithm="ga"` sigue usando DEAP para conservar bit a bit los resultados de la librería original.
- **Sin probar fuera de esta máquina:** MPI entre varias máquinas y los wheels multiplataforma en GitHub Actions.
- **Tests que ya fallaban antes:** 9 tests de la suite original (gráficas con pandas/seaborn y keras) siguen fallando por el entorno.

### Reproducir las mediciones

```bash
pip install -e .                 # compila mloptimizer._native (CMake + C++17; OpenMP opcional)
pip install mpi4py mpich         # solo para el modelo de islas
python benchmarks/bench_search.py --help       # escalado por núcleos (Fases 0–2)
python benchmarks/bench_algorithms.py --help   # algoritmos, multi-fidelidad y surrogate
python benchmarks/bench_native.py --help       # kernels nativos frente a DEAP, sklearn y numpy
python benchmarks/bench_mpi.py --help          # islas MPI
python benchmarks/report.py                    # figuras y tablas de benchmarks/results/report/
```

La presentación se abre con doble clic en [`presentacion/presentacion.html`](presentacion/presentacion.html) (no necesita servidor). Para editarla: `cd presentacion && npm install && npm run dev`.

## Features
- Easy to use
- DEAP-based genetic algorithm ready to use with several machine learning algorithms
- Adaptable to use with any machine learning algorithm that complies with the Scikit-Learn API
- Default hyperparameter ranges
- Default score functions for evaluating the performance of the model
- Reproducibility of results
- Early stopping to prevent overfitting
- Population seeding with known good configurations
- Performance tracking (trials count, optimization time)
- Zero file output mode for cleaner workflows (enabled by default)

## Advanced Features
- Extensible with more machine learning algorithms that comply with the Scikit-Learn API
- Customizable hyperparameter ranges
- Customizable score functions
- Optional mlflow compatibility for tracking the optimization process
- Generation-level MLflow tracking with nested runs
- Responsive Plotly visualizations with WebGL acceleration
- Parallel evaluation per (individual, CV fold) with `n_jobs`, without thread oversubscription
- Alternative search algorithms (Differential Evolution, CMA-ES, PSO, steady-state GA with asynchronous evaluation, (μ+λ), island model, NSGA-II) and a plugin interface for custom ones
- Cheaper searches: multi-fidelity screening (`fidelity=`) and kNN surrogate-assisted screening (`surrogate=True`)
- Optional native C++17/OpenMP extension: GA step, metrics, kNN surrogate and a histogram random forest (`HistRandomForestClassifier`), with the same results for any number of threads
- Distributed island model over MPI (`mpirun`, see the docs)

### Option compatibility

| Option | `algorithm="ga"` | ask/tell algorithms | `async_eval=True` | Needs |
|---|---|---|---|---|
| `n_jobs`, `parallel_granularity` | yes | yes | yes | — |
| `async_eval` | no | `steady_state`, `random` | — | — |
| `fidelity` / `surrogate` | yes | yes | no | — |
| `algorithm="native_ga"` / `"native_de"`, `HistRandomForestClassifier` (native CV) | — | yes | no | compiled extension |
| native metrics | yes | yes | yes | compiled extension (falls back to scikit-learn) |

`MLOPT_NATIVE=0` disables the native extension; everything except `HistRandomForestClassifier` keeps working with the pure-Python reference.

## Installation

It is recommended to create a virtual environment using the `venv` package. 
To learn more about how to use `venv`, 
check out the official Python documentation at 
https://docs.python.org/3/library/venv.html.

```bash
# Create the virtual environment
python -m venv myenv
# Activate the virtual environment
source myenv/bin/activate
```

To install `mloptimizer`, run:

```bash
pip install mloptimizer
```

You can get more information about the package installation at https://pypi.org/project/mloptimizer/.

From source, the native extension is compiled by `scikit-build-core` (needs CMake >= 3.18 and a
C++17 compiler; OpenMP is optional):

```bash
pip install -e .
python -c "import mloptimizer._native as n; print(n.AVAILABLE)"
```


### Quickstart

Here's a simple example of how to optimize hyperparameters in a decision tree classifier using the iris dataset:

```python
from mloptimizer.interfaces import GeneticSearch, HyperparameterSpaceBuilder
from sklearn.tree import DecisionTreeClassifier
from sklearn.datasets import load_iris

# 1) Load the dataset and get the features and target
X, y = load_iris(return_X_y=True)

# 2) Define the hyperparameter space (a default space is provided for some algorithms)
hyperparameter_space = HyperparameterSpaceBuilder.get_default_space(DecisionTreeClassifier)

# 3) Create the optimizer and optimize the classifier
opt = GeneticSearch(
    estimator_class=DecisionTreeClassifier,
    hyperparam_space=hyperparameter_space,
    generations=10,
    population_size=20,
    early_stopping=True,        # Stop early if no improvement
    patience=3,                  # Wait 3 generations
    cv=5,                        # 5-fold cross-validation
    seed=42                      # Reproducibility
)

# 4) Optimize (no files created by default)
opt.fit(X, y)

# Access results
print(f"Best score: {opt.best_estimator_.score(X, y)}")
print(f"Trials evaluated: {opt.n_trials_}")
print(f"Time taken: {opt.optimization_time_:.2f}s")
```
Other algorithms can be used, such as `RandomForestClassifier` or `XGBClassifier` which have a 
default hyperparameter space defined in the library.
Even if the algorithm is not included in the default hyperparameter space, you can define your own hyperparameter space
following the documentation.


More details in the [documentation](http://mloptimizer.readthedocs.io/).

## Examples

Examples can be found in [examples](https://mloptimizer.readthedocs.io/en/master/auto_examples/index.html) on readthedocs.io.

## Dependencies

The following dependencies are used in `mloptimizer`:

* [Deap](https://github.com/DEAP/deap) - Genetic Algorithms
* [XGBoost](https://github.com/dmlc/xgboost) - Gradient boosting framework
* [CatBoost](https://catboost.ai/) - Gradient boosting framework
* [LightGBM](https://lightgbm.readthedocs.io/) - Gradient boosting framework
* [Scikit-Learn](https://github.com/scikit-learn/scikit-learn) - Machine learning algorithms and utilities
* [Plotly](https://plotly.com/python/) - Interactive visualizations
* [Seaborn](https://seaborn.pydata.org/) - Statistical visualizations
* [joblib](https://joblib.readthedocs.io/) - Parallel processing
* [tqdm](https://github.com/tqdm/tqdm) - Progress bars
* [pybind11](https://github.com/pybind/pybind11) and [scikit-build-core](https://scikit-build-core.readthedocs.io) - Native extension (build time)

Optional:
* [Keras](https://keras.io) - Deep learning library
* [mlflow](https://mlflow.org) - Tracking the optimization process
* [mpi4py](https://mpi4py.readthedocs.io) - Distributed island model

## Documentation

The documentation for `mloptimizer` can be found in the project's [wiki](http://mloptimizer.readthedocs.io/)
with examples, classes and methods reference.


## Authors

* **Antonio Caparrini** - *Author* - [caparrini](https://github.com/caparrini)
* **Javier Arroyo Gallardo** - *Author* - [javiag](https://github.com/javiag)

## Citing

If you use `mloptimizer` in a scientific publication, please cite:

> Caparrini, A., & Arroyo, J. (2026). mloptimizer: Genetic algorithm-based hyperparameter optimization for machine learning models in Python. *SoftwareX*, 34, 102567. [doi:10.1016/j.softx.2026.102567](https://doi.org/10.1016/j.softx.2026.102567)

<details>
<summary>BibTeX</summary>

```bibtex
@article{caparrini2026mloptimizer,
  title = {mloptimizer: Genetic algorithm-based hyperparameter optimization for machine learning models in Python},
  author = {Caparrini, Antonio and Arroyo, Javier},
  journal = {SoftwareX},
  volume = {34},
  pages = {102567},
  year = {2026},
  doi = {10.1016/j.softx.2026.102567}
}
```

</details>

## Analytics

![Alt](https://repobeats.axiom.co/api/embed/e971cafaa4d71a2f24df2ede80714b2e2d06901f.svg "Repobeats analytics image")

## License

This project is licensed under the [MIT License](LICENSE).
