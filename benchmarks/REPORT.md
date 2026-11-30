# Informe de rendimiento: paralelización de mloptimizer (Fases 0–7)

Máquina: Intel Core i7-1355U (híbrido: 2 P-cores con hyperthreading + 8 E-cores = 12 hilos),
Python 3.12, una sola máquina. Cada configuración se ejecuta en su propio proceso, fijado a los
`p` primeros núcleos físicos (`cpu_order()`), y casi todas con 3 semillas. Las figuras y tablas se
regeneran con `python benchmarks/report.py` (salida en `results/report/`, tablas en `tables.md`).

> Advertencia de medida: en este portátil el turbo y la temperatura cambian el tiempo de una misma
> configuración entre un 10 y un 30 %, y cada semilla explora hiperparámetros distintos, con
> costes de entrenamiento que varían mucho (`n_estimators` entre 5 y 250). Por eso se muestran
> medias con su desviación y se comparan siempre configuraciones medidas en la misma tanda.

## Resumen por nivel

| Nivel | Qué cambia | Resultado medido |
|---|---|---|
| Fase 1: correcciones y caché | Bugs del GA, caché de fitness, `population_2_df` incremental | Motor GA: 51.3 → 2.1 ms por generación (d=20, 200 generaciones, **24×**; antes crecía O(G²)). Menos entrenamientos: 90 → 69 evaluaciones con el mismo presupuesto. |
| Fase 2: paralelismo por fold | Pool loky propio, tarea = (individuo, fold), sin sobresuscripción de hilos | RF breast_cancer con 12 procesos: S = 3.07 por fold frente a 2.16 por individuo. 26.8 → 19.0 s (**1.4×**). Fracción serial de Amdahl: 0.38 → 0.25. |
| Fase 3: ask/tell y asincronía | DE, CMA-ES, PSO, steady-state, (μ+λ), islas, NSGA-II, evaluación asíncrona | steady_state asíncrono: 18.6 → 15.3 s (−17 %). Calidad de los algoritmos en breast_cancer entre 0.963 y 0.967 (diferencias no significativas). |
| Fase 3: multi-fidelidad | Cribar con el 25 % de las filas y entrenar del todo solo el mejor tercio | synth10k: GA −15 %, DE −7 %, sin pérdida en test. En breast_cancer (569 filas) no compensa. |
| Fase 4a: motor GA nativo | `ga_next` en C++/OpenMP con RNG basado en contador | **56–73×** frente a DEAP con 1 hilo, hasta **177×** con hilos. Población idéntica con cualquier número de hilos. |
| Fase 4b: métricas nativas | accuracy/MSE con reducciones OpenMP | 15–100× frente a sklearn (10⁷ filas: 237 → 2.3 ms). |
| Fase 4c: surrogate kNN | Cribar con un kNN sobre lo ya evaluado | synth10k: GA −12 %, DE **−26 %**, misma accuracy en test. |
| Fase 4d: bosque por histogramas | `HistRandomForestClassifier` en C++/OpenMP | Entrenamiento **3.3–11.7×** más rápido que el RF de sklearn con los mismos hilos e igual accuracy. GeneticSearch en synth10k: 94.6 → 14.0 s (**6.7×**). |
| Fase 4a: DE nativo | `de_next` en C++/OpenMP (`algorithm="native_de"`), RNG por trial | 10⁴ trials: 3419 → 0.57 ms con 1 hilo y 0.084 ms con 12. 10⁵ trials: 11.1 → 1.8 ms de 1 a 12 hilos (**6.1×**). Trials idénticos con cualquier número de hilos. |
| Fase 4b: CV nativa del bosque | `forest_cv`: los k·T árboles en una sola región OpenMP, binning una vez | CV de 5 folds frente a un fit nativo por fold: **1.05–1.52×**, con más ganancia cuantos más hilos. Accuracy igual (±0.002). |
| Fase 6: islas MPI | Una isla por rank, migración asíncrona en anillo | Comunicación < 0.001 % del tiempo con RF. En una sola máquina **no** acelera (ver abajo). La migración mejora la calidad frente a islas aisladas. |
| Fase 4e: CUDA | — | No se hizo: la máquina no tiene GPU ni nvcc. |

## Figura 1: escalado por nivel

![Escalado](results/report/fig1_scaling.png)

El paralelismo por individuo se queda en S ≈ 2.2 con 12 procesos. La barrera de generación deja
núcleos ociosos mientras se entrena el RF más caro. Con tareas por fold hay 5 veces más tareas y
más pequeñas, que reparten mejor la carga: S = 3.07 y la fracción serial de Amdahl baja de 0.38 a
0.25. La métrica de Karp–Flatt se mantiene constante (≈ 0.25) al crecer p. Eso indica una parte
serial fija (padre, barrera, refit final) y no sobrecoste de comunicación. Con DecisionTree
(≈ 1 ms por entrenamiento) el paralelismo empeora el tiempo (S < 1): el coste de enviar tareas
supera al de calcularlas.

## Figura 2: paso de variación del GA

![GA nativo](results/report/fig2_native_ga.png)

Un solo hilo nativo ya es entre 56 y 73 veces más rápido que DEAP: listas de Python, `deepcopy` por
individuo y un `random()` por gen contra arrays contiguos `int32`. Con N = 100 los hilos
empeoran el tiempo, porque arrancar la región paralela cuesta más que el trabajo. Con N ≥ 1000
compensan.

## Figura 3: escalado con hilos de los kernels nativos

![Hilos](results/report/fig3_threads.png)

El escalado se aplana hacia S ≈ 2.3–4.2 con 12 hilos por dos razones:
- **CPU híbrida.** A partir del 3.er hilo entran los E-cores, más lentos, y los hilos 11–12 son
  hyperthreads de los P-cores.
- **Kernels limitados por memoria.** Las métricas con 10⁷ filas llegan a ~68 GB/s con 12 hilos,
  cerca del ancho de banda de la RAM del equipo. Con 10⁵ filas (1.6 MB, caben en caché) se alcanzan
  127 GB/s (tabla en `tables.md`).

El bosque nativo y el de sklearn escalan parecido (≈ 4.2 y 4.1). La ventaja del nativo viene del
algoritmo (histogramas en lugar de ordenar en cada nodo), no de usar mejor los hilos.

## Figura 4: calidad frente a tiempo

![Calidad y tiempo](results/report/fig4_quality_time.png)

En synth10k (RF, 12 CPUs, 3 semillas; GA y DE con 6 corridas) todas las configuraciones dan entre
0.951 y 0.956 de accuracy en el 25 % reservado, y las barras de error se solapan. **Ninguna
aceleración empeora la búsqueda de forma medible.** El tiempo sí cambia mucho:
- **Bosque nativo (`HistRandomForestClassifier`)**: el mayor salto, porque abarata cada
  evaluación, que es donde se va casi todo el tiempo.
- **Surrogate y multi-fidelidad**: evitan entrenamientos completos. Ganan más con DE, que evalúa
  120 genomas, que con GA, que con caché y élites solo entrena ~70.
- **`native_ga`**: no acelera de punta a punta. Su paso de GA cuesta 0.01 ms frente a ~1 s por
  entrenamiento. Además usa otro RNG, así que explora otras regiones (otros `n_estimators`), y de ahí
  su variabilidad. El motor nativo solo importa cuando la fitness es barata (Figura 2).

## Figura 5: modelo de islas sobre MPI

![MPI](results/report/fig5_mpi.png)

**Escalado (izquierda).** Con el presupuesto total fijo y los 12 núcleos repartidos entre las
islas, 2 y 4 islas tardan **más** que una sola (199 → 271 → 306 s). Cada isla tiene su propio pool:
cuando una termina su generación, sus núcleos no pueden ayudar a otra que va atrasada. El tiempo
total lo marca la isla a la que le tocaron los modelos más caros. Un único pool de 12 procesos
reparte esa carga solo. La comunicación cuesta ~0.5 ms en total por rank, menos del 0.001 % del
tiempo, así que **el cuello de botella no es MPI sino el desequilibrio de carga**. El modelo de
islas tiene sentido entre nodos de un cluster, con un pool por nodo, donde un pool compartido no es
posible. Con esta comunicación tan barata, se espera una escala casi lineal en número de nodos
mientras domine el entrenamiento.

**Migración (derecha).** Rastrigin, d=10, 4 islas, 100 generaciones, 8 semillas:
- **Islas aisladas** (sin comunicación): −5.99 ± 1.46.
- **Migrar en cada generación** mejora a −2.76 con 1 migrante y a **−1.88 ± 0.35** con 5.
- **Migrar cada 5 o 20 generaciones** se queda en −3.0 a −3.3.

Aquí la fitness es tan barata que la comunicación sí se nota: es el 3.6 % del tiempo al migrar en
cada generación con 5 migrantes, y el 0.4 % cada 20. Es el compromiso clásico entre más
intercambio (mejor convergencia) y más coste de comunicar.

## DE nativo y CV nativa del bosque

`python benchmarks/bench_native.py --parts de cv --threads 1 2 4 6 8 12`
(CSV en `results/phase4/native_de.csv` y `native_cv.csv`).

**DE (`de_next`), ms por generación de N trials, d = 20:**

| N | Python (`"de"`) | nativo 1 hilo | nativo 12 hilos |
|---|---|---|---|
| 10² | 1.69 | 0.007 | 0.027 |
| 10³ | 46.3 | 0.038 | 0.018 |
| 10⁴ | 3419 | 0.571 | 0.084 |
| 10⁵ | — | 11.13 | 1.81 |

El DE en Python crece como O(N²): por cada trial arma la lista de los otros N−1 índices. El
nativo elige r1, r2, r3 por rechazo, en O(1). Con 10² trials, los hilos no compensan su coste de
arranque. Igual que `native_ga`, **no acelera la búsqueda completa**: generar trials cuesta
microsegundos y entrenar un modelo, segundos.

**CV de 5 folds de `HistRandomForestClassifier` (50 árboles), segundos:**

| n | hilos | un fit por fold | `forest_cv` | ganancia |
|---|---|---|---|---|
| 10 000 | 1 | 0.954 | 0.862 | 1.11× |
| 10 000 | 12 | 0.300 | 0.197 | 1.52× |
| 50 000 | 1 | 4.025 | 3.827 | 1.05× |
| 50 000 | 12 | 1.371 | 1.106 | 1.24× |

La ganancia viene de dos fuentes: el binning por cuantiles se hace una sola vez en lugar de k, y
los k·T árboles se reparten en una sola región OpenMP. Lo segundo pesa más con más hilos, porque
5 regiones de 50 árboles dejan hilos ociosos al final de cada fold. Con 1 hilo solo queda el
ahorro del binning. El escalado de 1 a 12 hilos sube de 3.2× a 4.4× con n = 10 000. La accuracy
media de CV coincide (0.950 frente a 0.953 y 0.971 frente a 0.970): el binning global solo
cambia los cuantiles, no usa las etiquetas. Con 2000 filas, una prueba previa dio 2.3×, porque
allí el coste fijo por fold pesa más.

## Validación con datos reales (experimento 2)

Búsqueda completa del artículo (GA 20×11, CV de 5 folds) en Covertype, versión original frente a
la mejorada, 3 semillas. Detalle en [`experimento-2/Results.md`](../experimento-2/Results.md).

| Bloque | Variante | Speedup | Δ bal. acc. test |
|---|---|---|---|
| RF 10k | RF / HistRF | 1.11× / **1.94×** (p = 0.025) | +0.020 / +0.019 |
| XGB 10k | XGB | **1.48×** (p = 0.028) | +0.000 |
| RF 50k | RF / HistRF / RF + multi-fidelidad | 0.89× / 1.87× / 1.20× | +0.019 / +0.012 / +0.018 |

Confirma en un caso de uso real lo medido con carga fija: el bosque por histogramas es lo que más
acelera, y fijar los hilos del modelo evita la sobresuscripción de XGBoost. El RF de sklearn con
50k filas no acelera porque el GA corregido converge a bosques más grandes (14.8 s por evaluación
frente a 11.8 s), que son también mejores.

## Reproducibilidad y verificación

- **Mismo resultado en secuencial y en paralelo.** La misma semilla da los mismos `best_params_`
  con `n_jobs=1` y con `n_jobs>1`, tanto por fold como por individuo (tests de la Fase 2).
- **Mismo resultado con cualquier número de hilos.** `ga_next`, el bosque y kNN dan resultados
  idénticos bit a bit con 1, 2 u 12 hilos, gracias al RNG SplitMix64 por (semilla, generación,
  índice). El fallback en Python reproduce `ga_next` bit a bit.
- **Paridad con sklearn.** Métricas nativas iguales a sklearn hasta 1e-12.
- **Tests.** La suite completa pasa con `MLOPT_NATIVE=1` (374 tests) y `MLOPT_NATIVE=0` (345 + 2
  omitidos). Los 9 fallos restantes ya existían antes de este trabajo: pandas `mode.use_inf_as_na`
  en seaborn/plots y keras.

## Cómo reproducir

```bash
pip install -e .                       # compila mloptimizer._native (CMake + C++17 + OpenMP)
pip install mpi4py mpich               # solo para la Fase 6
python benchmarks/bench_search.py ...  # Fases 0–2 (ver cabecera de cada script)
python benchmarks/bench_algorithms.py --estimator rf --dataset synth10k --algorithms ga ga+mf ga+sur de de+mf de+sur --holdout 0.25
python benchmarks/bench_native.py --parts ga metrics knn forest
python benchmarks/bench_mpi.py --parts scaling migration
python benchmarks/report.py
```

## Pendiente y límites

- **CUDA (4e):** no hay GPU en la máquina de pruebas.
- **NSGA-II:** su segundo objetivo es un coste calculado sobre el genoma, no el tiempo de
  entrenamiento medido. Medirlo exigiría que el evaluador devolviera fitness con varios valores.
- **GA clásico (`algorithm="ga"`):** sigue con DEAP para conservar bit a bit los resultados de la
  librería original. `native_ga` es su equivalente ask/tell.
- **Fuera de esta máquina:** los wheels multiplataforma (cibuildwheel) y el MPI entre varios nodos
  no se han probado.
