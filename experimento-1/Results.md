# Experimento 1: mloptimizer original frente a mloptimizer mejorado en Breast Cancer Wisconsin

## 1. Objetivo

En el artículo de la librería (Caparrini & Arroyo, *mloptimizer*, SoftwareX 34 (2026) 102567, §3 y
Tabla 1), los autores comparan la búsqueda genética de mloptimizer con Grid Search, Random Search y
optimización bayesiana sobre el dataset Breast Cancer Wisconsin. Este experimento:

1. **reproduce** esa comparación con el mismo protocolo, y
2. **mide el efecto de las modificaciones de este fork** al ejecutar la misma búsqueda con la librería
   original (commit `3e460da`, la última versión upstream antes de este trabajo) y con la librería
   modificada (commit `c714f5e`, rama `perf/fase-0-1`).

Las preguntas son tres: (a) si la versión mejorada consigue la misma calidad de modelo; (b) si lo hace
con menos coste (tiempo y entrenamientos); y (c) si las conclusiones del artículo se mantienen al
repetir el experimento con varias semillas.

## 2. Datos

*Breast Cancer Wisconsin (Diagnostic)* (WDBC): 569 muestras, 30 características numéricas sin valores
faltantes, 2 clases (212 malignos = clase 0, 357 benignos = clase 1; desbalance 1.68:1). Es el mismo
conjunto que publican Kaggle (`uciml/breast-cancer-wisconsin-data`) y UCI (dataset 17), y el que trae
scikit-learn como `load_breast_cancer`, que es el que usa el notebook del artículo. Se guardó una copia
en `data/wdbc.csv`.

> **Aviso sobre las fuentes.** El enlace `archive.ics.uci.edu/dataset/14/breast+cancer` corresponde a
> otro conjunto (286 casos de recurrencia del Instituto de Oncología de Ljubljana, con atributos
> categóricos) y **no** es el del artículo. Además, la referencia [21] del artículo cita la versión
> *original* de Wisconsin (699 casos, 9 atributos), pero el código del experimento usa la versión
> *diagnóstica* (WDBC). Aquí se sigue el código, porque es lo que produjo la Tabla 1.

## 3. Metodología

### 3.1 Protocolo común (idéntico al notebook del artículo)

| Elemento | Valor |
|---|---|
| Modelo | `XGBClassifier` |
| Espacio de búsqueda | `colsample_bytree` [0.3, 1.0], `gamma` [0, 20], `learning_rate` [0.001, 0.1], `max_depth` [2, 20], `n_estimators` [100, 500], `subsample` [0.7, 1.0] |
| Validación | `StratifiedKFold(n_splits=5, shuffle=True, random_state=semilla)` |
| Métrica | *balanced accuracy* |
| GA (ambas versiones) | 20 individuos × 11 generaciones, 1 élite, torneo de 2, `cxpb=0.5`, `mutpb=0.6`, `indpb=0.3`, `use_parallel=True`, sin early stopping |
| Grid Search | rejilla de 3·3·3·2·2·2 = 216 puntos, `n_jobs=-1` |
| Random Search | 200 iteraciones, `n_jobs=-1` |
| Bayesiana | TPE de hyperopt, 200 evaluaciones, CV con `n_jobs=-1` |

### 3.2 Variantes comparadas

| Variante | Descripción |
|---|---|
| **GA original** | `GeneticSearch` del commit `3e460da`, extraído en `baseline/` con `git archive` |
| **GA mejorado** | `GeneticSearch` de `HEAD`, con la configuración por defecto (sin cambiar ningún parámetro de usuario) |
| Grid, Random, Bayes | Referencias externas (scikit-learn 1.5.2, hyperopt 0.3.0), iguales que en el artículo |

Las dos versiones de mloptimizer comparten el nombre de paquete, así que cada búsqueda genética se
ejecuta en un proceso aparte (`run_ga.py`), que comprueba con un `assert` qué versión ha importado. La
instalación editable de scikit-build-core redirige `import mloptimizer` a `HEAD` aunque se cambie
`sys.path`; para la versión original se quita ese *finder* antes de importar.

### 3.3 Diseño experimental

* **Experimento A (réplica de la Tabla 1):** búsqueda con CV sobre las 569 filas, como en el artículo.
  10 semillas (42–51) por método. La semilla 42 es la configuración exacta del artículo.
* **Experimento B (generalización):** partición estratificada fija 80/20 (455/114 filas,
  `random_state=0`). Cada método busca con CV sobre el 80 % y el mejor modelo, reentrenado sobre ese
  80 %, se evalúa una sola vez en el 20 % de test. 5 semillas (42–46).
* Los métodos se ejecutan **intercalados por semilla** (para cada semilla, los cinco métodos seguidos),
  así la deriva térmica del portátil afecta a todos por igual.
* **Tiempo:** tiempo de pared de `fit()` (búsqueda + reentrenamiento final), medido igual en todos los
  métodos.
* **Evaluaciones:** número de configuraciones entrenadas con CV completa (`n_trials_` en mloptimizer).
* **Pruebas estadísticas:** Wilcoxon de rangos con signo, pareado por semilla y bilateral, para
  GA original frente a GA mejorado; Friedman para los cinco métodos. *Speedup* = media geométrica de
  `t_original / t_mejorado` con intervalo bootstrap del 95 %.

### 3.4 Entorno

Intel Core i7-1355U (2 P-cores + 8 E-cores, 12 hilos), Linux 6.18, Python 3.12.13, scikit-learn 1.5.2,
xgboost 3.4.1, hyperopt 0.3.0, perfil de energía *performance*. **El equipo estaba con batería**, lo
que aumenta la variabilidad de los tiempos (turbo y temperatura). Por eso se muestran medias con
desviación estándar y no se comparan ejecuciones sueltas.

## 4. Resultados

### 4.1 Experimento A: réplica de la Tabla 1 (10 semillas)

| Método | Balanced acc. CV | Tiempo (s) | Evaluaciones | s/evaluación | Artículo: acc / s / evals |
|---|---|---|---|---|---|
| GA original | 0.9687 ± 0.0054 | 21.70 ± 4.78 | 179.5 | 0.121 | 0.9690 / 25.89 / 196 |
| **GA mejorado** | **0.9700 ± 0.0042** | **20.45 ± 4.62** | **154.4** | 0.132 | — |
| Grid | 0.9715 ± 0.0046 | 18.64 ± 0.99 | 216 | 0.086 | 0.9666 / 24.69 / 216 |
| Random | 0.9671 ± 0.0044 | 14.40 ± 0.40 | 200 | 0.072 | 0.9639 / 18.29 / 200 |
| Bayes | 0.9704 ± 0.0048 | 25.70 ± 3.43 | 200 | 0.129 | 0.9704 / 32.39 / 200 |

**Fidelidad de la réplica.** Con la semilla 42, el GA original hace **exactamente 196 evaluaciones,
igual que la Tabla 1**, y obtiene 0.9675 (artículo: 0.9690). Las balanced accuracy de todos los
métodos caen en el rango del artículo (0.963–0.972). Los tiempos son entre un 20 % y un 25 % menores
que los publicados, pero con el mismo orden: Random es el más rápido y Bayes el más lento. La
diferencia de tiempos es atribuible a otro hardware.

**GA original frente a GA mejorado (pareado por semilla):**

| Métrica | Original | Mejorado | Cambio | Semillas (más alto / igual / más bajo) | p (Wilcoxon) |
|---|---|---|---|---|---|
| Evaluaciones | 179.5 | 154.4 | **−14.0 %** | 1 / 0 / 9 | **0.006** |
| Evaluaciones repetidas (configuración ya vista) | 59.9 | **0** | −100 % | — | — |
| Configuraciones distintas exploradas | 119.6 | 154.4 | **+29 %** | — | — |
| Tiempo de `fit()` (s) | 21.70 | 20.45 | −5.8 % | 3 / 0 / 7 | 0.375 |
| Balanced acc. CV | 0.9687 | 0.9700 | +0.0013 | 4 / 1 / 5 | 0.590 |

*Speedup* de tiempo: **1.06×** (IC 95 %: 0.94–1.19; rango por semilla 0.70–1.38).

![Tiempo y calidad](figures/A_tiempo_calidad.png)

![Convergencia y evaluaciones](figures/A_convergencia_evaluaciones.png)

**Comparación entre los cinco métodos (Friedman sobre `best_cv`):** χ² = 20.47, p = 0.0004. Rango medio
(1 = mejor): Grid 1.40, Bayes 2.55, GA mejorado 3.15, GA original 3.60, Random 4.30. Las diferencias
son **estadísticamente detectables pero muy pequeñas**: 0.0044 entre el mejor y el peor método, menos
que la desviación entre semillas de un mismo método (≈ 0.005).

![Calidad frente a coste](figures/A_pareto.png)

### 4.2 Experimento B: generalización en test (holdout 80/20, 5 semillas)

| Método | Bal. acc. CV | Bal. acc. test | Accuracy test | F1 test | ROC-AUC test | Tiempo (s) | Evals |
|---|---|---|---|---|---|---|---|
| GA original | 0.9675 ± 0.0032 | 0.9581 ± 0.0038 | 0.9596 | 0.9679 | 0.9863 | 19.61 ± 1.26 | 171.8 |
| GA mejorado | 0.9684 ± 0.0053 | 0.9544 ± 0.0088 | 0.9561 | 0.9651 | 0.9839 | 18.15 ± 4.32 | 159.6 |
| Grid | 0.9673 ± 0.0053 | 0.9581 ± 0.0038 | 0.9596 | 0.9679 | 0.9862 | 15.93 ± 0.10 | 216 |
| Random | 0.9661 ± 0.0050 | 0.9581 ± 0.0038 | 0.9596 | 0.9679 | 0.9845 | 12.47 ± 0.25 | 200 |
| Bayes | 0.9642 ± 0.0041 | 0.9567 ± 0.0031 | 0.9579 | 0.9665 | 0.9846 | 24.74 ± 1.77 | 200 |

GA original frente a mejorado: tiempo −7.4 % (p = 0.63), evaluaciones −7.1 % (p = 0.25), balanced
accuracy en test −0.0038 (p = 0.50; misma cifra en 3 de 5 semillas). *Speedup* 1.10× (IC 95 %:
0.93–1.29). Ninguna diferencia es significativa con 5 semillas.

![CV frente a test](figures/B_cv_vs_test.png)

El test tiene 114 filas, así que la balanced accuracy en test solo puede tomar unos pocos valores: un
error más o menos la mueve entre 0.007 y 0.012. Casi todas las búsquedas dan 0.9554 o 0.9623, que
corresponden a 4 o 5 errores. La caída media del GA mejorado (−0.0038) se debe a una sola semilla
(43: 0.9415, uno o dos errores más). El score de CV de la búsqueda es **optimista** en todos los métodos:
supera al de test en entre 0.007 y 0.014. Es el sesgo esperable al quedarse con el máximo de ~200
estimaciones con ruido, y la Tabla 1 del artículo no lo refleja.

## 5. Discusión

**1. La mejora medible es de eficiencia algorítmica, no de tiempo de pared.** La versión original
**vuelve a entrenar configuraciones que ya había evaluado**: de media 60 por búsqueda (un 33 % de sus
evaluaciones), porque DEAP solo conserva el fitness de los individuos que no cambian y los
descendientes que coinciden con un individuo anterior se evalúan de nuevo. La caché de fitness de la
versión mejorada (Fase 1) elimina esas repeticiones del todo: 0 de 154. Al haber corregido además el
reinicio del generador aleatorio, la versión mejorada explora **un 29 % más de configuraciones
distintas con un 14 % menos de entrenamientos**. El efecto es consistente (9 de 10 semillas,
p = 0.006). La curva de convergencia muestra que, a partir de la generación 4, el mejor individuo
medio del GA mejorado está siempre por encima del original. La diferencia final (+0.0013) no es
significativa.

**2. En este problema, menos evaluaciones no se traducen en menos tiempo.** El tiempo baja solo un
5.8 % (no significativo) y el coste por evaluación sube (0.121 → 0.132 s). WDBC es muy pequeño: un fit
de XGBoost sobre ~455 filas dura decenas de milisegundos, de modo que el tiempo total lo dominan costes
fijos que no dependen del número de evaluaciones. Esos costes son el arranque del pool de procesos, la
serialización del estado, la barrera de sincronización al final de cada generación (20 individuos para
12 hilos deja núcleos ociosos) y la sobresuscripción de hilos de XGBoost. Es la misma situación que
`benchmarks/REPORT.md` describe para DecisionTree: cuando la tarea es muy barata, la parte serial y la
de coordinación dominan (Amdahl). Las aceleraciones grandes del fork (paralelismo por fold, bosque
nativo, multi-fidelidad) se miden con modelos y datos más costosos (RF, `synth10k`), no en este
escenario.

**3. La calidad del modelo se mantiene.** Ni en CV (A: +0.0013, p = 0.59) ni en test
(B: −0.0038, p = 0.50) hay diferencias significativas entre versiones. Las modificaciones no degradan
el resultado de la optimización.

**4. Las conclusiones del artículo se mantienen, con un matiz.** Con 10 semillas, todos los métodos
alcanzan una precisión comparable, como afirma el artículo. Pero el orden de la Tabla 1 (GA por encima
de Grid y Random) **no es robusto**: depende de la semilla. En la media, Grid es el que mejor score de
CV obtiene y Random el más rápido. En test, Grid, Random y GA original empatan (0.9581). Con un solo
experimento, como en la Tabla 1, no se puede ordenar a los métodos con este dataset.

## 6. Limitaciones y amenazas a la validez

* **Variabilidad del hardware:** portátil con CPU híbrida y funcionando con batería. La desviación del
  tiempo del GA (±4.7 s) es mayor que la diferencia entre versiones (1.3 s). Para afirmar o descartar
  un *speedup* del 5 % harían falta más semillas o un equipo con frecuencia fija.
* **Test pequeño:** 114 filas no permiten distinguir diferencias menores que un error de
  clasificación.
* **Un solo dataset y un solo modelo**, como en el artículo. Los resultados no se extienden a
  problemas con entrenamientos más caros, donde las mejoras de paralelismo sí pesan.
* **Modo secuencial (observación fuera del diseño, una sola ejecución con la semilla 42):** con
  `use_parallel=False` el GA original tardó 396 s (196 evaluaciones) y el mejorado 535 s (163
  evaluaciones). No se repitió ni se analizó: el modo secuencial no es la configuración del artículo.
  Queda **pendiente investigar** si es ruido o una regresión real del camino secuencial, por ejemplo
  en cómo usa los hilos XGBoost dentro del proceso principal.

## 7. Conclusión

Con el protocolo del artículo, la versión mejorada de mloptimizer **obtiene la misma calidad** de
hiperparámetros que la original (sin diferencias significativas, ni en CV ni en test), **entrena un
14 % menos de modelos** (p = 0.006), **no repite ninguna evaluación** (la original desperdicia un tercio
de su presupuesto en repeticiones) y **explora un 29 % más del espacio**. En tiempo de pared la mejora
es pequeña (1.06×) y no significativa en este dataset, porque el coste está dominado por la
coordinación paralela y no por el entrenamiento. La réplica confirma la conclusión del artículo de que
todos los métodos alcanzan una precisión comparable, pero muestra que la ordenación de la Tabla 1 no es
estable entre semillas.

## 8. Reproducción

```bash
cd experimento-1
# baseline/ no está en git: se extrae del commit original (también lo usa experimento-2)
mkdir -p baseline && git -C .. archive 3e460da mloptimizer ':!mloptimizer/test' | tar -x -C baseline
# Notebook completo (≈ 25 min): regenera results/ y figures/
../.venv/bin/jupyter nbconvert --to notebook --execute --inplace experimento_1.ipynb
# Una búsqueda genética suelta con cualquiera de las dos versiones
../.venv/bin/python run_ga.py --impl baseline --seed 42   # librería original (3e460da)
../.venv/bin/python run_ga.py --impl current  --seed 42   # librería mejorada (HEAD)
```

Dependencias añadidas al `.venv` para el experimento: `hyperopt`, `nbclient`, `nbconvert`, `ipykernel`.

| Archivo | Contenido |
|---|---|
| `experimento_1.ipynb` | Notebook ejecutado con todas las salidas |
| `run_ga.py` | Ejecuta una `GeneticSearch` con la versión indicada, en un proceso aislado |
| `common.py` | Carga de datos, partición holdout y métricas de test |
| `baseline/` | Código de mloptimizer en el commit `3e460da` (sin tests) |
| `data/wdbc.csv` | Dataset WDBC |
| `results/experimento_{A,B}.json` | Registro crudo de cada búsqueda (scores, tiempos, curvas, mejores hiperparámetros) |
| `results/tabla_*.csv`, `results/tests_*.csv` | Tablas resumen y pruebas estadísticas |
| `figures/*.png` | Figuras del informe |
