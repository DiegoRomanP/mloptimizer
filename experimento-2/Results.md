# Experimento 2: mloptimizer original frente a mloptimizer mejorado en Covertype

## 1. Objetivo

El experimento 1 (WDBC, 569 filas) mostró que la versión mejorada entrena un 14 % menos de modelos
sin perder calidad, pero el tiempo apenas bajó (1.06×). Allí cada entrenamiento duraba
milisegundos, y el tiempo lo dominaban los costes fijos de coordinar procesos.

Este experimento repite la comparación en un escenario donde **entrenar cuesta segundos**. Las
preguntas son: (a) si la versión mejorada mantiene o mejora la calidad; (b) si el speedup crece
cuando crece el coste de cada evaluación; y (c) cuánto aportan el bosque nativo
`HistRandomForestClassifier` (Fase 4d) y la multi-fidelidad (Fase 3).

## 2. Datos

*Forest CoverType* (UCI 31): 581 012 filas, 54 características y 7 clases muy desbalanceadas
(104:1 entre la mayor y la menor). Se usan submuestras estratificadas de **10 000** y **50 000**
filas para la búsqueda y un **test fijo de 10 000 filas** que no se toca durante la búsqueda
(`common.py`).

## 3. Metodología

| Elemento | Valor |
|---|---|
| GA (ambas versiones) | Igual que en el artículo: 20 individuos × 11 generaciones, 1 élite, torneo de 2, `cxpb=0.5`, `mutpb=0.6`, `indpb=0.3`, `use_parallel=True` |
| Validación | `StratifiedKFold(5, shuffle=True, random_state=semilla)`, *balanced accuracy* |
| Modelos | XGBoost con el espacio del artículo; Random Forest con el espacio por defecto de mloptimizer (el mismo en ambas versiones) |
| Semillas | 42, 43 y 44, con las variantes intercaladas por semilla |
| Aislamiento | Cada búsqueda en su propio proceso (`run_search.py`); límite de 3600 s por búsqueda |
| Versiones | Original: commit `3e460da` (`experimento-1/baseline`). Mejorada: `HEAD` (`f7790ed` en la última tanda) |

| Bloque | Variantes |
|---|---|
| RF 10k | Original · RF, Mejorado · RF, Mejorado · HistRF |
| XGB 10k | Original · XGB, Mejorado · XGB |
| RF 50k | Original · RF, Mejorado · RF, Mejorado · HistRF, Mejorado · RF + multi-fidelidad (25 % de filas) |

El speedup es la media geométrica del cociente `t_original / t_mejorado`, pareado por semilla. Se
usa la t de Student pareada (sobre el logaritmo del cociente) porque, con 3 semillas, Wilcoxon no
puede bajar de p = 0.25.

Entorno: i7-1355U (12 hilos), Linux 6.18, Python 3.12.13, scikit-learn 1.5.2, xgboost 3.4.1. Las
búsquedas se ejecutaron en dos tandas: 14 el 2026-11-29 y 13 entre las 01:46 y las 07:27 del
2026-11-30. Ninguna dio error ni llegó al límite de tiempo.

## 4. Resultados

### 4.1 Coste de un entrenamiento (un fold, valores centrales del espacio)

| Modelo | 10 000 filas (s) | 50 000 filas (s) |
|---|---|---|
| HistRF (nativo), 1 hilo | 0.31 | 1.43 |
| RF (sklearn), 1 hilo | 0.99 | 5.52 |
| XGBoost, 1 hilo | 3.23 | 10.21 |
| XGBoost, 12 hilos | 38.84 | 5.90 |

Con 10 000 filas, XGBoost con 12 hilos es **12 veces más lento** que con 1: el coste de sincronizar
los hilos supera al trabajo útil. La versión original no fija los hilos del modelo, y el motor de
la Fase 2 sí (sin sobresuscripción). Eso explica el speedup del bloque XGB.

### 4.2 Resultados por variante (media ± desviación, 3 semillas)

| Bloque | Variante | Bal. acc. CV | Bal. acc. test | F1 macro test | Tiempo (s) | Evaluaciones | s / evaluación |
|---|---|---|---|---|---|---|---|
| RF 10k | Original · RF | 0.6173 ± 0.0214 | 0.6134 ± 0.0107 | 0.6661 | 339 ± 111 | 166.7 | 2.04 |
| RF 10k | Mejorado · RF | 0.6342 ± 0.0084 | 0.6336 ± 0.0074 | 0.6863 | 307 ± 95 | 139.7 | 2.20 |
| RF 10k | **Mejorado · HistRF** | 0.6313 ± 0.0103 | 0.6326 ± 0.0026 | 0.6856 | **170 ± 26** | 138.3 | 1.23 |
| XGB 10k | Original · XGB | 0.6502 ± 0.0058 | 0.6665 ± 0.0023 | 0.7094 | 1130 ± 239 | 177.7 | 6.36 |
| XGB 10k | **Mejorado · XGB** | 0.6520 ± 0.0034 | 0.6667 ± 0.0051 | 0.7078 | **768 ± 192** | 154.3 | 4.98 |
| RF 50k | Original · RF | 0.7737 ± 0.0259 | 0.7688 ± 0.0206 | 0.8119 | 1968 ± 1014 | 166.7 | 11.81 |
| RF 50k | Mejorado · RF | 0.7925 ± 0.0040 | 0.7875 ± 0.0044 | 0.8273 | 2105 ± 559 | 142.0 | 14.83 |
| RF 50k | **Mejorado · HistRF** | 0.7850 ± 0.0023 | 0.7803 ± 0.0047 | 0.8194 | **991 ± 246** | 142.3 | 6.96 |
| RF 50k | Mejorado · RF + multi-fidelidad | 0.7914 ± 0.0042 | 0.7863 ± 0.0064 | 0.8257 | 1556 ± 455 | 135.0 | 11.52 |

Tabla completa en `results/tabla_resultados.csv`. Registro crudo de cada búsqueda en `results/runs.jsonl`.

### 4.3 Speedup y calidad frente a la versión original

| Bloque | Variante | Speedup | IC 95 % | p (tiempo) | Δ evaluaciones | Δ bal. acc. test | p (calidad) |
|---|---|---|---|---|---|---|---|
| RF 10k | Mejorado · RF | 1.11× | 0.38–3.24 | 0.72 | −15.3 % | +0.020 | 0.15 |
| RF 10k | **Mejorado · HistRF** | **1.94×** | 1.23–3.07 | **0.025** | −16.4 % | +0.019 | 0.13 |
| XGB 10k | **Mejorado · XGB** | **1.48×** | 1.11–1.99 | **0.028** | −12.7 % | +0.000 | 0.91 |
| RF 50k | Mejorado · RF | 0.89× | 0.33–2.39 | 0.65 | −13.9 % | +0.019 | 0.29 |
| RF 50k | Mejorado · HistRF | 1.87× | 0.70–4.98 | 0.11 | −13.5 % | +0.012 | 0.34 |
| RF 50k | Mejorado · RF + multi-fidelidad | 1.20× | 0.60–2.41 | 0.38 | −18.0 % | +0.018 | 0.34 |

![Tiempos por bloque](figures/tiempos.png)

![Calidad en test frente a tiempo](figures/calidad_vs_coste.png)

![Convergencia](figures/convergencia.png)

### 4.4 Speedup frente al coste de cada evaluación (experimentos 1 y 2)

| Escenario | s por evaluación (original) | Speedup mejorado |
|---|---|---|
| Exp. 1: WDBC 569 filas, XGB | 0.12 | 1.06× |
| Exp. 2: RF 10k | 2.09 | 1.11× |
| Exp. 2: XGB 10k | 6.36 | 1.48× |
| Exp. 2: RF 50k | 12.22 | 0.89× |

![Speedup frente al coste](figures/speedup_vs_coste.png)

## 5. Discusión

1. **Calidad.** En los 6 casos, la versión mejorada iguala o mejora la *balanced accuracy* en test
   (+0.000 a +0.020). Ninguna diferencia es significativa con 3 semillas, pero el signo es siempre
   el mismo, y la dispersión entre semillas baja mucho: en RF 50k pasa de ±0.0206 a ±0.0044. La
   versión original tuvo una semilla mala (43: 0.745 en test), que la mejorada no tuvo.
2. **Menos entrenamientos.** La caché de fitness evita entre un 13 % y un 18 % de las evaluaciones, y
   todas las configuraciones evaluadas son distintas. La original repite entre el 29 % y el 43 % de ellas.
3. **El bosque nativo es la mejora que más acelera:** 1.94× con 10k filas (significativo,
   p = 0.025) y 1.87× con 50k, con casi la misma calidad que el RF de sklearn (entre −0.001 y −0.007
   en test). Cada evaluación cuesta la mitad (6.96 s frente a 14.83 s con 50k).
4. **XGBoost acelera 1.48× (significativo)** sin cambiar el modelo. La causa es que se evita la
   sobresuscripción de hilos (§4.1), no el algoritmo.
5. **El RF de sklearn no acelera con 50k (0.89×), y no es un fallo de paralelismo.** La versión
   mejorada evalúa menos configuraciones, pero cada una cuesta más (14.83 s frente a 11.81 s). Con
   el elitismo corregido (Fase 1), el GA converge hacia bosques más grandes y mejores, por ejemplo
   143–247 árboles frente a 87 en el mejor individuo. Es decir, gasta el tiempo en modelos que
   puntúan más. El tiempo de una búsqueda depende de qué hiperparámetros visita, y por eso la
   desviación es tan grande (±1014 s en la original).
6. **La multi-fidelidad** con el 25 % de las filas recorta un 18 % de las evaluaciones completas y
   da 1.20× frente a la original con la misma calidad (0.7863 frente a 0.7875 del RF mejorado sin
   multi-fidelidad). Frente al propio RF mejorado, ahorra un 26 % del tiempo (1556 s frente a 2105 s).
7. **Hipótesis del experimento 1.** El speedup crece con el coste por evaluación, de 1.06× a
   1.48×, cuando el modelo tiene la misma forma. El punto RF 50k rompe la tendencia por el efecto
   del punto 5: allí el coste por evaluación no es fijo, sino que lo elige la búsqueda.

## 6. Limitaciones y amenazas a la validez

- **Solo 3 semillas** por variante, por coste (7.8 h de cómputo en total). Los intervalos de
  confianza son anchos y solo dos speedups son significativos.
- **Dos tandas de ejecución.** Las búsquedas de la semilla 42 de RF 50k y las de RF/XGB 10k se
  ejecutaron en otra sesión que las 13 últimas. Las variantes de una misma semilla sí se ejecutaron
  seguidas, así que la comparación pareada no se ve afectada por esto.
- **Coste dependiente de la trayectoria.** El tiempo mide a la vez la implementación y las
  decisiones del GA (punto 5 de la discusión). Para comparar implementaciones de forma aislada, la
  medida correcta son los benchmarks de `benchmarks/`, con una carga fija.
- **Una sola máquina** (portátil con CPU híbrida, 2 P-cores + 8 E-cores). Con más núcleos de
  rendimiento el reparto por fold debería escalar mejor.
- Las búsquedas con `HistRF` usan la granularidad por fold del motor, así que no pasan por la CV
  nativa fusionada (`forest_cv`). Su efecto se mide aparte en `benchmarks/REPORT.md`.

## 7. Conclusión

Cuando entrenar cuesta, la versión mejorada **encuentra modelos iguales o mejores** y de forma
más estable entre semillas. Además, es **entre 1.5× y 1.9× más rápida** en tres de los seis casos:
con el bosque nativo y con XGBoost sin sobresuscripción. Con el RF de sklearn sobre 50k filas no
ahorra tiempo, porque invierte lo que ahorra en evaluar bosques más grandes y mejores. La
multi-fidelidad recupera parte de ese tiempo sin perder calidad.

## 8. Cómo reproducir

```bash
cd experimento-2
python run_all.py                       # 27 búsquedas, reanudable (results/runs.jsonl)
jupyter nbconvert --to notebook --execute --inplace experimento_2.ipynb   # tablas y figuras
```
