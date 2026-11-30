# Algoritmos de búsqueda en mloptimizer

Esta guía explica desde cero los algoritmos que tiene el fork, cuáles quedan fuera y cuáles se podrían agregar.

Una aclaración para la exposición: **no todos son algoritmos genéticos**.
Solo el GA original, steady-state, (μ+λ), islas, `native_ga` y NSGA-II lo son en sentido estricto.
Evolución diferencial y CMA-ES son **algoritmos evolutivos** de otra familia, PSO es **inteligencia de enjambre** y la búsqueda aleatoria es la **línea base**.
Todos comparten la misma interfaz `ask / tell` y se eligen con `GeneticSearch(..., algorithm="nombre")`.

Fuentes en el código:
- `mloptimizer/domain/optimization/genetic_algorithm.py`: el GA original.
- `mloptimizer/domain/optimization/algorithms/builtin.py`: el resto.
- `mloptimizer/infrastructure/distributed/`: las islas con MPI.
- `src/native/`: el GA en C++ con OpenMP.

---

## 0. Conceptos base

**Problema.** Se buscan los hiperparámetros de un modelo, por ejemplo `n_estimators`, `max_depth` y `min_samples_split` de un Random Forest, que maximizan la accuracy en validación cruzada.

**Genoma (individuo).** Es una lista de enteros, **un gen por hiperparámetro**, y cada gen está acotado por `[low, high]`.
Los hiperparámetros que no son enteros se escalan; un float se guarda como entero y se divide al decodificar.
Ejemplo: `[150, 12, 4]` significa 150 árboles, profundidad 12 y `min_samples_split` 4.

**Fitness.** Es la puntuación del genoma: se entrena el modelo con esos hiperparámetros y se mide con CV.
Es lo **caro**: alrededor de 1 s por modelo, frente a ~0.01 ms del paso del algoritmo.
Por eso, por Amdahl, lo que se paraleliza es la evaluación.

**Espacio normalizado.** Los algoritmos continuos (DE, PSO, CMA-ES, random) trabajan en `[0, 1]^d`.
`_decode` lleva cada punto a enteros dentro de los límites: `low + u·(high − low)`, redondeado.

**ask / tell.** El algoritmo solo propone (`ask(n)`: "dame n genomas") y aprende (`tell(genomas, fitness)`).
El runner común pone la caché, el pool paralelo, la parada temprana y el registro.

**Operadores genéticos que usa el proyecto:**

| Operador | Qué hace |
|---|---|
| **Selección por torneo** (`tournsize=3`) | Toma 3 individuos al azar y gana el de mejor fitness. Favorece a los buenos sin eliminar la diversidad. |
| **Cruce en dos puntos** (`cxTwoPoint`) | Elige dos cortes i < j y el hijo toma del otro padre el tramo `[i, j)`. Ej.: `[1,2,3,4,5]` × `[a,b,c,d,e]`, cortes 1 y 3 → `[1,b,c,4,5]`. |
| **Mutación gaussiana entera** (`mutGaussianInt`) | Cada gen, con probabilidad `indpb`, se desplaza con un ruido normal de σ = 30 % de su rango; se redondea, se recorta al rango y, si sale 0, se fuerza ±1. |
| **Elitismo** (`n_elites`) | Los mejores pasan intactos a la siguiente generación, así que el mejor nunca se pierde. |

---

## 1. Algoritmos implementados

### 1.1 GA generacional original (`"ga"`)

Es el algoritmo genético clásico (Holland, 1975) y el que traía el proyecto, sobre DEAP.

1. Se crea una **población inicial** aleatoria de N genomas y se evalúa.
2. En cada generación:
   - se copian los **élites**;
   - se **seleccionan** padres por torneo;
   - con probabilidad `cxpb` se **cruzan** (dos puntos) y con probabilidad `mutpb` se **mutan** (gaussiana);
   - se **evalúan** los hijos, todos a la vez, y esa es la parte paralela;
   - la nueva población reemplaza a la anterior **completa**.
3. Termina después de G generaciones o por parada temprana.

**Rasgo paralelo:** cada generación termina en una **barrera**. Hasta que no se evalúa el último individuo no empieza la siguiente.
Es el desbalance que mostró el Gantt; se atacó repartiendo por fold.

### 1.2 GA de estado estacionario (`"steady_state"`)

En lugar de reemplazar toda la población, **cada hijo nuevo compite con el peor**. Si es mejor, lo reemplaza.

1. Se llena la población con genomas aleatorios.
2. Para cada resultado que llega: si la población no está llena, se añade; si lo está y el nuevo supera al peor, lo sustituye.
3. Cada hijo nuevo se genera con torneo, cruce de dos puntos y mutación gaussiana.

**Rasgo paralelo:** acepta resultados **de uno en uno y en cualquier orden**.
Por eso admite `async_eval=True`: cuando un worker termina, recibe otro candidato al instante, **sin barrera**.
Medido: −17 % de tiempo frente a su versión síncrona.

### 1.3 Estrategia (μ+λ) / (μ,λ) (`"mu_plus_lambda"`)

Viene de las **estrategias evolutivas** de Rechenberg y Schwefel.

- **μ** es el número de padres (`population_size`) y **λ** el número de hijos por generación.
- **(μ+λ):** padres e hijos compiten juntos y sobreviven los μ mejores. Es elitista y converge rápido.
- **(μ,λ)** (`comma=True`): **solo los hijos** compiten y los padres mueren. Exige λ ≥ μ. Escapa mejor de óptimos locales porque olvida.

Usa los mismos operadores que el steady-state, pero de forma generacional, con barrera.

### 1.4 Modelo de islas (`"islands"` y la versión MPI)

Divide la población en **k subpoblaciones (islas)** que evolucionan por separado, cada una con (μ+λ).

- Cada `migration_interval` generaciones, los mejores `n_migrants` de cada isla **migran** a la siguiente en **anillo** (isla k recibe de k−1) y reemplazan a sus peores.
- Las islas mantienen **diversidad** más tiempo: cada una explora su zona y la migración comparte lo bueno sin homogeneizar todo.
- **Versión MPI** (`MPIIslandModel`): cada isla es un **rank MPI**, un proceso que puede vivir en otra máquina.

**Rasgo paralelo:** es el modelo natural para **memoria distribuida**.
En un solo nodo resultó más lento (199 s → 306 s con 4 islas) porque cada isla tiene su propio pool y no puede ayudar a la que va atrasada.
En calidad sí ayuda: en Rastrigin pasa de −5.99 (islas aisladas) a −1.88 (con migración).

### 1.5 GA nativo (`"native_ga"`)

Es el **mismo esquema que el GA original**: élites, torneo, dos puntos y gaussiana. La diferencia es que todo el paso de variación de una generación se hace en **una llamada a C++** (`_native.ga_next`) paralelizada con **OpenMP**.

- Cada pareja de hijos tiene su RNG por contador, que depende de (semilla, generación, pareja). Con eso la población es **idéntica con 1 o 12 hilos** y bit a bit igual al fallback en Python.
- Medido: **166×** frente a DEAP en el paso de variación (100 000 individuos).
- No acelera la búsqueda con modelos reales, porque el paso pesa una millonésima del total. Sí sirve con fitness baratas.

### 1.6 NSGA-II (`"nsga2"`, multiobjetivo)

Es el algoritmo de Deb et al. (2002) y optimiza **dos objetivos a la vez**: maximizar la fitness y **minimizar un coste**, que se pasa como `cost=callable` (por ejemplo, el tiempo de entrenamiento o el tamaño del modelo).

- **Dominancia:** A domina a B si no es peor en ningún objetivo y es mejor en alguno.
- **Ordenamiento no dominado:** el frente 0 lo forman los que nadie domina, el frente 1 los que solo domina el frente 0, y así sucesivamente.
- **Distancia de crowding:** dentro de un frente se prefieren los individuos más aislados, para cubrir todo el compromiso y no solo una zona.
- **Supervivencia:** padres + hijos se ordenan por (frente, crowding) y quedan los N mejores.
- **Selección de padres:** torneo binario por el mismo criterio.

El resultado no es un único ganador sino el **frente de Pareto** (`pareto_front()`): por ejemplo, "con 50 árboles 0.95, con 300 árboles 0.97", y el usuario elige.

### 1.7 Evolución diferencial (`"de"`, no genético)

Es de Storn y Price (1997), variante **rand/1/bin**, con F = 0.7 y CR = 0.9. Para cada individuo objetivo xᵢ:

1. **Mutación diferencial:** se eligen tres individuos distintos r1, r2, r3 y se calcula `v = x_r1 + F·(x_r2 − x_r3)`. La **diferencia entre dos individuos** sirve como tamaño y dirección del paso, así que se adapta sola a la dispersión de la población.
2. **Cruce binomial:** cada gen se toma del mutante con probabilidad CR, y al menos uno siempre.
3. **Selección uno a uno:** si el hijo es mejor o igual que xᵢ, lo reemplaza.

Es muy bueno en espacios continuos.

**Versión nativa (`"native_de"`).** Genera todos los trials de una generación en una llamada a C++ (`_native.de_next`) con OpenMP. Usa el mismo RNG por contador (semilla, generación, trial), así que el resultado es idéntico con 1 o 12 hilos y con el fallback en Python. Elige r1, r2 y r3 por rechazo en O(1), mientras que el DE en Python arma por cada trial la lista de los otros N−1 índices, en O(N²) por generación. Con 10⁴ trials: 3419 ms en Python, 0.57 ms nativo con 1 hilo y 0.084 ms con 12. Igual que `native_ga`, no acelera la búsqueda completa.

### 1.8 CMA-ES (`"cmaes"`, no genético)

Es de Hansen (2001) y se considera el estado del arte en optimización continua sin gradiente.

- No hay población fija, sino una **distribución normal multivariada** N(m, σ²C).
- `ask`: se muestrean λ puntos de esa distribución.
- `tell`: se ordenan por fitness y se actualizan la **media m** (hacia los mejores), el **tamaño de paso σ** y la **matriz de covarianza C**, que aprende la forma y orientación del valle, es decir, qué hiperparámetros se mueven juntos.

Fue el más lento en las pruebas (34.2 s), aunque con la mejor calidad (0.967), empatado con PSO.

### 1.9 PSO, optimización por enjambre (`"pso"`, no genético)

Es de Kennedy y Eberhart (1995). Cada partícula tiene posición x y velocidad v:

```
v = w·v + c1·r1·(pbest − x) + c2·r2·(gbest − x)
x = x + v
```

- `w = 0.7` es la **inercia**: sigue en su dirección.
- `c1 = 1.5` es el término **cognitivo**: vuelve hacia su mejor posición personal.
- `c2 = 1.5` es el término **social**: va hacia la mejor posición del enjambre.

No hay cruce ni mutación: la información se comparte por `gbest`.

### 1.10 Búsqueda aleatoria (`"random"`, línea base)

Muestrea puntos uniformes en el espacio. Cualquier algoritmo tiene que ganarle para justificarse. Bergstra y Bengio (2012) mostraron que es sorprendentemente competitiva en hiperparámetros.

Es **perfectamente paralela**: no hay dependencias entre muestras.

### Resumen

| Nombre | Familia | ¿Barrera por generación? | ¿Asíncrono? |
|---|---|---|---|
| `ga` | GA generacional | sí | no |
| `steady_state` | GA estacionario | no | **sí** |
| `mu_plus_lambda` | Estrategia evolutiva | sí | no |
| `islands` / MPI | GA distribuido | sí (por isla) | no |
| `native_ga` | GA generacional en C++/OpenMP | sí | no |
| `nsga2` | GA multiobjetivo | sí | no |
| `de` | Evolución diferencial | sí | no |
| `native_de` | DE en C++/OpenMP | sí | no |
| `cmaes` | Estrategia evolutiva con covarianza | sí | no |
| `pso` | Enjambre | sí | no |
| `random` | Línea base | no | **sí** |

Encima de cualquiera de ellos se pueden activar dos **aceleradores** que no son algoritmos: la **multi-fidelidad** (`fidelity=0.25`) y el **surrogate kNN** (`surrogate=True`).

---

## 2. Otros algoritmos genéticos y evolutivos que existen

**Variantes de GA**
- **GA celular (cGA):** la población vive en una rejilla y cada individuo solo se cruza con sus vecinos. La diversidad se propaga despacio.
- **CHC (Eshelman):** cruce muy disruptivo (HUX), sin mutación, prevención de incesto y reinicio cuando converge.
- **Algoritmos meméticos:** un GA más **búsqueda local** sobre cada hijo (por ejemplo, hill climbing). Es "evolución + aprendizaje".
- **GA con nichos / fitness sharing / crowding:** penaliza a los individuos parecidos para mantener varias soluciones distintas.
- **GA autoadaptativo:** las tasas de mutación y cruce van dentro del genoma y también evolucionan.

**Otros operadores**
- Cruce **uniforme**, **BLX-α**, **SBX** (simulated binary crossover).
- Mutación **polinomial**.
- Selección por **ruleta**, por **ranking** y **SUS** (muestreo universal estocástico).

**Multiobjetivo**
- **NSGA-III:** para 3 o más objetivos; usa puntos de referencia en lugar de crowding.
- **SPEA2:** archivo externo y fuerza de dominancia.
- **MOEA/D:** descompone el problema en muchos subproblemas escalares.
- **SMS-EMOA:** selecciona por contribución al hipervolumen.

**Evolución diferencial avanzada**
- **JADE, SHADE y L-SHADE:** adaptan F y CR con un historial de éxitos. L-SHADE además reduce la población; ganó competiciones del CEC.

**CMA-ES con reinicios**
- **IPOP-CMA-ES y BIPOP-CMA-ES:** reinician con poblaciones cada vez mayores para escapar de óptimos locales.

**Estimación de distribución (EDA)**
- **UMDA, PBIL y BOA:** en lugar de cruzar, aprenden un modelo probabilístico de los buenos y muestrean de él.

**Programación genética (GP)**
- Evoluciona **árboles o programas**, no vectores. TPOT la usa para evolucionar *pipelines* completos de ML (preprocesado + modelo).

**Neuroevolución**
- **NEAT:** evoluciona pesos y topología de redes.
- **PBT (Population Based Training, DeepMind):** entrena una población de modelos en paralelo; los malos copian los pesos de los buenos y perturban sus hiperparámetros a mitad del entrenamiento.

**Otros enjambres y metaheurísticas**
- Colonia de hormigas (ACO), colonia de abejas (ABC), Firefly, Grey Wolf.
- Recocido simulado y búsqueda tabú, que no son poblacionales.

**No evolutivos pero rivales directos en hiperparámetros**
- **Optimización bayesiana:** procesos gaussianos o **TPE** (Optuna, Hyperopt).
- **Hyperband / ASHA / BOHB:** multi-fidelidad con descarte sucesivo.

---

## 3. Qué se podría agregar al proyecto

Ordenado por relación valor/esfuerzo. Todo encaja como una subclase de `SearchAlgorithm` (`ask` / `tell`) o como plugin por `entry_points`, sin tocar el runner.

| # | Propuesta | Por qué encaja | Esfuerzo |
|---|---|---|---|
| 1 | **SHADE / L-SHADE** | DE ya existe; solo se adaptan F y CR con memoria de éxitos. Quita el ajuste manual y suele superar a rand/1/bin. | Bajo |
| 2 | **Hyperband / ASHA** | Ya existe `fidelity`. ASHA es **asíncrono por diseño**: promueve candidatos de fidelidad baja a alta sin barrera, ideal para el pool paralelo. | Medio |
| 3 | **Optimización bayesiana (TPE)** | Es el rival que la clase va a preguntar. Ya hay un surrogate kNN; TPE es otro modelo de ese tipo y sirve como línea base seria. | Medio |
| 4 | **GA memético** | Steady-state + un hill climbing de pocos pasos sobre el mejor hijo. Ya existe `examples/HillClimber`, así que se puede reutilizar. | Bajo |
| 5 | **IPOP-CMA-ES** | Un reinicio con λ duplicado cuando σ colapsa. Pocas líneas sobre `CMAES`. | Bajo |
| 6 | **GA celular en C++/OpenMP** | Muy de programación paralela: la rejilla se reparte entre hilos y cada celda solo lee a sus vecinos. Es un buen caso para *stencil* y localidad de caché. Solo se nota con fitness baratas, igual que `native_ga`. | Medio |
| 7 | **Islas MPI asíncronas** | Hoy la migración va sincronizada por generaciones. Con `MPI_Isend` / `MPI_Irecv` cada isla migra cuando puede, sin esperar a las lentas. Ataca justo el desbalance medido en la Fase 6. | Medio |
| 8 | **NSGA-III** | Para 3 objetivos: accuracy, tiempo de entrenamiento y tamaño del modelo. DEAP ya trae `selNSGA3`. | Bajo |
| 9 | **PBT** | Natural para redes (ya existe `KerasClassifierOptimizer`): población entrenándose en paralelo, con *exploit/explore* periódico. | Alto |
| 10 | **Más operadores** (SBX, uniforme, ranking) como parámetros | Permite comparar operadores en el mismo benchmark. | Bajo |

**Recomendación para la exposición:** si preguntan "¿qué sigue?", menciona **ASHA** y las **islas MPI asíncronas**.
Las dos siguen la misma idea que se midió en la charla: **quitar barreras y hacer menos trabajo**. Además se apoyan en piezas que ya existen (`fidelity`, `MPIIslandModel`).
