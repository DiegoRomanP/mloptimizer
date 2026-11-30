# Guion de exposición: mloptimizer en paralelo

Duración objetivo: **12–14 min** (12 diapositivas, ~1 min cada una).
El hilo conductor es **Amdahl**: cada diapositiva responde "¿dónde está el techo ahora y qué hicimos para moverlo?".
La esquina de cada diapositiva muestra la fase, `f` y el speedup actual; úsala como ancla.

> Consejo: no leas las notas de la diapositiva. Di la idea con tus palabras y **señala la cifra grande**. Las cifras ya están en pantalla; tu trabajo es explicar el *porqué*.

---

## 1. Portada (≈ 45 s)

> "Buenas. Voy a presentar cómo paralelicé y aceleré **mloptimizer**, una librería que busca hiperparámetros de modelos de machine learning usando algoritmos genéticos. Es un fork del proyecto de Caparrini y Arroyo, con licencia MIT.
>
> El resultado en una línea: la misma búsqueda, en el mismo portátil, pasó de **94.6 segundos a 14.0**: **6.7 veces más rápida**.
>
> Pero lo interesante no es el número final, sino *de dónde salió*. Spoiler: la mayor ganancia **no** vino de usar más núcleos. Y para explicar eso voy a usar la **ley de Amdahl** de principio a fin."

*(Señala la superficie 3D: "esto es Amdahl, el speedup en función de la fracción serial y de los procesadores; el camino marcado es lo que recorrimos".)*

---

## 2. Medir antes de tocar · Fase 0 (≈ 1 min 15 s)

> "Lo primero fue **no tocar nada** y medir. Armé un banco de pruebas: cada medición en su propio proceso, fijado a núcleos físicos, y de cada corrida saco speedup, eficiencia, la métrica de Karp–Flatt y un ajuste de Amdahl.
>
> El código original, con 12 núcleos, daba **2.2×**. Ajustando la curva de Amdahl sale una fracción serial **f = 0.45**: casi la mitad del tiempo no se paraleliza.
>
> Y aquí está la clave: el techo de Amdahl es **1/f**. Con f = 0.45 ese techo es **≈ 2.2×**, ni con infinitos núcleos. O sea, **ya estábamos en el techo**. Comprar más núcleos no servía de nada. Había que bajar f."

---

## 3. Dejar de hacer trabajo inútil · Fase 1 (≈ 1 min)

> "Antes de paralelizar, limpié. Encontré dos problemas grandes:
>
> 1. En cada generación se **reconstruía la tabla completa de la historia** de poblaciones. Eso hace que el costo crezca con el **cuadrado** del número de generaciones. Ahora solo se añade la generación nueva. El motor del GA pasó de 51 ms a 2 ms por generación: **24×**.
> 2. El algoritmo genético **repite genomas**, y la evaluación es determinista. Así que puse una **caché de fitness**: si un genoma ya se vio, no se vuelve a entrenar. Con el mismo presupuesto, se entrenan **69 modelos en vez de 90**.
>
> También corregí bugs del GA (elitismo, semillas, parada temprana). La lección: **paralelizar código con trabajo inútil es paralelizar el desperdicio**."

---

## 4. Repartir por fold, no por individuo · Fase 2 (≈ 1 min 30 s)

*(Usa los botones del Gantt: primero "por individuo", luego "por fold".)*

> "Esta es la diapositiva más de *programación paralela* de la charla: **granularidad**.
>
> El original repartía **un individuo por tarea**: 20 individuos, 20 tareas. Pero cada individuo entrena un modelo distinto, unos muy caros y otros baratos. Fíjense en el Gantt: los hilos que terminan rápido **se quedan ociosos esperando la barrera** de fin de generación, por culpa del modelo más lento. Eso es **desbalance de carga**.
>
> *(cambia a 'por fold')*
>
> La solución: partir más fino. Cada individuo se evalúa con validación cruzada de 5 folds, así que reparto **una tarea por fold**: 20 × 5 = **100 tareas** más pequeñas. Las tareas chicas **rellenan los huecos**. Resultado: de **2.16× a 3.07×** con 12 procesos.
>
> Dos detalles técnicos: los datos se envían **una sola vez por worker**, y cada worker limita sus hilos internos de BLAS/OpenMP a 12 dividido entre el número de workers, para **no sobresuscribir** la CPU."

---

## 5. Amdahl avisa: el techo ahora es 4× · Fase 2 (≈ 1 min)

> "Volvemos a ajustar Amdahl. Con el reparto por fold, f bajó de **0.38 a 0.25**. Eso sube el techo a 1/0.25 = **4×**, y ya estamos en **3.07**: el **77 % del máximo posible**.
>
> ¿Cómo sé que lo que queda es serial y no comunicación? Por **Karp–Flatt**: es **constante, ≈ 0.25**, para todo p. Si el problema fuera comunicación o sincronización, esa métrica **crecería** con p. Lo que queda es trabajo serial fijo: el proceso padre, la barrera y el reentrenamiento final del mejor modelo.
>
> Y esta es la conclusión que cambió el plan: **más núcleos ya no salvan esto**. Las dos únicas salidas son **hacer menos trabajo** o **hacer un trabajo más barato**. El resto de la charla va de eso."

---

## 6. Ask / tell · Fase 3 (≈ 1 min)

> "Para poder probar ideas, separé **el algoritmo de la ejecución** con una interfaz *ask / tell*: el algoritmo solo dice 'dame n candidatos' y 'aquí tienes sus fitness'. Todo lo demás —caché, pool paralelo, parada temprana, registro— lo pone un runner común.
>
> Así agregué evolución diferencial, PSO, CMA-ES, búsqueda aleatoria, steady-state, (μ+λ), islas y NSGA-II.
>
> Lo paralelamente interesante es el **steady-state asíncrono**: en vez de esperar a que termine toda la generación, **cada worker que se libera recibe otro candidato**. Se elimina la barrera, y baja un **17 %** frente al steady-state síncrono.
>
> En calidad, todos quedan entre 0.960 y 0.967: dentro del ruido. El GA original sigue siendo de los más rápidos aquí."

---

## 7. Cribar antes de entrenar · Fases 3 y 4c (≈ 1 min)

> "Primera forma de **hacer menos trabajo**: no entrenar a fondo a todos los candidatos.
>
> - **Multi-fidelidad**: todos se evalúan con solo el **25 % de las filas**; únicamente el mejor tercio se reentrena con todos los datos. El GA baja un **15 %**.
> - **Surrogate**: un **kNN nativo** predice la fitness a partir de lo ya evaluado, y solo se entrena el mejor tercio más un 10 % al azar para seguir explorando. Evolución diferencial baja un **26 %**.
>
> Y la calidad no cambia: accuracy de 0.951 a 0.956 en todas las variantes."

---

## 8. C++ y OpenMP · Fases 4a y 4b (≈ 1 min 15 s)

> "Reescribí el motor genético en **C++ con OpenMP**. Un paso de variación con 100 000 individuos: DEAP tarda 1.4 s, el nativo con 1 hilo 19 ms y con 12 hilos 8.5 ms: **166×**.
>
> Lo que más me importa de esta diapositiva es el **determinismo**. Cada pareja de hijos tiene su **propio generador aleatorio basado en contador**, que depende de (semilla, generación, pareja) y **no del orden en que corren los hilos**. Por eso la población sale **idéntica con 1 o con 12 hilos**, y bit a bit igual a la versión en Python puro. Paralelo y reproducible.
>
> También hice métricas nativas, de 15 a 100× más rápidas que sklearn: casi todo el costo de sklearn era validar la entrada.
>
> **Pero** —y esto es honesto— `native_ga` **no acelera la búsqueda completa**. Su paso cuesta 0.01 ms y entrenar un modelo, cerca de 1 segundo. Es Amdahl otra vez: aceleré una parte que **no era el cuello de botella**."

---

## 9. Bosque por histogramas · Fase 4d (≈ 1 min 15 s)

> "Segunda salida: **un trabajo más barato**. El costo real estaba en entrenar Random Forests, así que implementé un **bosque por histogramas** nativo.
>
> La idea: en vez de **ordenar** los valores de cada feature en cada nodo, cada feature se agrupa **una sola vez** en hasta 255 bins por cuantiles. Elegir el corte se reduce a **llenar un histograma** de bins × clases. Es un cambio de **algoritmo**, no de hardware.
>
> Paralelización: **un árbol por tarea OpenMP** con `schedule(dynamic)`, porque los árboles tienen tamaños distintos, y otra vez un RNG por árbol, así que el bosque es el mismo con cualquier `n_jobs`.
>
> 100 árboles con 100 000 filas: sklearn 27.7 s con 1 hilo, el nativo con 12 hilos **0.62 s**, con la misma accuracy. Y aquí está la cifra de la portada: la búsqueda completa pasa de **94.6 a 14.0 s, 6.7×**."

---

## 10. El hardware también pone techo · Fase 4 (≈ 1 min)

> "¿Por qué el bosque nativo solo escala a **4.22×** con 12 hilos y no a 12? Por el hardware.
>
> Mi portátil tiene un **i7-1355U híbrido**: 2 núcleos de rendimiento con hyperthreading y 8 de eficiencia. **Desde el tercer hilo entran núcleos más lentos**, así que la recta ideal es imposible.
>
> Además, las métricas con 10⁷ filas llegan a **68 GB/s**: estamos cerca del **límite de ancho de banda de memoria**, no del cálculo. Ahí más hilos no ayudan.
>
> Y un control importante: el bosque de sklearn escala casi igual, **4.11×**. O sea, la ventaja del nativo es **el algoritmo**, no que use mejor los núcleos."

---

## 11. Islas MPI · Fase 6 (≈ 1 min 15 s)

*(Usa los botones: "con migración" y "aisladas".)*

> "Por último, el **modelo de islas con MPI**: cada rank es una isla con su propia población, en anillo, y cada cierto tiempo **el mejor de cada isla migra** a la siguiente.
>
> Resultado honesto: en un solo nodo **es más lento**. 1 isla 199 s, 2 islas 271, 4 islas 306. Y **no es por comunicación**: migrar cuesta **medio milisegundo**.
>
> El problema es el **reparto**: cada isla tiene su propio pool de núcleos, y esos núcleos **no pueden ayudar a la isla que va atrasada** con modelos caros. Un pool único balancea solo. Es otra vez desbalance de carga, a otra escala.
>
> Donde sí se ve el valor es en la calidad de la búsqueda: en Rastrigin con 4 islas, migrar mejora de **−5.99 a −1.88** (el óptimo es 0). Y en **varios nodos** las islas sí tendrían sentido, porque ahí no compartes núcleos."

---

## 12. Cierre · Fase 7 (≈ 1 min)

> "Tres cosas que me llevo:
>
> 1. **Medir primero.** f = 0.45 decía que 12 núcleos nunca pasarían de 2.2×. Sin esa cifra habría comprado núcleos.
> 2. **La granularidad decide.** Solo cambiando a tareas por fold, f bajó de 0.38 a 0.25 y el speedup de 2.16× a 3.07×, con el mismo hardware.
> 3. **Hacer menos gana a hacer en paralelo.** Lo que más aceleró —histogramas 6.7×, surrogate −26 %— **redujo el trabajo**, no lo repartió.
>
> Todo es reproducible: misma semilla, mismo resultado con 1 o 12 hilos, y 374 tests con la extensión nativa. Lo que quedó fuera: CUDA, porque no tengo GPU, y MPI en varios nodos.
>
> **De 94.6 a 14.0 segundos, en el mismo portátil.** Gracias."

---

## Tiempos de control

| Llegas a… | Deberías llevar |
|---|---|
| Diapositiva 5 (Techo) | ~5 min |
| Diapositiva 9 (Bosque) | ~9 min |
| Cierre | ~12–13 min |

Si vas tarde: acorta la 6 (Ask/tell) y la 7 (Criba) a una frase cada una. **No recortes** la 2, 4, 5 ni 9: son el argumento.

---

## Posibles preguntas y respuestas

### Sobre Amdahl y la medición

**P: ¿Cómo calculaste f?**
R: Midiendo T(p) para p = 1, 2, 4, 8, 10, 12 y ajustando por mínimos cuadrados el modelo de Amdahl T(p)/T(1) = f + (1 − f)/p. El f que mejor ajusta es la fracción serial efectiva.

**P: ¿Qué es Karp–Flatt y por qué lo usaste?**
R: Es la fracción serial *experimental*: e = (1/S − 1/p) / (1 − 1/p), calculada con el speedup medido S en cada p. Si e es **constante** al crecer p, lo que limita es trabajo serial fijo; si **crece** con p, hay sobrecarga que aumenta con los procesos (comunicación, sincronización, contención). Aquí salió ≈ 0.25 constante, así que el límite era serial, no comunicación.

**P: ¿Por qué no usaste la ley de Gustafson?**
R: Gustafson aplica cuando el problema crece con los procesadores (escalado débil). Mi pregunta era "la misma búsqueda, ¿cuánto más rápido?", que es escalado fuerte: eso es Amdahl.

**P: ¿Por qué fijar procesos a núcleos físicos y dejar los hyperthreads al final?**
R: Para que la medición sea estable y comparable: sin fijar, el sistema operativo mueve procesos entre núcleos (P y E distintos en esta CPU) y el ruido es grande. Los hyperthreads comparten unidades de ejecución, así que se usan solo cuando ya no quedan núcleos físicos.

**P: ¿Cuántas repeticiones hiciste? ¿Es significativo?**
R: Las búsquedas se promedian sobre 3 semillas, cada medida en su propio proceso. Por eso digo que las diferencias de calidad entre algoritmos (0.960–0.967) están dentro del ruido: no afirmo que uno sea mejor.

### Sobre paralelismo

**P: ¿Por qué procesos y no hilos en Python?**
R: Por el GIL: en CPython los hilos no ejecutan bytecode Python en paralelo. Con procesos (loky, el backend de joblib) cada worker tiene su propio intérprete. En C++ sí uso hilos con OpenMP, porque ahí no hay GIL.

**P: ¿Por qué repartir por fold reduce f si no cambias el trabajo total?**
R: Porque parte de lo que el ajuste veía como "serial" era **tiempo ocioso** esperando la barrera por el desbalance. Con tareas más pequeñas, la última tarea en terminar es más corta, la cola se llena mejor y ese tiempo muerto desaparece. f es una fracción serial *efectiva*, incluye el desbalance.

**P: ¿No aumenta el overhead tener 100 tareas en vez de 20?**
R: Algo, pero cada tarea sigue durando del orden de cientos de ms (entrenar un fold), mucho más que el costo de despacharla. Además, los datos se envían una sola vez por worker, no por tarea, así que el overhead de serialización no crece con el número de tareas.

**P: ¿Qué es la sobresuscripción y cómo la evitaste?**
R: Tener más hilos activos que núcleos: 12 workers que a su vez lanzan 12 hilos BLAS/OpenMP serían 144 hilos peleando por 12 núcleos, con cambios de contexto y caché destruida. Cada worker limita sus hilos internos a 12 / número de workers.

**P: ¿Por qué `schedule(static)` en el GA y `schedule(dynamic)` en el bosque?**
R: En el GA cada pareja de hijos cuesta lo mismo, así que un reparto estático es balanceado y sin overhead. En el bosque los árboles tienen tamaños muy distintos; con `dynamic`, el hilo que termina toma el siguiente árbol, igual que el reparto por fold.

**P: ¿Cómo garantizas reproducibilidad con hilos?**
R: Con un RNG basado en contador: el número aleatorio depende solo de (semilla, generación, índice de pareja o de árbol), no de qué hilo lo calcula ni en qué orden. Así el resultado es idéntico con 1 o 12 hilos, y lo verifican los tests.

**P: ¿Hay condiciones de carrera en el código OpenMP?**
R: No por diseño: cada iteración escribe en su propia posición de salida (su pareja, su árbol) y no hay estado compartido mutable ni RNG compartido. Por eso no necesito locks.

### Sobre los resultados

**P: Si el GA nativo es 166× más rápido, ¿por qué la búsqueda no acelera?**
R: Por Amdahl: el paso del GA cuesta ~0.01 ms y entrenar un modelo ~1 s. Acelerar algo que es una millonésima del tiempo total no mueve el total. Sirve cuando la fitness es barata (por ejemplo, funciones de prueba como Rastrigin).

**P: ¿El bosque por histogramas no pierde precisión?**
R: En teoría discretiza los cortes, pero con 255 bins por cuantiles la pérdida es despreciable: 0.9704 contra 0.9698 de sklearn en test con 100 000 filas. Es la misma idea que usan LightGBM y el HistGradientBoosting de sklearn.

**P: ¿El surrogate o la multi-fidelidad no pueden descartar buenos candidatos?**
R: Sí, es el riesgo. Por eso el surrogate entrena además un 10 % al azar para seguir explorando, y la multi-fidelidad reentrena con todos los datos al mejor tercio. En las pruebas la accuracy final quedó igual (0.951–0.956).

**P: ¿Por qué el bosque solo escala a 4.22× con 12 hilos?**
R: CPU híbrida: solo 2 núcleos de rendimiento; desde el tercer hilo entran núcleos de eficiencia, más lentos, y los hyperthreads comparten núcleo. Además hay presión sobre memoria. sklearn escala casi igual (4.11×), lo que confirma que el límite es la máquina.

**P: ¿Cómo sabes que las métricas están limitadas por memoria?**
R: Calculé el ancho de banda efectivo: bytes leídos / tiempo, y con 12 hilos da ~68 GB/s, cerca del máximo de la memoria del portátil. Con poco cálculo por byte (accuracy es una comparación y una suma), el cuello es traer los datos, no operar.

**P: ¿Y en un caso real, no en un benchmark?**
R: Lo validé con la búsqueda completa del artículo sobre Covertype (10k y 50k filas, 3 semillas; `experimento-2/Results.md`). La versión mejorada encuentra modelos iguales o mejores, y es 1.94× y 1.87× más rápida con el bosque nativo y 1.48× con XGBoost, porque fija los hilos y evita la sobresuscripción. Con el RF de sklearn y 50k filas no ahorra tiempo (0.89×): el GA corregido converge a bosques más grandes, que cuestan más y puntúan más. Con WDBC, donde entrenar dura milisegundos, el speedup fue solo 1.06×: Amdahl otra vez.

**P: ¿Hay DE y validación cruzada nativos?**
R: Sí. `native_de` genera los trials del DE en C++/OpenMP (de 3419 ms a 0.08 ms con 10⁴ trials), pero, como `native_ga`, no acelera la búsqueda completa. `forest_cv` entrena los k folds del bosque en una sola región OpenMP con k·T árboles y hace el binning una sola vez: 1.05× a 1.52× frente a un fit por fold, con la misma accuracy.

### Sobre MPI

**P: ¿Por qué las islas MPI son más lentas si la comunicación cuesta 0.5 ms?**
R: Porque al dividir 12 núcleos en islas, cada isla tiene su pool fijo. Si una isla cae en modelos caros, sus núcleos van atrasados y los de las otras islas no pueden ayudar: terminan antes y esperan. Un solo pool de 12 balancea toda la carga. No es comunicación, es desbalance.

**P: ¿Entonces para qué sirven las islas?**
R: Para dos cosas: calidad de búsqueda (diversidad + migración; en Rastrigin mejora de −5.99 a −1.88) y escalar a **varios nodos**, donde cada nodo tiene sus propios núcleos y no hay pool compartido que perder. No lo pude probar en multi-nodo.

**P: ¿Por qué topología en anillo?**
R: Es la más simple y barata: cada rank solo habla con su vecino, el costo por migración es constante y la información igual termina recorriendo todas las islas en pocas generaciones.

### Sobre alcance

**P: ¿Por qué no usaste GPU / CUDA?**
R: El portátil no tiene GPU dedicada. Además, por Amdahl, el cuello era entrenar árboles con muchas ramas condicionales, que no es el caso ideal para GPU. Queda como trabajo futuro.

**P: ¿Qué falta por hacer?**
R: MPI en varios nodos, CUDA, y publicar wheels compiladas en CI para que la extensión nativa se instale sin compilar.

**P: ¿Qué cambiarías si empezaras de nuevo?**
R: Habría ido antes a reducir el trabajo (histogramas, surrogate). La lección de Amdahl fue clara desde la Fase 0: con f alto, paralelizar más da poco; hacer menos trabajo da mucho.
