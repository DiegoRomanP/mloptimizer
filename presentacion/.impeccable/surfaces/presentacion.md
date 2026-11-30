---
version: 1
slug: "presentacion"
primary_target: "presentacion"
related_targets: []
---

# Surface: presentación pc4 (deck)

Scope: deck de 12 diapositivas para exponer en clase (10–15 min). Mode: Persuade (la clase debe creer los resultados porque los ve medidos). Audiencia: profesor y compañeros de Programación Paralela. Acción: seguir el hilo y quedarse con tres lecciones. Prueba: cifras de benchmarks/REPORT.md. Restricción: stack y mundo visual de pc3.

## Direction contract

THESIS: la ley de Amdahl es la protagonista. Una curva S(p) = 1/(f + (1−f)/p) vive en todo el deck y se redibuja con la f medida en cada fase; rechaza el deck de "una tarjeta con viñetas por fase".

OWN-WORLD: tinta #0b0d12, acento cielo #7dd3fc, glow fucsia #f0abfc, rosa #fb7185 solo para lo que empeoró, oro #facc15 para la cifra final; Audiowide en display y cifras, Inter en texto, mono para fórmulas y código; gráficas three.js en wireframe con puntos luminosos; sin violeta ni lavanda.

STORY: la clase ve dónde se iba el tiempo, qué técnica atacó la parte serial y cuál redujo el trabajo, ve lo que no aceleró y por qué, y sale con: más núcleos chocan con f; menos trabajo (histogramas, surrogate) sí escala.

FIRST VIEWPORT: título "mloptimizer" enorme a la izquierda, debajo "en paralelo"; a la derecha la superficie S(f, p) en wireframe girando lento; cifra 6.7× en oro con "94.6 s → 14.0 s"; autor y curso abajo; la acción principal es la flecha → (teclado).

FORM: estructura 6 de 7 en mi lista ordenada, "Amdahl como hilo conductor". seed: 7987cbc3f462810d

SIGNATURE: HUD fijo arriba a la derecha con f, p y S(12) que cuentan (anime.js) al nuevo valor en cada diapositiva; transiciones con View Transitions; cada escena three.js entra una vez y queda viva.
