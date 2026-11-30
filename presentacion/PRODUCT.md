# Product

<!-- impeccable:product-schema 1 -->

## Platform

web

## Stack

Astro 7 + Tailwind CSS 4 + anime.js 3.2.2 + three.js 0.150.1, fuentes Audiowide e Inter (fontsource). Mismo stack que la presentación de pc3 (`../../pc3/mloptimizer-deck`), por decisión del usuario. Entrega: el proyecto Astro en `presentacion/` y además un `presentacion.html` único y autocontenido (fuentes y JS embebidos), como el entregable de pc3.

## Users

Diego Roman expone en vivo, en clase de Programación Paralela (UNI), ante el profesor y los compañeros. Las diapositivas acompañan lo que dice el presentador: no tienen que explicarse solas, pero cada cifra debe poder leerse desde el fondo del aula.

## Product Purpose

Contar en 10–15 minutos (~12 diapositivas) cómo se paralelizó y aceleró mloptimizer, una librería de optimización de hiperparámetros con algoritmos genéticos, y qué se midió en cada fase (0–7). Éxito: la clase entiende dónde estaba el cuello de botella, qué técnica de paralelismo atacó cada uno y qué ganancia real (y qué límites) se midió.

## Positioning

No es un tutorial de paralelismo genérico: es el registro de un trabajo concreto, medido en una máquina concreta (i7-1355U híbrido), con resultados honestos que incluyen lo que no aceleró (islas MPI en un solo nodo, `native_ga` de punta a punta, CUDA sin GPU).

## Operating Context

Proyector de aula, navegación con teclado o clicker (flechas). Debe funcionar abriendo el HTML único, sin servidor ni red.

## Capabilities and Constraints

- Todas las cifras salen de `benchmarks/REPORT.md` y `benchmarks/results/` del repositorio; no se inventa ninguna.
- Fases: 0 harness de medición, 1 correcciones y caché, 2 paralelismo por fold (loky), 3 algoritmos ask/tell + async + multi-fidelidad, 4 extensión C++/OpenMP (GA nativo, métricas, surrogate kNN, bosque por histogramas), 5 integración, 6 islas MPI, 7 informe.
- Idioma: español.

## Brand Commitments

Autor en portada: Diego Roman. Proyecto base: mloptimizer (Antonio Caparrini, Javier Arroyo; licencia MIT) — fork trabajado en la rama `perf/fase-0-1`.

## Evidence on Hand

- `benchmarks/REPORT.md`: resumen por nivel y análisis.
- `benchmarks/results/report/tables.md` y figuras `fig1`–`fig5`.
- CSV en `benchmarks/results/{before,after,phase2,phase3,phase4,phase6}/`.
- Ausencias que no se deben rellenar: no hay resultados de CUDA, de MPI multi-nodo ni de wheels en CI.

## Product Principles

1. Cada afirmación lleva su número medido y su contexto (máquina, dataset, semillas).
2. Mostrar también lo que no funcionó y por qué: es la parte más didáctica.
3. Una idea por diapositiva; el presentador cuenta el resto.
4. Reproducibilidad visible: mismas semillas, mismo resultado con 1 o 12 hilos.

## Accessibility & Inclusion

Legible en proyector (contraste alto, cifras grandes), navegable con teclado, respeta `prefers-reduced-motion`.
