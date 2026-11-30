# Artículo de investigación

Artículo con la estructura y el estilo de *SoftwareX* (plantilla `elsarticle`), igual que el artículo
original de mloptimizer (Caparrini y Arroyo, SoftwareX 34 (2026) 102567).

| Archivo | Contenido |
|---|---|
| `en/main.pdf` | Versión en inglés |
| `es/main.pdf` | Versión en español |
| `refs.bib` | Bibliografía compartida (27 entradas verificadas por DOI o URL) |
| `figures/` | Figuras copiadas de `benchmarks/results/report/`, `experimento-1/figures/` y `experimento-2/figures/` |

Todas las cifras salen de `benchmarks/REPORT.md`, `experimento-1/Results.md` y `experimento-2/Results.md`.

## Compilar

```bash
cd investigacion/en && latexmk -pdf main.tex
cd ../es && latexmk -pdf main.tex
```
