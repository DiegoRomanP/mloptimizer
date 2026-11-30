### Figura 1: escalado por nivel (RF, breast_cancer)

![Figura 1: escalado por nivel (RF, breast_cancer)](fig1_scaling.png)

| nivel | cpus | wall_s | speedup | efficiency | karp_flatt |
|---|---|---|---|---|---|
| Antes (original) | 1 | 40.891 | 1.0 | 1.0 |  |
| Antes (original) | 2 | 34.54 | 1.184 | 0.592 | 0.689 |
| Antes (original) | 4 | 24.108 | 1.696 | 0.424 | 0.453 |
| Antes (original) | 8 | 20.258 | 2.019 | 0.252 | 0.423 |
| Antes (original) | 12 | 18.394 | 2.223 | 0.185 | 0.4 |
| Fase 1 (correcciones) | 1 | 53.961 | 1.0 | 1.0 |  |
| Fase 1 (correcciones) | 2 | 43.018 | 1.254 | 0.627 | 0.594 |
| Fase 1 (correcciones) | 4 | 31.496 | 1.713 | 0.428 | 0.445 |
| Fase 1 (correcciones) | 8 | 26.273 | 2.054 | 0.257 | 0.414 |
| Fase 1 (correcciones) | 12 | 26.758 | 2.017 | 0.168 | 0.45 |
| Fase 2, por fold | 1 | 58.38 | 1.0 | 1.0 |  |
| Fase 2, por fold | 2 | 35.944 | 1.624 | 0.812 | 0.231 |
| Fase 2, por fold | 4 | 25.643 | 2.277 | 0.569 | 0.252 |
| Fase 2, por fold | 8 | 20.12 | 2.902 | 0.363 | 0.251 |
| Fase 2, por fold | 10 | 18.914 | 3.087 | 0.309 | 0.249 |
| Fase 2, por fold | 12 | 19.042 | 3.066 | 0.255 | 0.265 |
| Fase 2, por individuo | 1 | 57.742 | 1.0 | 1.0 |  |
| Fase 2, por individuo | 2 | 36.935 | 1.563 | 0.782 | 0.279 |
| Fase 2, por individuo | 4 | 29.542 | 1.955 | 0.489 | 0.349 |
| Fase 2, por individuo | 8 | 26.568 | 2.173 | 0.272 | 0.383 |
| Fase 2, por individuo | 10 | 26.705 | 2.162 | 0.216 | 0.403 |
| Fase 2, por individuo | 12 | 26.775 | 2.157 | 0.18 | 0.415 |

### Figura 2: paso del GA, nativo frente a DEAP y Python (ms)

![Figura 2: paso del GA, nativo frente a DEAP y Python (ms)](fig2_native_ga.png)

| n | deap | nativo_1 | nativo_12 | nativo_2 | nativo_4 | nativo_6 | nativo_8 | python | deap/nativo_1 | deap/nativo_12 |
|---|---|---|---|---|---|---|---|---|---|---|
| 100 | 0.85 | 0.013 | 0.04 | 0.018 | 0.013 | 0.029 | 0.035 | 1.098 | 63.519 | 20.99 |
| 1000 | 9.284 | 0.166 | 0.053 | 0.174 | 0.062 | 0.054 | 0.05 | 10.949 | 55.9 | 176.646 |
| 10000 | 102.189 | 1.683 | 0.67 | 1.143 | 1.071 | 0.832 | 0.79 | 119.51 | 60.702 | 152.436 |
| 100000 | 1406.871 | 19.305 | 8.498 | 13.03 | 11.673 | 10.186 | 9.435 |  | 72.876 | 165.556 |

### Figura 3: escalado con hilos de los kernels nativos (segundos de entrenamiento del bosque)

![Figura 3: escalado con hilos de los kernels nativos (segundos de entrenamiento del bosque)](fig3_threads.png)

| n | impl | 1 | 2 | 4 | 6 | 8 | 12 |
|---|---|---|---|---|---|---|---|
| 10000 | native | 0.303 | 0.171 | 0.121 | 0.098 | 0.123 | 0.089 |
| 10000 | sklearn | 1.781 | 0.973 | 0.644 | 0.482 | 0.41 | 0.326 |
| 100000 | native | 2.62 | 1.531 | 1.025 | 0.837 | 0.704 | 0.62 |
| 100000 | sklearn | 27.721 | 16.358 | 11.938 | 9.16 | 7.942 | 6.751 |

### Figura 4: calidad frente a tiempo de cada configuración

![Figura 4: calidad frente a tiempo de cada configuración](fig4_quality_time.png)

| config | wall | wall_sd | test | test_sd | runs | vs_RF_ga |
|---|---|---|---|---|---|---|
| HRF ga | 14.0357 | 4.4957 | 0.9531 | 0.0062 | 3 | 6.7431 |
| HRF de | 28.5784 | 8.5164 | 0.9553 | 0.0035 | 3 | 3.3117 |
| RF ga+sur | 79.1945 | 17.2615 | 0.9553 | 0.001 | 3 | 1.1951 |
| RF ga+mf | 83.826 | 25.2716 | 0.9553 | 0.001 | 3 | 1.129 |
| RF ga | 94.6433 | 28.7066 | 0.9549 | 0.0025 | 6 | 1.0 |
| RF de+sur | 119.6477 | 17.178 | 0.9532 | 0.0032 | 3 | 0.791 |
| RF native_ga | 138.7519 | 71.6203 | 0.9545 | 0.0037 | 3 | 0.6821 |
| RF de | 182.1953 | 35.8288 | 0.9515 | 0.0025 | 6 | 0.5195 |
| RF de+mf | 187.3173 | 12.7006 | 0.9559 | 0.0015 | 3 | 0.5053 |

### Figura 5: modelo de islas MPI

![Figura 5: modelo de islas MPI](fig5_mpi.png)

| ranks | wall | wall_sd | best | comm_ms | comm_frac |
|---|---|---|---|---|---|
| 1 | 198.5751 | 35.4348 | 0.9567 | 0.0 | 0.0 |
| 2 | 270.5407 | 69.2676 | 0.9565 | 0.4866 | 0.0 |
| 4 | 305.6581 | 125.5266 | 0.9571 | 0.5302 | 0.0 |

| interval | migrants | best | sd | comm_ms | comm_frac |
|---|---|---|---|---|---|
| 0 | 1 | -5.9859 | 1.4621 | 0.0 | 0.0 |
| 1 | 1 | -2.7551 | 0.5326 | 6.8955 | 0.0231 |
| 1 | 5 | -1.8757 | 0.3501 | 10.8225 | 0.0356 |
| 5 | 1 | -3.3241 | 1.3651 | 2.2691 | 0.0077 |
| 5 | 5 | -3.1961 | 1.1768 | 3.1552 | 0.0107 |
| 20 | 1 | -2.9992 | 0.7703 | 1.2706 | 0.0043 |

### Tabla: ancho de banda efectivo de los kernels de métricas (16 B/fila)

| n | cpus | accuracy_ms | accuracy_GB_s | mse_ms | mse_GB_s |
|---|---|---|---|---|---|
| 1000 | 1 | 0.001 | 22.409 | 0.001 | 16.41 |
| 1000 | 12 | 0.007 | 2.34 | 0.01 | 1.646 |
| 100000 | 1 | 0.018 | 87.796 | 0.041 | 38.85 |
| 100000 | 12 | 0.013 | 126.673 | 0.015 | 104.146 |
| 10000000 | 1 | 5.767 | 27.745 | 6.307 | 25.37 |
| 10000000 | 12 | 2.329 | 68.706 | 2.383 | 67.154 |

