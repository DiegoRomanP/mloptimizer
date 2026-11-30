"""Corre todas las búsquedas del experimento 2 y las añade a results/runs.jsonl.

Es reanudable: si se interrumpe, al relanzarlo salta las ejecuciones que ya están en el archivo.
Corre sin supervisión (no necesita red: Covertype queda en ~/scikit_learn_data tras la primera descarga).

    nohup ../.venv/bin/python run_all.py > results/run_all.log 2>&1 &
"""
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "results", "runs.jsonl")
SEEDS = (42, 43, 44)
TIMEOUT = 3600  # s por búsqueda: si una variante se dispara, se registra y se sigue con la siguiente

# (bloque, impl, modelo, filas, fidelidad), en orden de prioridad
BLOCKS = [
    ("RF 10k", [("baseline", "rf", 10_000, 0.0), ("current", "rf", 10_000, 0.0), ("current", "hrf", 10_000, 0.0)]),
    ("XGB 10k", [("baseline", "xgb", 10_000, 0.0), ("current", "xgb", 10_000, 0.0)]),
    ("RF 50k", [("baseline", "rf", 50_000, 0.0), ("current", "rf", 50_000, 0.0), ("current", "hrf", 50_000, 0.0),
                ("current", "rf", 50_000, 0.25)]),
]


def key(impl, model, n, fid, seed):
    return f"{impl}|{model}|{n}|{fid}|{seed}"


os.makedirs(os.path.dirname(OUT), exist_ok=True)
done = set()
if os.path.exists(OUT):
    for line in open(OUT):
        r = json.loads(line)
        done.add(key(r["impl"], r["model"], r["n"], r["fidelity"], r["seed"]))

for block, variants in BLOCKS:
    for seed in SEEDS:  # variantes intercaladas por semilla: la deriva térmica afecta a todas por igual
        for impl, model, n, fid in variants:
            k = key(impl, model, n, fid, seed)
            if k in done:
                continue
            cmd = [sys.executable, os.path.join(HERE, "run_search.py"), "--impl", impl, "--model", model,
                   "--n", str(n), "--seed", str(seed), "--fidelity", str(fid)]
            t0 = time.perf_counter()
            try:
                p = subprocess.run(cmd, capture_output=True, text=True, timeout=TIMEOUT, cwd=HERE)
                line = [l for l in p.stdout.splitlines() if l.startswith("RESULT ")]
                r = json.loads(line[-1][7:]) if line else {"error": p.stderr[-2000:]}
            except subprocess.TimeoutExpired:
                r = {"error": f"timeout {TIMEOUT}s"}
            r.update(impl=impl, model=model, n=n, fidelity=fid, seed=seed, block=block)
            with open(OUT, "a") as f:
                f.write(json.dumps(r) + "\n")
            print(f"[{time.strftime('%H:%M:%S')}] {block} seed={seed} {impl:8s} {model:3s} fid={fid} "
                  f"-> {r.get('time_wall', float('nan')):.1f}s best_cv={r.get('best_cv', float('nan')):.4f} "
                  f"{r.get('error', '')[:200]} (total {time.perf_counter() - t0:.0f}s)", flush=True)
print("FIN", flush=True)
