"""QAOA sweep: size x depth p x backend/noise, vs classical baselines.
Usage: python experiments/qaoa_sweep.py [instances=10] [sizes=6,8,10,12,14] [out=results/qaoa_sweep.csv] [shots=128]
"""
import csv
import os
import sys
import time
from collections import defaultdict
from statistics import median

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from quantum_poc import AerIdealBackend, AerNoisyBackend
from quantum_poc.qaoa import make_instance, tune, qaoa_circuit, score_counts
from quantum_poc.classical import random_sampling, local_search

N_INST = int(sys.argv[1]) if len(sys.argv) > 1 else 10
SIZES = [int(s) for s in sys.argv[2].split(",")] if len(sys.argv) > 2 else [6, 8, 10, 12, 14]
OUT = sys.argv[3] if len(sys.argv) > 3 else "results/qaoa_sweep.csv"
SHOTS = int(sys.argv[4]) if len(sys.argv) > 4 else 128  # must be << 2^n, else best-of-shots is trivial
DEPTHS = [1, 2]
NOISE = [0.5, 1, 2, 4]
backends = [AerIdealBackend()] + [AerNoisyBackend(s) for s in NOISE]

os.makedirs(os.path.dirname(OUT), exist_ok=True)
rows, t0 = [], time.time()
for n in SIZES:
    for k in range(N_INST):
        inst = make_instance(n, seed=1000 * n + k)
        rows.append(dict(n=n, inst=k, p=0, backend="random-sampling", ar_best=random_sampling(inst, SHOTS, k),
                         ar_mean=0.5, p_opt=float("nan"), depth=0))
        rows.append(dict(n=n, inst=k, p=0, backend="local-search", ar_best=local_search(inst, seed=k),
                         ar_mean=float("nan"), p_opt=float("nan"), depth=0))
        for p in DEPTHS:
            g, b, e_tuned = tune(inst, p, seed=k)
            qc = qaoa_circuit(inst, g, b)
            for be in backends:
                r = be.run(qc, SHOTS, seed=k)
                m = score_counts(inst, r.counts)
                rows.append(dict(n=n, inst=k, p=p, backend=be.name, depth=r.timing.get("depth", 0), **m))
    print(f"n={n} done  ({time.time() - t0:.0f}s)", flush=True)

with open(OUT, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=["n", "inst", "p", "backend", "depth", "ar_mean", "ar_best", "p_opt"])
    w.writeheader()
    w.writerows(rows)

agg = defaultdict(list)
for r in rows:
    agg[(r["n"], r["p"], r["backend"])].append(r)
print(f"\nmedian over {N_INST} instances ({SHOTS} shots)   [AR: 1=optimal, ~0.5=random]")
print(f"{'n':>3} {'p':>2} {'backend':18s} {'AR_mean':>8} {'AR_best':>8} {'P(opt)':>7} {'depth':>6}")
for key in sorted(agg):
    rs = agg[key]
    med = lambda f: median([x[f] for x in rs if x[f] == x[f]]) if any(x[f] == x[f] for x in rs) else float("nan")
    print(f"{key[0]:>3} {key[1]:>2} {key[2]:18s} {med('ar_mean'):8.3f} {med('ar_best'):8.3f} "
          f"{med('p_opt'):7.3f} {med('depth'):6.0f}")
print(f"saved {OUT}")
