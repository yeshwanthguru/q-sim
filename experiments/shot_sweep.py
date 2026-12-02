"""Shot-budget sweep: does QAOA's best-of-shots advantage over random sampling depend on the budget?
Objective A, p = 2, ideal and noise x1. Paired Wilcoxon vs random with the same shots, Holm-corrected per n.
Usage: python experiments/shot_sweep.py [instances=20] [n=12] [shots=32,64,128,256,512] [out=results/shot_sweep_n12.csv]
"""
import csv
import os
import sys

import numpy as np
from scipy.stats import wilcoxon

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from quantum_poc import AerIdealBackend, AerNoisyBackend
from quantum_poc.qaoa import make_instance, tune, qaoa_circuit, score_counts
from quantum_poc.classical import random_sampling

N_INST = int(sys.argv[1]) if len(sys.argv) > 1 else 20
N = int(sys.argv[2]) if len(sys.argv) > 2 else 12
SHOTS = [int(s) for s in sys.argv[3].split(",")] if len(sys.argv) > 3 else [32, 64, 128, 256, 512]
OUT = sys.argv[4] if len(sys.argv) > 4 else f"results/shot_sweep_n{N}.csv"
backends = {"ideal": AerIdealBackend(), "noise-x1": AerNoisyBackend(1.0)}
rng = np.random.default_rng(0)

rows = []
for k in range(N_INST):
    inst = make_instance(N, seed=9000 + k)
    g, b, _ = tune(inst, 2, seed=k)
    qc = qaoa_circuit(inst, g, b)
    for s in SHOTS:
        rows.append(dict(inst=k, shots=s, method="random", ar_best=random_sampling(inst, s, k)))
        for name, be in backends.items():
            rows.append(dict(inst=k, shots=s, method=name,
                             ar_best=score_counts(inst, be.run(qc, s, seed=k).counts)["ar_best"]))
    print(f"instance {k + 1}/{N_INST}", flush=True)

os.makedirs(os.path.dirname(OUT), exist_ok=True)
with open(OUT, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=["inst", "shots", "method", "ar_best"])
    w.writeheader()
    w.writerows(rows)

tests = []
print(f"\nn={N}, p=2, {N_INST} instances: best-of-shots AR (median) and paired Wilcoxon vs random")
print(f"{'shots':>6} {'random':>7} {'ideal':>7} {'noise-x1':>9}")
for s in SHOTS:
    med = {m: np.median([r["ar_best"] for r in rows if r["shots"] == s and r["method"] == m])
           for m in ["random", "ideal", "noise-x1"]}
    print(f"{s:>6} {med['random']:7.3f} {med['ideal']:7.3f} {med['noise-x1']:9.3f}")
    rnd = np.array([r["ar_best"] for r in rows if r["shots"] == s and r["method"] == "random"])
    for m in ["ideal", "noise-x1"]:
        v = np.array([r["ar_best"] for r in rows if r["shots"] == s and r["method"] == m])
        d = v - rnd
        try:
            pv = wilcoxon(d).pvalue if np.any(d != 0) else 1.0
        except ValueError:
            pv = 1.0
        tests.append((s, m, float(np.median(d)), pv))
order = np.argsort([t[3] for t in tests])
holm, prev = {}, 0.0
for rank, i in enumerate(order):
    prev = max(prev, min(1.0, tests[i][3] * (len(tests) - rank)))
    holm[i] = prev
print("\nshots backend   median diff vs random   p     Holm p")
for i, (s, m, md, pv) in enumerate(tests):
    print(f"{s:>5} {m:9s} {md:+.3f}                 {pv:.3f}  {holm[i]:.3f}  {'*' if holm[i] < 0.05 else ''}")
print(f"saved {OUT}")
