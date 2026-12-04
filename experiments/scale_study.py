"""Scaling study beyond the main sweep: QAOA (p = 2, ideal and noise x1, 128 shots) against random sampling and
classical 1-flip local search at larger sizes, objective A, same protocol as qaoa_sweep.py but only the two backends
and one depth that matter for the question 'does the n = 10-14 picture change at 16-20 qubits?'.

  python experiments/scale_study.py [instances=10] [sizes=16,18,20] [out=results/scale_study.csv] [shots=128]

Writes one row per (n, instance, method) and prints medians with 95% bootstrap CIs and paired Wilcoxon tests of
best-of-shots against random sampling and local search (Holm-corrected within each n)."""
import csv
import os
import sys
import time

import numpy as np
from scipy.stats import wilcoxon

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from quantum_poc import AerIdealBackend, AerNoisyBackend
from quantum_poc.qaoa import make_instance, tune, qaoa_circuit, score_counts
if os.environ.get("TUNE_DEVICE", "CPU").upper() == "GPU":      # GPU angle tuning (CuPy), same algorithm
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from gpu_tune import tune                                   # noqa: F811
from quantum_poc.classical import random_sampling, local_search

N_INST = int(sys.argv[1]) if len(sys.argv) > 1 else 10
SIZES = [int(s) for s in sys.argv[2].split(",")] if len(sys.argv) > 2 else [16, 18, 20]
OUT = sys.argv[3] if len(sys.argv) > 3 else "results/scale_study.csv"
SHOTS = int(sys.argv[4]) if len(sys.argv) > 4 else 128
backends = [AerIdealBackend(), AerNoisyBackend(1.0)]

os.makedirs(os.path.dirname(OUT) or ".", exist_ok=True)
rows, t0 = [], time.time()
for n in SIZES:
    for k in range(N_INST):
        inst = make_instance(n, seed=1000 * n + k)
        rows.append(dict(n=n, inst=k, method="random-sampling", ar_best=random_sampling(inst, SHOTS, k), ar_mean=0.5))
        rows.append(dict(n=n, inst=k, method="local-search", ar_best=local_search(inst, seed=k), ar_mean=float("nan")))
        g, b, _ = tune(inst, 2, seed=k)
        qc = qaoa_circuit(inst, g, b)
        for be in backends:
            m = score_counts(inst, be.run(qc, SHOTS, seed=k).counts)
            rows.append(dict(n=n, inst=k, method=be.name, ar_best=m["ar_best"], ar_mean=m["ar_mean"]))
        print(f"n={n} inst={k} done ({time.time() - t0:.0f}s)", flush=True)
    with open(OUT, "w", newline="") as f:           # write after each size so partial results survive
        w = csv.DictWriter(f, fieldnames=["n", "inst", "method", "ar_best", "ar_mean"])
        w.writeheader()
        w.writerows(rows)

import pandas as pd
df = pd.DataFrame(rows)
rng = np.random.default_rng(0)


def ci(v):
    v = np.asarray(v, float)
    v = v[~np.isnan(v)]
    b = [np.median(rng.choice(v, len(v))) for _ in range(1000)]
    return np.median(v), *np.percentile(b, [2.5, 97.5])


print(f"\nmedian [95% CI] over {N_INST} instances ({SHOTS} shots); AR: 1 = optimal")
for (n, m), g in df.groupby(["n", "method"]):
    a, b_ = ci(g.ar_best), ci(g.ar_mean) if g.ar_mean.notna().any() else (float("nan"),) * 3
    print(f"n={n:>2} {m:16s} best-of-shots {a[0]:.3f} [{a[1]:.3f},{a[2]:.3f}]   mean-sample {b_[0]:.3f}")
print("\npaired Wilcoxon on best-of-shots (two-sided), Holm within n:")
for n, gn in df.groupby("n"):
    w = gn.pivot(index="inst", columns="method", values="ar_best")
    tests = []
    for a_, b_ in (("aer-noisy-x1.0", "random-sampling"), ("aer-ideal", "random-sampling"),
                   ("aer-noisy-x1.0", "local-search"), ("aer-ideal", "local-search")):
        d = w[a_] - w[b_]
        tests.append((a_, b_, d.mean(), wilcoxon(d).pvalue if np.any(d != 0) else 1.0))
    order = np.argsort([t[3] for t in tests])
    holm, prev = {}, 0.0
    for r, i in enumerate(order):
        prev = max(prev, min(1.0, tests[i][3] * (len(tests) - r)))
        holm[i] = prev
    for i, (a_, b_, d, p) in enumerate(tests):
        print(f"n={n:>2} {a_:13s} - {b_:15s} mean diff {d:+.3f}  p={p:.3f}  Holm p={holm[i]:.3f}")
print("saved", OUT)
