"""Does error mitigation close the ideal-vs-noisy gap in QAOA's expected energy?
Objective A, p = 2. Per instance we estimate the expected cost from many shots:
  raw          : noisy x1 samples
  readout-mit  : tensor-product inverse of the (known, symmetric) readout confusion matrix
  zne2 / zne3  : zero-noise extrapolation of the readout-mitigated energy from noise scales {1,2}
                 (linear) or {1,2,3} (Richardson, quadratic); readout error is scaled with the gate error
  ideal        : exact noise-free energy (target)
Reported as AR of the expected energy (1 = optimal). Mitigation changes expected values, not individual
samples, so it cannot improve best-of-shots; this study therefore addresses the mean-energy gap only.
Usage: python experiments/mitigation.py [instances=20] [sizes=10,12,14] [shots=8192] [out=results/mitigation.csv]
"""
import csv
import os
import sys

import numpy as np
from scipy.stats import wilcoxon

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from quantum_poc import AerNoisyBackend
from quantum_poc.qaoa import make_instance, tune, qaoa_circuit, qaoa_state

N_INST = int(sys.argv[1]) if len(sys.argv) > 1 else 20
SIZES = [int(s) for s in sys.argv[2].split(",")] if len(sys.argv) > 2 else [10, 12, 14]
SHOTS = int(sys.argv[3]) if len(sys.argv) > 3 else 8192
OUT = sys.argv[4] if len(sys.argv) > 4 else "results/mitigation.csv"
from quantum_poc.mitigation import prob_vector, readout_mitigate

P_RO = 0.02


def ar(inst, e):
    return (inst.e_max - e) / (inst.e_max - inst.e_min)


backends = {s: AerNoisyBackend(float(s)) for s in (1, 2, 3)}
rows = []
for n in SIZES:
    for k in range(N_INST):
        inst = make_instance(n, seed=9000 + k)
        g, b, _ = tune(inst, 2, seed=k)
        qc = qaoa_circuit(inst, g, b)
        psi = qaoa_state(inst, g, b)
        e_ideal = float(np.real(np.sum(np.abs(psi) ** 2 * inst.C)))
        raw, mit = {}, {}
        for s, be in backends.items():
            v = prob_vector(be.run(qc, SHOTS, seed=1000 * s + k).counts, n)
            raw[s] = float(v @ inst.C)
            mit[s] = float(readout_mitigate(v, n, min(P_RO * s, 0.5)) @ inst.C)
        zne2 = 2 * mit[1] - mit[2]
        zne3 = 3 * mit[1] - 3 * mit[2] + mit[3]
        for name, e in [("ideal", e_ideal), ("raw", raw[1]), ("readout-mit", mit[1]),
                        ("zne2", zne2), ("zne3", zne3)]:
            rows.append(dict(n=n, inst=k, method=name, ar=ar(inst, e)))
    print(f"n={n} done", flush=True)

os.makedirs(os.path.dirname(OUT), exist_ok=True)
with open(OUT, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=["n", "inst", "method", "ar"])
    w.writeheader()
    w.writerows(rows)

methods = ["ideal", "raw", "readout-mit", "zne2", "zne3"]
print(f"\nAR of expected energy, mean over {N_INST} instances (1 = optimal), {SHOTS} shots")
print(f"{'n':>3} " + " ".join(f"{m:>12}" for m in methods))
tests = []
for n in SIZES:
    mean = {m: np.mean([r["ar"] for r in rows if r["n"] == n and r["method"] == m]) for m in methods}
    print(f"{n:>3} " + " ".join(f"{mean[m]:12.4f}" for m in methods))
    raw = np.array([r["ar"] for r in rows if r["n"] == n and r["method"] == "raw"])
    for m in ["readout-mit", "zne2", "zne3"]:
        d = np.array([r["ar"] for r in rows if r["n"] == n and r["method"] == m]) - raw
        try:
            pv = wilcoxon(d).pvalue if np.any(d != 0) else 1.0
        except ValueError:
            pv = 1.0
        tests.append((n, m, float(np.mean(d)), pv))
order = np.argsort([t[3] for t in tests])
holm, prev = {}, 0.0
for rank, i in enumerate(order):
    prev = max(prev, min(1.0, tests[i][3] * (len(tests) - rank)))
    holm[i] = prev
print("\nPaired Wilcoxon vs raw (Holm over all rows)")
for i, (n, m, md, pv) in enumerate(tests):
    print(f"n={n:>2} {m:12s} mean diff {md:+.4f} p={pv:.4f} Holm p={holm[i]:.4f}")
gap = {n: np.mean([r["ar"] for r in rows if r["n"] == n and r["method"] == "ideal"]) -
          np.mean([r["ar"] for r in rows if r["n"] == n and r["method"] == "raw"]) for n in SIZES}
print("\nideal - raw gap:", {n: round(v, 4) for n, v in gap.items()})
for n in SIZES:
    for m in ["readout-mit", "zne2", "zne3"]:
        mm = np.mean([r["ar"] for r in rows if r["n"] == n and r["method"] == m])
        rr = np.mean([r["ar"] for r in rows if r["n"] == n and r["method"] == "raw"])
        print(f"n={n:>2} {m:12s} recovers {(mm - rr) / gap[n] * 100:6.1f}% of the gap")
print(f"saved {OUT}")
