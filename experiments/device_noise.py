"""Generic noise model vs a calibration-snapshot device model (offline, no hardware used).
Objective A, p = 2, 128 shots. The device run includes routing onto the heavy-hex coupling map, so
circuits are deeper than on the all-to-all generic model. Paired Wilcoxon, Holm per n.
Usage: python experiments/device_noise.py [instances=20] [sizes=10,12,14] [out=results/device_noise.csv]
"""
import csv
import os
import sys

import numpy as np
from scipy.stats import wilcoxon

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from quantum_poc import AerIdealBackend, AerNoisyBackend
from quantum_poc.device_backend import FakeDeviceBackend
from quantum_poc.qaoa import make_instance, tune, qaoa_circuit, score_counts
from quantum_poc.classical import random_sampling

N_INST = int(sys.argv[1]) if len(sys.argv) > 1 else 20
SIZES = [int(s) for s in sys.argv[2].split(",")] if len(sys.argv) > 2 else [10, 12, 14]
OUT = sys.argv[3] if len(sys.argv) > 3 else "results/device_noise.csv"
SHOTS = 128
backends = {"ideal": AerIdealBackend(), "generic-x1": AerNoisyBackend(1.0), "device-sherbrooke": FakeDeviceBackend()}

rows = []
for n in SIZES:
    for k in range(N_INST):
        inst = make_instance(n, seed=9000 + k)
        g, b, _ = tune(inst, 2, seed=k)
        qc = qaoa_circuit(inst, g, b)
        rows.append(dict(n=n, inst=k, backend="random", ar_mean=0.5, ar_best=random_sampling(inst, SHOTS, k),
                         p_opt=float("nan"), depth=0, two_q=0))
        for name, be in backends.items():
            r = be.run(qc, SHOTS, seed=k)
            m = score_counts(inst, r.counts)
            rows.append(dict(n=n, inst=k, backend=name, depth=r.timing.get("depth", 0),
                             two_q=r.timing.get("two_qubit_gates", 0), **m))
    print(f"n={n} done", flush=True)

os.makedirs(os.path.dirname(OUT), exist_ok=True)
with open(OUT, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=["n", "inst", "backend", "depth", "two_q", "ar_mean", "ar_best", "p_opt"])
    w.writeheader()
    w.writerows(rows)

rng = np.random.default_rng(0)


def med_ci(v):
    v = np.asarray(v, float)
    return np.median(v), *np.percentile([np.median(rng.choice(v, len(v))) for _ in range(1000)], [2.5, 97.5])


print(f"\n{N_INST} instances, p=2, {SHOTS} shots (medians, 95% bootstrap CI)")
print(f"{'n':>3} {'backend':20s} {'AR_mean':>22} {'AR_best':>22} {'2q gates':>9} {'depth':>6}")
tests = []
for n in SIZES:
    for name in ["random", "ideal", "generic-x1", "device-sherbrooke"]:
        rs = [r for r in rows if r["n"] == n and r["backend"] == name]
        a, b = med_ci([r["ar_mean"] for r in rs]), med_ci([r["ar_best"] for r in rs])
        print(f"{n:>3} {name:20s} {a[0]:6.3f} [{a[1]:.3f},{a[2]:.3f}] {b[0]:6.3f} [{b[1]:.3f},{b[2]:.3f}] "
              f"{np.median([r['two_q'] for r in rs]):9.0f} {np.median([r['depth'] for r in rs]):6.0f}")
    dev = np.array([r["ar_mean"] for r in rows if r["n"] == n and r["backend"] == "device-sherbrooke"])
    gen = np.array([r["ar_mean"] for r in rows if r["n"] == n and r["backend"] == "generic-x1"])
    devb = np.array([r["ar_best"] for r in rows if r["n"] == n and r["backend"] == "device-sherbrooke"])
    rnd = np.array([r["ar_best"] for r in rows if r["n"] == n and r["backend"] == "random"])
    for label, d in [("device vs generic-x1 (AR_mean)", dev - gen), ("device vs random (AR_best)", devb - rnd)]:
        try:
            pv = wilcoxon(d).pvalue if np.any(d != 0) else 1.0
        except ValueError:
            pv = 1.0
        tests.append((n, label, float(np.mean(d)), pv))
order = np.argsort([t[3] for t in tests])
holm, prev = {}, 0.0
for rank, i in enumerate(order):
    prev = max(prev, min(1.0, tests[i][3] * (len(tests) - rank)))
    holm[i] = prev
print("\nPaired tests (Holm over all rows):")
for i, (n, label, md, pv) in enumerate(tests):
    print(f"n={n:>2} {label:34s} mean diff {md:+.3f} p={pv:.4f} Holm p={holm[i]:.4f}")
print(f"saved {OUT}")
