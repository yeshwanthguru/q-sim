"""Is the device-model result specific to one calibration snapshot? Runs the same QAOA circuits on several
offline fake 127-qubit backends (no hardware, no account). Objective A, p = 2, 128 shots.
Paired Wilcoxon of best-of-128 against random sampling, Holm over all (device, n) rows.
Usage: python experiments/device_multi.py [instances=20] [sizes=10,12,14] [out=results/device_multi.csv]
"""
import csv
import os
import sys

import numpy as np
from scipy.stats import wilcoxon

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from quantum_poc.device_backend import FakeDeviceBackend
from quantum_poc.qaoa import make_instance, tune, qaoa_circuit, score_counts
from quantum_poc.classical import random_sampling

N_INST = int(sys.argv[1]) if len(sys.argv) > 1 else 20
SIZES = [int(s) for s in sys.argv[2].split(",")] if len(sys.argv) > 2 else [10, 12, 14]
OUT = sys.argv[3] if len(sys.argv) > 3 else "results/device_multi.csv"
DEVICES = ["FakeSherbrooke", "FakeBrisbane", "FakeKyoto", "FakeOsaka", "FakeCusco"]
SHOTS = 128
backends = {d: FakeDeviceBackend(d) for d in DEVICES}

rows = []
for n in SIZES:
    for k in range(N_INST):
        inst = make_instance(n, seed=9000 + k)
        g, b, _ = tune(inst, 2, seed=k)
        qc = qaoa_circuit(inst, g, b)
        rows.append(dict(n=n, inst=k, backend="random", ar_mean=0.5, ar_best=random_sampling(inst, SHOTS, k), two_q=0))
        for d, be in backends.items():
            r = be.run(qc, SHOTS, seed=k)
            m = score_counts(inst, r.counts)
            rows.append(dict(n=n, inst=k, backend=d, ar_mean=m["ar_mean"], ar_best=m["ar_best"],
                             two_q=r.timing.get("two_qubit_gates", 0)))
    print(f"n={n} done", flush=True)

os.makedirs(os.path.dirname(OUT), exist_ok=True)
with open(OUT, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=["n", "inst", "backend", "ar_mean", "ar_best", "two_q"])
    w.writeheader()
    w.writerows(rows)

tests = []
print(f"\n{N_INST} instances, p=2, {SHOTS} shots (medians)")
print(f"{'n':>3} {'backend':16s} {'AR_mean':>8} {'AR_best':>8} {'2q gates':>9}")
for n in SIZES:
    rnd = np.array([r["ar_best"] for r in rows if r["n"] == n and r["backend"] == "random"])
    for d in ["random"] + DEVICES:
        rs = [r for r in rows if r["n"] == n and r["backend"] == d]
        print(f"{n:>3} {d:16s} {np.median([r['ar_mean'] for r in rs]):8.3f} "
              f"{np.median([r['ar_best'] for r in rs]):8.3f} {np.median([r['two_q'] for r in rs]):9.0f}")
        if d != "random":
            diff = np.array([r["ar_best"] for r in rs]) - rnd
            try:
                pv = wilcoxon(diff).pvalue if np.any(diff != 0) else 1.0
            except ValueError:
                pv = 1.0
            tests.append((n, d, float(np.mean(diff)), pv))
order = np.argsort([t[3] for t in tests])
holm, prev = {}, 0.0
for rank, i in enumerate(order):
    prev = max(prev, min(1.0, tests[i][3] * (len(tests) - rank)))
    holm[i] = prev
print("\nbest-of-128 minus random (mean diff), Holm over all rows")
for i, (n, d, md, pv) in enumerate(tests):
    print(f"n={n:>2} {d:16s} {md:+.3f} p={pv:.4f} Holm p={holm[i]:.4f} {'*' if holm[i] < 0.05 else ''}")
print(f"saved {OUT}")
