"""Lookahead-depth study: how many batches of lookahead hide a given QPU latency, and does a serial
QPU queue limit it? Planner quality (noisy x1 QAOA, surrogate pick) is computed once per batch; only
timing varies. Totals are compared with the greedy-only fallback, per stream.
Usage: python experiments/lookahead_study.py [streams=12] [K=16] [n=10] [out=results/lookahead.csv]
       [latencies=5,10,30,60] [depths=1,2,4,8,16]
"""
import csv
import os
import sys
import time

import numpy as np
from scipy.stats import wilcoxon

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from quantum_poc import AerNoisyBackend
from quantum_poc.qaoa import make_makespan_instance, tune, qaoa_circuit, best_bitstring
from quantum_poc.loopsim import run_episode, stream_total_time

STREAMS = int(sys.argv[1]) if len(sys.argv) > 1 else 12
K = int(sys.argv[2]) if len(sys.argv) > 2 else 16
N = int(sys.argv[3]) if len(sys.argv) > 3 else 10
OUT = sys.argv[4] if len(sys.argv) > 4 else "results/lookahead.csv"
RATE, SHOTS = 50, 128
LATENCIES = [float(x) for x in sys.argv[5].split(",")] if len(sys.argv) > 5 else [5.0, 10.0, 30.0, 60.0]
DEPTHS = [int(x) for x in sys.argv[6].split(",")] if len(sys.argv) > 6 else [1, 2, 4, 8, 16]
backend = AerNoisyBackend(1.0)

rows, t0 = [], time.time()
for s in range(STREAMS):
    insts = [make_makespan_instance(N, seed=51000 + 100 * s + k) for k in range(K)]
    pts = [i.pts for i in insts]
    xs = []
    for k, inst in enumerate(insts):
        g, b, _ = tune(inst, 2, seed=k)
        counts = backend.run(qaoa_circuit(inst, g, b), SHOTS, seed=s * 100 + k).counts
        xs.append(int(best_bitstring(inst, counts), 2))
    greedy = sum(run_episode(p, None, 0.0, "none", RATE)["makespan"] for p in pts)
    rows.append(dict(stream=s, queue="-", mode="greedy-only", latency=0.0, lookahead=0, total=greedy))
    for queue in ["parallel", "serial"]:
        for mode in ["async", "sync"]:
            for L in LATENCIES:
                for D in DEPTHS:
                    tot = stream_total_time(pts, xs, L, D, mode, RATE, serial_queue=(queue == "serial"))
                    rows.append(dict(stream=s, queue=queue, mode=mode, latency=L, lookahead=D, total=tot))
    print(f"stream {s + 1}/{STREAMS} ({time.time() - t0:.0f}s)", flush=True)

os.makedirs(os.path.dirname(OUT), exist_ok=True)
with open(OUT, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=["stream", "queue", "mode", "latency", "lookahead", "total"])
    w.writeheader()
    w.writerows(rows)

base = {r["stream"]: r["total"] for r in rows if r["mode"] == "greedy-only"}
groups = {}
for r in rows:
    if r["mode"] != "greedy-only":
        groups.setdefault((r["queue"], r["mode"], r["latency"], r["lookahead"]), []).append(r["total"] / base[r["stream"]])
tests = []
for key, v in groups.items():
    v = np.array(v)
    try:
        pv = wilcoxon(v - 1.0).pvalue if np.any(v != 1.0) else 1.0
    except ValueError:
        pv = 1.0
    tests.append((key, float(np.median(v)), pv))
order = np.argsort([t[2] for t in tests])
holm, prev = {}, 0.0
for rank, i in enumerate(order):
    prev = max(prev, min(1.0, tests[i][2] * (len(tests) - rank)))
    holm[tests[i][0]] = prev
med = {t[0]: t[1] for t in tests}

print(f"\nmedian total time / greedy-only, {STREAMS} streams x {K} batches (n={N}); '*' = Holm-significantly BETTER than greedy,"
      f" '!' = significantly WORSE (Holm over {len(tests)} tests)")
for queue in ["parallel", "serial"]:
    for mode in ["async", "sync"]:
        print(f"\n[{queue} QPU queue, {mode}]   lookahead (batches) ->  " + "  ".join(f"{d:>7}" for d in DEPTHS))
        for L in LATENCIES:
            cells = []
            for D in DEPTHS:
                k = (queue, mode, L, D)
                mark = "*" if (holm[k] < 0.05 and med[k] < 1) else ("!" if (holm[k] < 0.05 and med[k] > 1) else " ")
                cells.append(f"{med[k]:6.3f}{mark}")
            print(f"  latency {L:5.0f} s                         " + "  ".join(cells))
print(f"saved {OUT}")
