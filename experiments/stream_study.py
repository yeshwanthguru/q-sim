"""Long-task scenario: a stream of K waypoint batches, planned with lookahead (pipelining).

Batch k+1 is announced when batch k starts, so its plan request is sent then and takes latency L.
If the plan is ready when batch k+1 begins (L < duration of batch k) the latency is hidden; otherwise
the robots use the greedy fallback (async) or wait (sync) for the REMAINING latency only.
Each batch restarts the robots from their corner positions (a simplification).
Usage: python experiments/stream_study.py [streams=20] [K=8] [n=10] [out=results/stream.csv]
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
from quantum_poc.classical import local_search_best
from quantum_poc.loopsim import run_episode

STREAMS = int(sys.argv[1]) if len(sys.argv) > 1 else 20
K = int(sys.argv[2]) if len(sys.argv) > 2 else 8
N = int(sys.argv[3]) if len(sys.argv) > 3 else 10
OUT = sys.argv[4] if len(sys.argv) > 4 else "results/stream.csv"
RATE, SHOTS = 50, 128
LATENCIES = [0.1, 1.0, 5.0, 10.0, 30.0, 60.0]
backend = AerNoisyBackend(1.0)


def stream_time(batches, xs, L, mode):
    """Total time to finish all batches. xs[k] = assignment for batch k (None = greedy)."""
    total, prev = 0.0, 0.0
    for k, (inst, x) in enumerate(zip(batches, xs)):
        remaining = L if k == 0 else max(0.0, L - prev)
        r = run_episode(inst.pts, x, remaining, mode, RATE)
        prev = r["makespan"]
        total += prev
    return total


rows, t0 = [], time.time()
for s in range(STREAMS):
    batches = [make_makespan_instance(N, seed=31000 + 100 * s + k) for k in range(K)]
    x_opt, x_cls, x_q, x_rr = [], [], [], []
    for k, inst in enumerate(batches):
        x_opt.append(int(np.argmin(inst.T)))
        x_cls.append(local_search_best(inst, seed=k, cost=inst.T))
        g, b, _ = tune(inst, 2, seed=k)
        counts = backend.run(qaoa_circuit(inst, g, b), SHOTS, seed=s * 100 + k).counts
        x_q.append(int(best_bitstring(inst, counts), 2))
        x_rr.append(int(min(counts, key=lambda c: inst.T[int(c, 2)]), 2))

    def log(method, L, tot):
        rows.append(dict(stream=s, method=method, latency=L, total=tot))

    log("greedy-only", 0.0, stream_time(batches, [None] * K, 0.0, "none"))
    log("oracle-optimum", 0.0, stream_time(batches, x_opt, 0.0, "async"))
    log("classical-sync", 0.001, stream_time(batches, x_cls, 0.001, "sync"))
    for L in LATENCIES:
        log("quantum-async", L, stream_time(batches, x_q, L, "async"))
        log("quantum-sync", L, stream_time(batches, x_q, L, "sync"))
        log("quantum-rerank-async", L, stream_time(batches, x_rr, L, "async"))
    print(f"stream {s + 1}/{STREAMS} ({time.time() - t0:.0f}s)", flush=True)

os.makedirs(os.path.dirname(OUT), exist_ok=True)
with open(OUT, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=["stream", "method", "latency", "total"])
    w.writeheader()
    w.writerows(rows)

base = {r["stream"]: r["total"] for r in rows if r["method"] == "greedy-only"}
groups = {}
for r in rows:
    if r["method"] != "greedy-only":
        groups.setdefault((r["method"], r["latency"]), []).append(r["total"] / base[r["stream"]])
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
    holm[i] = prev
rng = np.random.default_rng(0)
print(f"\nmedian total time / greedy-only over {STREAMS} streams of {K} batches (n={N}); lower is better; Holm over {len(tests)} tests")
print(f"{'method':22s} {'lat(s)':>7} {'ratio':>7} {'95% CI':>15} {'Holm p':>8}")
for i, ((m, L), med, pv) in sorted(enumerate(tests), key=lambda t: (t[1][0][0], t[1][0][1])):
    v = np.array(groups[(m, L)])
    lo, hi = np.percentile([np.median(rng.choice(v, len(v))) for _ in range(1000)], [2.5, 97.5])
    sig = "better" if (holm[i] < 0.05 and med < 1) else ("worse" if holm[i] < 0.05 else "n.s.")
    print(f"{m:22s} {L:7.3f} {med:7.3f} [{lo:5.3f},{hi:5.3f}] {holm[i]:8.4f} {sig}")
print(f"saved {OUT}")
