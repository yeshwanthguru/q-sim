"""Direct test of the claim 'with a parallel QPU queue, async lookahead D hides latency L only if L < D x T'.
Plans (noisy x1 QAOA, 128 shots, surrogate pick; same construction as sensitivity.py) are computed once per
instance and reused. Per robot speed, T = median greedy batch duration (over all 12x8 batches). Latencies are
L = m x T, m in M_GRID; lookahead D in DEPTHS; async mode, parallel queue (serial_queue=False), 50 Hz, n=10,
12 streams x 8 batches. ratio = async stream total / greedy-only stream total (per stream).
'Largest L/T with benefit' = largest grid m whose median ratio <= 0.98 (also reported: largest m whose benefit is
also Holm-significant, paired Wilcoxon of ratio-1 vs 0 over all speed x D x m cells).
Usage: python experiments/parallel_queue_test.py [streams=12] [out=results/parallel_queue_test.csv] [procs=4]
"""
import csv
import math
import os
import sys
import time
from multiprocessing import Pool, get_context

import numpy as np
from scipy.stats import wilcoxon

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

STREAMS = int(sys.argv[1]) if len(sys.argv) > 1 else 12
OUT = sys.argv[2] if len(sys.argv) > 2 else "results/parallel_queue_test.csv"
PROCS = min(int(sys.argv[3]) if len(sys.argv) > 3 else 4, 4)
B, N, RATE, SHOTS = 8, 10, 50, 128
SPEEDS = [0.25, 0.5, 1.0]
DEPTHS = [1, 2, 3, 4, 6]
M_GRID = [0.25, 0.5, 0.75, 1, 1.5, 2, 3, 4, 6]
MAX_T = 120.0
THRESH = 0.98
PLANS = {}
T_OF = {}


def make_plan(args):
    s, k = args
    from quantum_poc import AerNoisyBackend
    from quantum_poc.qaoa import make_makespan_instance, tune, qaoa_circuit, best_bitstring
    inst = make_makespan_instance(N, seed=51000 + 100 * s + k)
    g, b, _ = tune(inst, 2, seed=k)
    counts = AerNoisyBackend(1.0).run(qaoa_circuit(inst, g, b), SHOTS, seed=s * 100 + k).counts
    return (s, k), (inst.pts, int(best_bitstring(inst, counts), 2))


def greedy_job(speed):
    from quantum_poc.loopsim import run_episode
    return speed, [[run_episode(PLANS[(s, k)][0], None, 0.0, "none", RATE, speed=speed, max_t=MAX_T)["makespan"]
                    for k in range(B)] for s in range(STREAMS)]


def stream_total(speed, s, L, D, cache):
    """Async, parallel-queue stream total (same logic as loopsim.stream_total_time). Episode results depend only on
    the tick-quantised remaining latency, so they are cached."""
    from quantum_poc.loopsim import run_episode
    starts, t = [], 0.0
    for k in range(B):
        pts, x = PLANS[(s, k)]
        req = 0.0 if k < D else starts[k - D]
        rem = max(0.0, req + L - t)
        key = (s, k, math.ceil(rem * RATE - 1e-9))
        if key not in cache:
            cache[key] = run_episode(pts, x, rem, "async", RATE, speed=speed, max_t=MAX_T)["makespan"]
        starts.append(t)
        t += cache[key]
    return t


def run_speed_stream(args):
    speed, s = args
    T = T_OF[speed]
    cache, rows = {}, []
    for D in DEPTHS:
        for m in M_GRID:
            rows.append(dict(speed=speed, stream=s, lookahead=D, lat_over_T=m, latency=m * T, T=T,
                             total=stream_total(speed, s, m * T, D, cache)))
    return rows


if __name__ == "__main__":
    t0 = time.time()
    with Pool(PROCS) as pool:
        PLANS.update(dict(pool.map(make_plan, [(s, k) for s in range(STREAMS) for k in range(B)], chunksize=4)))
    print(f"plans built: {len(PLANS)} ({time.time() - t0:.0f}s)", flush=True)
    with get_context("fork").Pool(min(PROCS, 3)) as pool:
        greedy = dict(pool.map(greedy_job, SPEEDS))
    for sp in SPEEDS:
        T_OF[sp] = float(np.median(np.array(greedy[sp])))
    print("T (median greedy batch duration, s):", {sp: round(T_OF[sp], 2) for sp in SPEEDS}, flush=True)
    with get_context("fork").Pool(PROCS) as pool:
        res = []
        for r in pool.imap_unordered(run_speed_stream, [(sp, s) for sp in SPEEDS for s in range(STREAMS)]):
            res.extend(r)
    for r in res:
        g = sum(greedy[r["speed"]][r["stream"]])
        r["greedy_total"], r["ratio"] = g, r["total"] / g
    res.sort(key=lambda r: (r["speed"], r["lookahead"], r["lat_over_T"], r["stream"]))
    os.makedirs(os.path.dirname(OUT) or ".", exist_ok=True)
    cols = ["speed", "stream", "lookahead", "lat_over_T", "latency", "T", "total", "greedy_total", "ratio"]
    with open(OUT, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(res)

    cells = {}
    for r in res:
        cells.setdefault((r["speed"], r["lookahead"], r["lat_over_T"]), []).append(r["ratio"])
    keys = list(cells)
    pv = []
    for k in keys:
        v = np.array(cells[k]) - 1.0
        try:
            pv.append(wilcoxon(v).pvalue if np.any(v != 0) else 1.0)
        except ValueError:
            pv.append(1.0)
    order = np.argsort(pv)
    holm, prev = {}, 0.0
    for rank, i in enumerate(order):
        prev = max(prev, min(1.0, pv[i] * (len(keys) - rank)))
        holm[keys[i]] = prev
    med = {k: float(np.median(v)) for k, v in cells.items()}
    sig = {k: holm[k] < 0.05 and med[k] < 1 for k in keys}

    print(f"\n{STREAMS} streams x {B} batches, async, parallel queue, {RATE} Hz, n={N}. Holm over {len(keys)} tests.")
    print("largest L/T = largest grid value with median ratio <= 0.98; '(sig)' = largest also Holm-significant (<1).")
    print(f"{'speed':>5} {'T(s)':>5} {'D':>2} | {'maxL/T':>6} {'maxL/T sig':>10} | {'benefit@0.5':>11} {'benefit@1.0':>11} | {'ratio@L/T=D':>12}")
    for sp in SPEEDS:
        for D in DEPTHS:
            ok = [m for m in M_GRID if med[(sp, D, m)] <= THRESH]
            oks = [m for m in ok if sig[(sp, D, m)]]
            b = lambda m: f"{100 * (1 - med[(sp, D, m)]):10.1f}%"
            rD = f"{med[(sp, D, D)]:.3f}{'*' if sig[(sp, D, D)] else ' '}" if D in M_GRID else "n/a"
            print(f"{sp:5.2f} {T_OF[sp]:5.2f} {D:2d} | {max(ok) if ok else 'none':>6} {max(oks) if oks else 'none':>10} | "
                  f"{b(0.5):>11} {b(1):>11} | {rD:>12}")
    print("\nmedian ratio by L/T ('*' = Holm-significantly < 1):")
    print(f"{'speed':>5} {'D':>2} | " + " ".join(f"{m:>7g}" for m in M_GRID))
    for sp in SPEEDS:
        for D in DEPTHS:
            print(f"{sp:5.2f} {D:2d} | " + " ".join(f"{med[(sp, D, m)]:6.3f}{'*' if sig[(sp, D, m)] else ' '}" for m in M_GRID))
    print(f"\nsaved {OUT}  total runtime {time.time() - t0:.0f}s")
