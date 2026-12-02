"""RQ2 latency study (v2: makespan-aligned objective).

Planner quality is computed once per instance, then timing is varied on a virtual clock in a
PyBullet loop. Quantum planner: QAOA on a least-squares Ising surrogate of the true
makespan (noisy x1 sim, 128 shots, picks the lowest-surrogate-energy sample). Classical
planner: 1-flip local search directly on the TRUE makespan. Oracle: exact argmin of true makespan.
Usage: python experiments/latency_study.py [instances=40] [n=10] [out=results/latency_v2.csv]
"""
import csv
import os
import sys
import time
from collections import defaultdict

import numpy as np
from scipy.stats import spearmanr, wilcoxon

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from quantum_poc import AerNoisyBackend
from quantum_poc.qaoa import make_makespan_instance, tune, qaoa_circuit, best_bitstring
from quantum_poc.classical import local_search_best
from quantum_poc.loopsim import run_episode

N_INST = int(sys.argv[1]) if len(sys.argv) > 1 else 40
N = int(sys.argv[2]) if len(sys.argv) > 2 else 10
OUT = sys.argv[3] if len(sys.argv) > 3 else "results/latency_v3.csv"
RATES = [10, 50, 100]
LATENCIES = [0.0, 0.01, 0.1, 1.0, 10.0]
SHOTS, P_DEPTH = 128, 2
backend = AerNoisyBackend(1.0)
rng_boot = np.random.default_rng(0)

os.makedirs(os.path.dirname(OUT), exist_ok=True)
rows, quality, t0 = [], [], time.time()
for k in range(N_INST):
    inst = make_makespan_instance(N, seed=777 + k)
    x_opt = int(np.argmin(inst.T))
    tc = time.perf_counter()
    x_cls = local_search_best(inst, seed=k, cost=inst.T)
    cls_latency = time.perf_counter() - tc
    g, b, _ = tune(inst, P_DEPTH, seed=k)
    counts = backend.run(qaoa_circuit(inst, g, b), SHOTS, seed=k).counts
    x_q = int(best_bitstring(inst, counts), 2)
    x_sur = int(np.argmin(inst.C))
    # --- fairness variants ---
    tc = time.perf_counter()
    x_cs = local_search_best(inst, seed=k)                       # classical on the SAME surrogate QAOA sees
    cs_latency = time.perf_counter() - tc
    x_rr = int(min(counts, key=lambda s: inst.T[int(s, 2)]), 2)  # QAOA samples re-ranked by TRUE cost
    x_rand = int(np.argmin(inst.T[np.random.default_rng(k).integers(0, 2 ** N, SHOTS)]))
    x_rand = int(np.random.default_rng(k).integers(0, 2 ** N, SHOTS)[x_rand])  # control: random 128, true-cost rerank
    quality.append(dict(cs_gap=inst.T[x_cs] / inst.T.min(), rr_gap=inst.T[x_rr] / inst.T.min(),
                        rnd_rr_gap=inst.T[x_rand] / inst.T.min(),
                        spearman=spearmanr(inst.C, inst.T)[0],
                        sur_gap=inst.T[x_sur] / inst.T.min(),      # surrogate optimum, true cost / best
                        q_gap=inst.T[x_q] / inst.T.min(),          # QAOA sample, true cost / best
                        cls_gap=inst.T[x_cls] / inst.T.min(),
                        rand_gap=float(np.median(inst.T)) / inst.T.min()))
    for rate in RATES:
        def log(method, lat, res):
            rows.append(dict(inst=k, rate=rate, method=method, latency=lat, **res))
        log("greedy-only", 0.0, run_episode(inst.pts, None, 0.0, "none", rate))
        log("oracle-optimum", 0.0, run_episode(inst.pts, x_opt, 0.0, "async", rate))
        log("classical-sync", cls_latency, run_episode(inst.pts, x_cls, cls_latency, "sync", rate))
        log("classical-surrogate-sync", cs_latency, run_episode(inst.pts, x_cs, cs_latency, "sync", rate))
        log("random128-rerank-sync", 0.0, run_episode(inst.pts, x_rand, 0.0, "sync", rate))
        for L in LATENCIES:
            log("quantum-rerank-async", L, run_episode(inst.pts, x_rr, L, "async", rate))
            log("quantum-async", L, run_episode(inst.pts, x_q, L, "async", rate))
            log("quantum-sync", L, run_episode(inst.pts, x_q, L, "sync", rate))
    if (k + 1) % 10 == 0:
        print(f"instance {k + 1}/{N_INST} ({time.time() - t0:.0f}s)", flush=True)

with open(OUT, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=["inst", "rate", "method", "latency", "makespan", "plan_used", "stall"])
    w.writeheader()
    w.writerows(rows)

print("\n== Planner quality (true makespan-proxy / best possible; 1.00 = optimal) ==")
qm = lambda key: np.median([q[key] for q in quality])
print(f"surrogate rank corr (Spearman): {qm('spearman'):.2f}")
print(f"random assignment {qm('rand_gap'):.3f} | surrogate optimum {qm('sur_gap'):.3f} | "
      f"QAOA sample {qm('q_gap'):.3f} | classical local search {qm('cls_gap'):.3f}")
print(f"variants: classical-on-surrogate {qm('cs_gap'):.3f} | QAOA + true-cost rerank {qm('rr_gap'):.3f} | "
      f"random-128 + true-cost rerank (control) {qm('rnd_rr_gap'):.3f}")

base = {(r["inst"], r["rate"]): r["makespan"] for r in rows if r["method"] == "greedy-only"}
agg = defaultdict(list)
for r in rows:
    agg[(r["rate"], r["method"], round(r["latency"], 3) if r["method"].startswith("quantum") else 0)].append(
        (r["makespan"] / base[(r["inst"], r["rate"])], r["plan_used"]))


def ci(v):
    boots = [np.median(rng_boot.choice(v, len(v))) for _ in range(1000)]
    return np.percentile(boots, [2.5, 97.5])


print(f"\nmedian ratio = makespan / greedy-only over {N_INST} instances (<1 better); 95% bootstrap CI; "
      f"Wilcoxon p vs 1 (uncorrected)")
print(f"{'rate':>5} {'method':16s} {'lat(s)':>7} {'ratio':>7} {'95% CI':>15} {'p':>7} {'plan used':>10} {'deadline':>9}")
for key in sorted(agg):
    rate, method, lat = key
    v = np.array([x[0] for x in agg[key]])
    used = np.mean([x[1] for x in agg[key]])
    lo, hi = ci(v)
    try:
        pv = wilcoxon(v - 1.0).pvalue if np.any(v != 1.0) else 1.0
    except ValueError:
        pv = 1.0
    dl = ("met" if lat <= 1 / rate else "MISSED") if method.startswith("quantum") else "-"
    print(f"{rate:>5} {method:16s} {lat:7.3f} {np.median(v):7.3f} [{lo:5.3f},{hi:5.3f}] {pv:7.3f} {used:10.2f} {dl:>9}")
print(f"saved {OUT}")
