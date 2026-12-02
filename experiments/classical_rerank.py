"""Is QAOA's benefit with true-cost re-ranking just 'sampling near the surrogate optimum'?

Every proposer gets the same re-ranking by TRUE makespan cost and (except the Hamming ball) the
same 128-sample budget. Quality = true cost / best possible (1.000 optimal).
Usage: python experiments/classical_rerank.py [instances=40] [sizes=10,12] [out=results/classical_rerank.csv]
"""
import csv
import os
import sys
from collections import defaultdict
from itertools import combinations

import numpy as np
from scipy.stats import wilcoxon

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from quantum_poc import AerIdealBackend, AerNoisyBackend
from quantum_poc.qaoa import make_makespan_instance, tune, qaoa_circuit
from quantum_poc.classical import local_search_best

N_INST = int(sys.argv[1]) if len(sys.argv) > 1 else 40
SIZES = [int(s) for s in sys.argv[2].split(",")] if len(sys.argv) > 2 else [10, 12]
OUT = sys.argv[3] if len(sys.argv) > 3 else "results/classical_rerank.csv"
SHOTS, P_DEPTH = 128, 2
ideal, noisy = AerIdealBackend(), AerNoisyBackend(1.0)
rng_boot = np.random.default_rng(0)


def rerank(inst, xs):
    xs = np.asarray(xs)
    return int(xs[np.argmin(inst.T[xs])])


def counts_to_xs(counts):
    return [int(k, 2) for k, v in counts.items() for _ in range(v)]


def boltzmann_matched(inst, target_mean, rng):
    """Sample SHOTS states from exp(-beta*C) with beta chosen so mean surrogate energy matches QAOA's."""
    lo, hi = 0.0, 200.0
    for _ in range(60):
        beta = (lo + hi) / 2
        w = np.exp(-beta * (inst.C - inst.C.min()))
        w /= w.sum()
        if (w * inst.C).sum() > target_mean:
            lo = beta
        else:
            hi = beta
    return rng.choice(len(inst.C), SHOTS, p=w)


rows = []
for n in SIZES:
    for k in range(N_INST):
        inst = make_makespan_instance(n, seed=5000 + 100 * n + k)
        rng = np.random.default_rng(k)
        best = inst.T.min()
        g, b, _ = tune(inst, P_DEPTH, seed=k)
        qc = qaoa_circuit(inst, g, b)
        xs_q1 = counts_to_xs(noisy.run(qc, SHOTS, seed=k).counts)
        xs_q0 = counts_to_xs(ideal.run(qc, SHOTS, seed=k).counts)
        x_sur = int(np.argmin(inst.C))
        ball = [x_sur] + [x_sur ^ (1 << i) for i in range(n)] + [x_sur ^ (1 << i) ^ (1 << j) for i, j in combinations(range(n), 2)]
        flips = x_sur ^ (rng.random((SHOTS, n)) < 0.15).astype(int).dot(1 << np.arange(n))
        picks = {
            "random-128": rerank(inst, rng.integers(0, 2 ** n, SHOTS)),
            "flip-neighbourhood(0.15)": rerank(inst, flips),
            "hamming<=2-ball": rerank(inst, ball),
            "boltzmann-matched": rerank(inst, boltzmann_matched(inst, float(np.mean(inst.C[xs_q1])), rng)),
            "QAOA-ideal": rerank(inst, xs_q0),
            "QAOA-noisy-x1": rerank(inst, xs_q1),
            "classical-local-search(true cost)": local_search_best(inst, seed=k, cost=inst.T),
        }
        for m, x in picks.items():
            rows.append(dict(n=n, inst=k, method=m, gap=inst.T[x] / best, optimal=float(inst.T[x] <= best + 1e-12)))
    print(f"n={n} done", flush=True)

os.makedirs(os.path.dirname(OUT), exist_ok=True)
with open(OUT, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=["n", "inst", "method", "gap", "optimal"])
    w.writeheader()
    w.writerows(rows)

for n in SIZES:
    by = defaultdict(list)
    for r in rows:
        if r["n"] == n:
            by[r["method"]].append(r)
    ref = np.array([r["gap"] for r in by["QAOA-noisy-x1"]])
    print(f"\n== n={n}: true-cost ratio after re-ranking (1.000 optimal), {N_INST} instances ==")
    print(f"{'method':36s} {'median':>7} {'mean':>7} {'P(opt)':>7} {'95% CI of mean':>16} {'p vs QAOA-x1':>13}")
    for m, rs in by.items():
        v = np.array([r["gap"] for r in rs])
        boots = [rng_boot.choice(v, len(v)).mean() for _ in range(1000)]
        lo, hi = np.percentile(boots, [2.5, 97.5])
        try:
            pv = wilcoxon(v - ref).pvalue if m != "QAOA-noisy-x1" and np.any(v != ref) else float("nan")
        except ValueError:
            pv = float("nan")
        print(f"{m:36s} {np.median(v):7.3f} {v.mean():7.3f} {np.mean([r['optimal'] for r in rs]):7.2f} "
              f"[{lo:6.3f},{hi:6.3f}] {pv:13.3f}")
print(f"saved {OUT}")
