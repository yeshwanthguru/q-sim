"""Stronger classical baselines vs noisy QAOA + true-cost re-rank (same instances/seeds as classical_rerank).

Methods (quality = TRUE makespan / optimum, 1.000 optimal):
  SA-true                 simulated annealing on the true cost T, budget = SHOTS true evaluations
  SA-surrogate+rerank     simulated annealing on the Ising surrogate C (SHOTS surrogate evals), then the
                          visited states are re-ranked by true cost (<= SHOTS extra true evals)
  exact-enumeration       argmin of inst.T over all 2^n states (certified optimum; 2^n true evals)
  QAOA-noisy-x1+rerank    reference: 128 noisy shots, best by true cost (same code path as classical_rerank)
Usage: python experiments/classical_strong.py [instances=40] [sizes=10,12,14] [out=results/classical_strong.csv]
"""
import csv
import os
import sys
import time
from collections import defaultdict

import numpy as np
from scipy.stats import wilcoxon

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from quantum_poc import AerNoisyBackend
from quantum_poc.qaoa import make_makespan_instance, tune, qaoa_circuit

N_INST = int(sys.argv[1]) if len(sys.argv) > 1 else 40
SIZES = [int(s) for s in sys.argv[2].split(",")] if len(sys.argv) > 2 else [10, 12, 14]
OUT = sys.argv[3] if len(sys.argv) > 3 else "results/classical_strong.csv"
SHOTS, P_DEPTH = 128, 2
noisy = AerNoisyBackend(1.0)
REF = "QAOA-noisy-x1+rerank"


def anneal(cost, n, budget, rng):
    """Single-bit-flip Metropolis SA with geometric cooling; exactly `budget` cost evaluations.
    Scale T0 = mean |delta| over the n one-flip neighbours of the random start (these evals count).
    Returns the list of visited states (with repeats) and the budget used."""
    x = int(rng.integers(0, 2 ** n))
    fx = cost[x]
    visited = [x]
    deltas = []
    for q in range(n):
        y = x ^ (1 << q)
        visited.append(y)
        deltas.append(abs(cost[y] - fx))
    t0 = max(float(np.mean(deltas)), 1e-12)
    steps = budget - len(visited)
    alpha = 0.02 ** (1.0 / max(steps - 1, 1))  # T0 -> 0.02*T0
    temp = t0
    for _ in range(steps):
        y = x ^ (1 << int(rng.integers(0, n)))
        fy = cost[y]
        visited.append(y)
        if fy <= fx or rng.random() < np.exp(-(fy - fx) / temp):
            x, fx = y, fy
        temp *= alpha
    return visited


def best_true(inst, xs):
    xs = np.asarray(xs)
    return int(xs[np.argmin(inst.T[xs])])


def counts_to_xs(counts):
    return [int(k, 2) for k, v in counts.items() for _ in range(v)]


rows = []
t_start = time.time()
for n in SIZES:
    for k in range(N_INST):
        inst = make_makespan_instance(n, seed=5000 + 100 * n + k)  # identical to classical_rerank
        best = float(inst.T.min())
        res = {}

        t = time.perf_counter()
        v = anneal(inst.T, n, SHOTS, np.random.default_rng(10_000 + k))
        x = best_true(inst, v)
        res["SA-true"] = (x, SHOTS, 0, time.perf_counter() - t)

        t = time.perf_counter()
        v = anneal(inst.C, n, SHOTS, np.random.default_rng(20_000 + k))
        u = np.unique(v)
        x = best_true(inst, u)
        res["SA-surrogate+rerank"] = (x, len(u), SHOTS, time.perf_counter() - t)

        t = time.perf_counter()
        x = int(np.argmin(inst.T))
        res["exact-enumeration"] = (x, 2 ** n, 0, time.perf_counter() - t)

        t = time.perf_counter()
        g, b, _ = tune(inst, P_DEPTH, seed=k)
        xs = counts_to_xs(noisy.run(qaoa_circuit(inst, g, b), SHOTS, seed=k).counts)
        x = best_true(inst, xs)
        res[REF] = (x, len(set(xs)), 0, time.perf_counter() - t)  # tuning uses statevector energy, not counted as evals

        for m, (x, et, es, sec) in res.items():
            rows.append(dict(method=m, n=n, inst=k, gap=float(inst.T[x] / best),
                             optimal=float(inst.T[x] <= best + 1e-12),
                             evals_true=et, evals_surrogate=es, wall_s=sec))
    print(f"n={n} done ({time.time() - t_start:.0f}s)", flush=True)

os.makedirs(os.path.dirname(OUT) or ".", exist_ok=True)
with open(OUT, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=["method", "n", "inst", "gap", "optimal", "evals_true", "evals_surrogate", "wall_s"])
    w.writeheader()
    w.writerows(rows)


def holm(ps):
    order = np.argsort(ps)
    out, run = np.zeros(len(ps)), 0.0
    for i, j in enumerate(order):
        run = max(run, min(1.0, (len(ps) - i) * ps[j]))
        out[j] = run
    return out


for n in SIZES:
    by = defaultdict(list)
    for r in rows:
        if r["n"] == n:
            by[r["method"]].append(r)
    ref = np.array([r["gap"] for r in by[REF]])
    others = [m for m in by if m != REF]
    ps = []
    for m in others:
        d = np.array([r["gap"] for r in by[m]]) - ref
        ps.append(1.0 if not np.any(d != 0) else wilcoxon(d).pvalue)
    padj = dict(zip(others, holm(np.array(ps)))) if ps else {}
    praw = dict(zip(others, ps))
    print(f"\n== n={n}: {N_INST} instances, budget {SHOTS} evals/shots; Wilcoxon vs QAOA, Holm over {len(others)} ==")
    print(f"{'method':22s} {'ratio':>7} {'P(opt)':>7} {'true ev':>8} {'sur ev':>7} {'ms/inst':>9} {'p':>7} {'p_Holm':>7}")
    for m, rs in by.items():
        g = np.mean([r["gap"] for r in rs])
        po = np.mean([r["optimal"] for r in rs])
        et = np.mean([r["evals_true"] for r in rs])
        es = np.mean([r["evals_surrogate"] for r in rs])
        ms = 1000 * np.mean([r["wall_s"] for r in rs])
        p = f"{praw[m]:7.3f}" if m in praw else "      -"
        ph = f"{padj[m]:7.3f}" if m in padj else "      -"
        print(f"{m:22s} {g:7.4f} {po:7.2f} {et:8.1f} {es:7.1f} {ms:9.2f} {p} {ph}")
print(f"saved {OUT}; total {time.time() - t_start:.0f}s")
