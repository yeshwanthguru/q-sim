"""Tuned simulated-annealing baselines vs noisy QAOA + true-cost re-rank.

Per method (SA-true, SA-surrogate+rerank) the best of a 48-config grid is chosen, both pooled over sizes ('-tuned') and per size ('-tuned-persize'), on a SEPARATE tuning set
(seeds 90000+100*n+k, 20 instances/size, 3 SA repeats each; pooled over sizes, lowest mean true cost ratio),
then evaluated on the SAME instances as classical_strong.py (seeds 5000+100*n+k, 40 instances/size).
Grid: final-temp fraction {0.02,0.1,0.3,1.0} x T0 multiplier {0.5,1,2,4} x restarts {1x128, 2x64, 4x32} (total 128 evals).
QAOA rows are reused from results/classical_strong.csv (not recomputed); the default SA is re-run as a
reproducibility check of the instance seeds against that file.
Usage: python experiments/classical_tuned.py [instances=40] [sizes=10,12,14]
"""
import csv
import itertools
import json
import os
import sys
import time

import numpy as np
from scipy.stats import wilcoxon

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from quantum_poc.qaoa import make_makespan_instance

N_INST = int(sys.argv[1]) if len(sys.argv) > 1 else 40
SIZES = [int(s) for s in sys.argv[2].split(",")] if len(sys.argv) > 2 else [10, 12, 14]
N_TUNE, TUNE_REP, BUDGET = 20, 3, 128
STRONG = "results/classical_strong.csv"
OUT, OUT_CFG = "results/classical_tuned.csv", "results/classical_tuned_config.json"
QAOA = "QAOA-noisy-x1+rerank"
FRACS, T0S, RESTARTS = [0.02, 0.1, 0.3, 1.0], [0.5, 1.0, 2.0, 4.0], [1, 2, 4]
GRID = list(itertools.product(FRACS, T0S, RESTARTS))  # (final frac, T0 mult, restarts)
DEFAULT = (0.02, 1.0, 1)


def anneal(cost, n, budget, rng, frac, t0mult):
    x = int(rng.integers(0, 2 ** n))
    fx = cost[x]
    visited = [x]
    deltas = []
    for q in range(n):
        y = x ^ (1 << q)
        visited.append(y)
        deltas.append(abs(cost[y] - fx))
    t0 = max(float(np.mean(deltas)), 1e-12) * t0mult
    steps = budget - len(visited)
    alpha = frac ** (1.0 / max(steps - 1, 1))
    temp = t0
    for _ in range(steps):
        y = x ^ (1 << int(rng.integers(0, n)))
        fy = cost[y]
        visited.append(y)
        if fy <= fx or rng.random() < np.exp(-(fy - fx) / temp):
            x, fx = y, fy
        temp *= alpha
    return visited


def run_sa(inst, cost, cfg, seed):
    """Returns (best-by-true state, #unique states visited). Restarts share one rng stream."""
    frac, t0mult, r = cfg
    rng = np.random.default_rng(seed)
    v = []
    for _ in range(r):
        v += anneal(cost, inst.n, BUDGET // r, rng, frac, t0mult)
    u = np.unique(v)
    return int(u[np.argmin(inst.T[u])]), len(u)


def ratio(inst, x):
    return float(inst.T[x] / inst.T.min())


def holm(ps):
    order = np.argsort(ps)
    out, run = np.zeros(len(ps)), 0.0
    for i, j in enumerate(order):
        run = max(run, min(1.0, (len(ps) - i) * ps[j]))
        out[j] = run
    return out


def cfgname(c):
    return f"final={c[0]},T0x={c[1]},restarts={c[2]}x{BUDGET // c[2]}"


t_start = time.time()
tune_inst = [make_makespan_instance(n, seed=90000 + 100 * n + k) for n in SIZES for k in range(N_TUNE)]
METHODS = [("SA-true", "T", 10_000), ("SA-surrogate+rerank", "C", 20_000)]
selected, tune_table = {}, {}   # selected[(method, key)] with key in {"pooled", n}
for mname, attr, _ in METHODS:
    per = {cfg: {n: [] for n in SIZES} for cfg in GRID}
    for cfg in GRID:
        for i, inst in enumerate(tune_inst):
            cost = getattr(inst, attr)
            for rep in range(TUNE_REP):
                x, _ = run_sa(inst, cost, cfg, 7_000_000 + 1000 * i + rep)
                per[cfg][inst.n].append(ratio(inst, x))
    keys = {"pooled": lambda c: float(np.mean([v for n in SIZES for v in per[c][n]]))}
    for n in SIZES:
        keys[n] = (lambda n: lambda c: float(np.mean(per[c][n])))(n)
    tune_table[mname] = {}
    for key, f_ in keys.items():
        sc = {c: f_(c) for c in GRID}
        best = min(GRID, key=lambda c: (sc[c], c != DEFAULT))
        selected[(mname, key)] = best
        tune_table[mname][str(key)] = {cfgname(c): v for c, v in sc.items()}
        edges = [nm for nm, val, vs in [("final_frac", best[0], FRACS), ("T0_mult", best[1], T0S), ("restarts", best[2], RESTARTS)]
                 if val in (min(vs), max(vs))]
        print(f"{mname} [{key}]: {cfgname(best)} tune ratio {sc[best]:.4f} (default {sc[DEFAULT]:.4f}, worst {max(sc.values()):.4f}); "
              f"at grid edge in: {edges or 'none'} [{time.time() - t_start:.0f}s]", flush=True)

with open(OUT_CFG, "w") as f:
    json.dump(dict(selected={f"{m}|{k}": dict(final_temp_frac=c[0], t0_mult=c[1], restarts=c[2], evals_per_restart=BUDGET // c[2])
                             for (m, k), c in selected.items()},
                   tuning=dict(seeds="90000+100*n+k", n_per_size=N_TUNE, sizes=SIZES, repeats=TUNE_REP,
                               grid=dict(final_temp_frac=FRACS, t0_mult=T0S, restarts=RESTARTS),
                               criterion="mean true cost ratio; pooled over sizes or per size", scores=tune_table)), f, indent=2)

with open(STRONG) as f:
    strong = list(csv.DictReader(f))
qaoa = {(int(r["n"]), int(r["inst"])): r for r in strong if r["method"] == QAOA}
sa_old = {(r["method"], int(r["n"]), int(r["inst"])): float(r["gap"]) for r in strong}

rows, mism = [], 0
for n in SIZES:
    for k in range(N_INST):
        inst = make_makespan_instance(n, seed=5000 + 100 * n + k)
        for mname, attr, s0 in METHODS:
            cost = getattr(inst, attr)
            xd, _ = run_sa(inst, cost, DEFAULT, s0 + k)   # seed check vs classical_strong.csv
            if abs(ratio(inst, xd) - sa_old[(mname, n, k)]) > 1e-9:
                mism += 1
            for suffix, key in [("-tuned", "pooled"), ("-tuned-persize", n)]:
                cfg = selected[(mname, key)]
                x, nu = run_sa(inst, cost, cfg, s0 + k)
                et, es = (BUDGET, 0) if attr == "T" else (nu, BUDGET)
                rows.append(dict(method=mname + suffix, n=n, inst=k, gap=ratio(inst, x),
                                 optimal=float(inst.T[x] <= inst.T.min() + 1e-12), evals_true=et, evals_surrogate=es,
                                 config=cfgname(cfg)))
        q = qaoa[(n, k)]
        rows.append(dict(method=QAOA, n=n, inst=k, gap=float(q["gap"]), optimal=float(q["optimal"]),
                         evals_true=q["evals_true"], evals_surrogate=q["evals_surrogate"], config="from classical_strong.csv"))
        rows.append(dict(method="exact-enumeration", n=n, inst=k, gap=1.0, optimal=1.0, evals_true=2 ** n,
                         evals_surrogate=0, config="-"))
print(f"seed-reproducibility check vs classical_strong.csv (default SA): {mism} mismatches of {2 * N_INST * len(SIZES)}")

with open(OUT, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=["method", "n", "inst", "gap", "optimal", "evals_true", "evals_surrogate", "config"])
    w.writeheader()
    w.writerows(rows)

for n in SIZES:
    by = {}
    for r in rows:
        if r["n"] == n:
            by.setdefault(r["method"], []).append(r)
    ref = np.array([r["gap"] for r in by[QAOA]])
    others = [m for m in by if "-tuned" in m]
    ps = []
    for m in others:
        d = np.array([r["gap"] for r in by[m]]) - ref
        ps.append(1.0 if not np.any(d != 0) else wilcoxon(d).pvalue)
    padj = dict(zip(others, holm(np.array(ps))))
    praw = dict(zip(others, ps))
    print(f"\n== n={n}: {N_INST} instances; paired Wilcoxon vs QAOA, Holm over {len(others)} ==")
    print(f"{'method':30s} {'ratio':>7} {'#opt':>6} {'p':>7} {'p_Holm':>7}  config")
    for m in others + [QAOA, "exact-enumeration"]:
        rs = by[m]
        print(f"{m:30s} {np.mean([r['gap'] for r in rs]):7.4f} {int(sum(r['optimal'] for r in rs)):3d}/{len(rs)}"
              f" {praw.get(m, float('nan')):7.3f} {padj.get(m, float('nan')):7.3f}  {rs[0]['config'] if '-tuned' in m else ''}")
print(f"\nsaved {OUT}, {OUT_CFG}; total {time.time() - t_start:.0f}s")
