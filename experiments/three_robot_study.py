"""Three-robot balanced waypoint assignment (Potts-type): does the 2-robot conclusion carry over?

Usage: python experiments/three_robot_study.py [instances=20] [sizes=5,6,7] [out=results/three_robot_study.csv] [shots=128] [workers=3]

Problem: m waypoints in the unit square, 3 robots starting at (0,0),(1,0),(0,1). Waypoint i gets
r_i in {0,1,2}. Objective (minimised, the QAOA objective):
    C(r) = sum_{i<j} d_ij [r_i == r_j]  +  lam * sum_k (n_k - m/3)^2,   lam = 0.5 * mean(d)
(within-group pairwise distance + balance penalty). Also reported: the true makespan proxy
T(r) = max over robots of the nearest-neighbour tour length from its start, as a ratio T(chosen)/T(min).

Encoding: 2 qubits per waypoint, code = bit(2i) + 2*bit(2i+1) in {0,1,2,3}. INVALID CODE 3 IS MAPPED
TO ROBOT 2 (fixed rule), so the objective is defined on all 4^m basis states, nothing is discarded.
Consequence: robot 2 has two codes (prior 1/2) vs 1/4 for robots 0,1 -> uniform sampling is biased
towards robot 2 and the landscape has redundant (degenerate) minima; AR is normalised by the
min/max of C over ALL 4^m states, so it stays in [0,1], but "random ~ 0.5" is only approximate.

Cost layer: C is quartic in the Pauli-Z variables (indicator of equal robots over 4 qubits), so it is
replaced by its exact least-squares quadratic Ising fit E = sum h_q z_q + sum J_qq' z_q z_q' (same
approach as make_makespan_instance in quantum_poc/qaoa.py). QAOA (p=2, RZZ/RZ cost layer, RX mixer,
COBYLA on exact NumPy statevector, 6 restarts) optimises the SURROGATE E; every method is SCORED on
the true C. Surrogate quality is logged (spearman_E_C). rank_frac = fraction of all 4^m states with strictly lower cost than the chosen plan (0 = optimal);
it is added because AR_best normalised by the max cost saturates near 1 on this landscape.
"""
import csv
import os
import sys
import time
from collections import defaultdict
from multiprocessing import Pool

import numpy as np
from scipy.optimize import minimize
from scipy.stats import spearmanr, wilcoxon
from qiskit import QuantumCircuit

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from quantum_poc import AerIdealBackend, AerNoisyBackend

N_INST = int(sys.argv[1]) if len(sys.argv) > 1 else 20
SIZES = [int(s) for s in sys.argv[2].split(",")] if len(sys.argv) > 2 else [5, 6, 7]
OUT = sys.argv[3] if len(sys.argv) > 3 else "results/three_robot_study.csv"
SHOTS = int(sys.argv[4]) if len(sys.argv) > 4 else 128
WORKERS = int(sys.argv[5]) if len(sys.argv) > 5 else 3
P = 2
STARTS = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])


def nn_len(start, pts):
    pos, rem, tot = start, list(range(len(pts))), 0.0
    while rem:
        d = np.linalg.norm(pts[rem] - pos, axis=1)
        j = int(np.argmin(d))
        tot += d[j]
        pos = pts[rem[j]]
        rem.pop(j)
    return tot


def make_instance(m, seed):
    rng = np.random.default_rng(seed)
    pts = rng.random((m, 2))
    d = np.linalg.norm(pts[:, None] - pts[None], axis=-1)
    lam = 0.5 * d[np.triu_indices(m, 1)].mean()
    n = 2 * m
    x = np.arange(2 ** n)
    code = (x[:, None] >> (2 * np.arange(m))) & 3
    r = np.minimum(code, 2)                                   # invalid 3 -> robot 2
    C = np.zeros(2 ** n)
    for i in range(m):
        for j in range(i + 1, m):
            C += d[i, j] * (r[:, i] == r[:, j])
    for k in range(3):
        C += lam * ((r == k).sum(1) - m / 3) ** 2
    # true makespan proxy per 3^m assignment, then lookup
    pw = 3 ** np.arange(m)
    T3 = np.empty(3 ** m)
    for a in range(3 ** m):
        ra = (a // pw) % 3
        T3[a] = max(nn_len(STARTS[k], pts[ra == k]) for k in range(3))
    T = T3[r @ pw]
    # quadratic Ising least-squares surrogate over the 2m qubits
    z = 1 - 2 * ((x[:, None] >> np.arange(n)) & 1)
    iu = np.triu_indices(n, 1)
    X = np.column_stack([np.ones(2 ** n), z, z[:, iu[0]] * z[:, iu[1]]])
    coef = np.linalg.lstsq(X, C, rcond=None)[0]
    h = coef[1:1 + n]
    J = np.zeros((n, n))
    J[iu] = coef[1 + n:]
    s = max(np.abs(h).max(), np.abs(J).max())
    h, J = h / s, J / s
    E = np.einsum("si,ij,sj->s", z, J, z) + z @ h
    return dict(m=m, n=n, C=C, T=T, E=E, h=h, J=J, cmin=C.min(), cmax=C.max(), tmin=T.min(),
                rho=float(spearmanr(E, C)[0]), Cs=np.sort(C))


def ar(inst, e):
    return float((inst["cmax"] - e) / (inst["cmax"] - inst["cmin"]))


def qaoa_state(inst, g, b):
    n = inst["n"]
    psi = np.full(2 ** n, 2 ** (-n / 2), dtype=complex)
    for gi, bi in zip(g, b):
        psi *= np.exp(-1j * gi * inst["E"])
        c, s = np.cos(bi), -1j * np.sin(bi)
        for q in range(n):
            v = psi.reshape(2 ** (n - q - 1), 2, 2 ** q)
            psi = np.stack([c * v[:, 0] + s * v[:, 1], s * v[:, 0] + c * v[:, 1]], axis=1).reshape(-1)
    return psi


def tune(inst, p, restarts=6, seed=0):
    rng = np.random.default_rng(seed)
    f = lambda x: float(np.real(np.sum(np.abs(qaoa_state(inst, x[:p], x[p:])) ** 2 * inst["E"])))
    best = None
    for _ in range(restarts):
        x0 = np.concatenate([rng.uniform(0, 1.5, p), rng.uniform(0, 1.5, p)])
        r = minimize(f, x0, method="COBYLA", options={"maxiter": 200, "rhobeg": 0.4})
        if best is None or r.fun < best.fun:
            best = r
    return best.x[:p], best.x[p:]


def qaoa_circuit(inst, gammas, betas):
    n = inst["n"]
    qc = QuantumCircuit(n, n)
    qc.h(range(n))
    for g, b in zip(gammas, betas):
        for i in range(n):
            for j in range(i + 1, n):
                qc.rzz(2 * g * inst["J"][i, j], i, j)
        for q in range(n):
            qc.rz(2 * g * inst["h"][q], q)
        for q in range(n):
            qc.rx(2 * b, q)
    qc.measure(range(n), range(n))
    return qc


def row(inst, k, method, xbest, ar_best, ar_mean, p_opt=float("nan"), depth=0):
    return dict(m=inst["m"], n_qubits=inst["n"], inst=k, method=method, ar_best=ar_best, ar_mean=ar_mean,
                p_opt=p_opt, makespan_ratio=float(inst["T"][xbest] / inst["tmin"]) if inst["tmin"] > 0 else float("nan"),
                depth=depth, spearman_E_C=inst["rho"],
                rank_frac=float(np.searchsorted(inst["Cs"], inst["C"][xbest] - 1e-9) / len(inst["C"])))


def run_task(args):
    m, k = args
    inst = make_instance(m, seed=1000 * m + k)
    n, C = inst["n"], inst["C"]
    out = []
    # random sampling (128 uniform basis-state samples)
    rng = np.random.default_rng(k)
    xs = rng.integers(0, 2 ** n, SHOTS)
    xb = xs[np.argmin(C[xs])]
    out.append(row(inst, k, "random-sampling", xb, ar(inst, C[xb]), ar(inst, C[xs].mean())))
    # 1-flip local search on the 2m bits, 20 random restarts
    rng, best = np.random.default_rng(k), None
    for _ in range(20):
        x = int(rng.integers(0, 2 ** n))
        imp = True
        while imp:
            imp = False
            for q in range(n):
                y = x ^ (1 << q)
                if C[y] < C[x]:
                    x, imp = y, True
        if best is None or C[x] < C[best]:
            best = x
    out.append(row(inst, k, "local-search", best, ar(inst, C[best]), float("nan")))
    g, b = tune(inst, P, seed=k)
    qc = qaoa_circuit(inst, g, b)
    for be in (AerIdealBackend(), AerNoisyBackend(1.0)):
        r = be.run(qc, SHOTS, seed=k)
        en = {int(s, 2): v for s, v in r.counts.items()}
        tot = sum(en.values())
        xb = min(en, key=lambda x: C[x])
        out.append(row(inst, k, "qaoa-ideal" if "ideal" in be.name else "qaoa-noisy-x1", xb, ar(inst, C[xb]),
                       ar(inst, sum(C[x] * v for x, v in en.items()) / tot),
                       sum(v for x, v in en.items() if C[x] <= inst["cmin"] + 1e-9) / tot,
                       r.timing.get("depth", 0)))
    return out


def boot_ci(x, B=5000, seed=0):
    rng = np.random.default_rng(seed)
    x = np.asarray(x)
    meds = np.median(x[rng.integers(0, len(x), (B, len(x)))], axis=1)
    return np.percentile(meds, [2.5, 97.5])


def main():
    t0 = time.time()
    os.makedirs(os.path.dirname(OUT) or ".", exist_ok=True)
    tasks = [(m, k) for m in SIZES for k in range(N_INST)]
    with Pool(WORKERS) as pool:
        res = []
        for i, o in enumerate(pool.imap(run_task, tasks)):
            res.extend(o)
            if (i + 1) % N_INST == 0:
                print(f"m={tasks[i][0]} done ({time.time() - t0:.0f}s)", flush=True)
    rows = res
    with open(OUT, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["m", "n_qubits", "inst", "method", "ar_best", "ar_mean", "p_opt",
                                          "makespan_ratio", "depth", "spearman_E_C", "rank_frac"])
        w.writeheader()
        w.writerows(rows)
    print(f"\n{N_INST} instances/size, {SHOTS} shots, p={P}. AR_best: 1=optimal. makespan_ratio: T(chosen)/T(min), 1=best")
    print(f"{'m':>2} {'method':16s} {'AR_best med [95% CI]':26s} {'AR_mean':>8} {'P(opt)':>7} {'mkspn med':>9} {'depth':>6} {'rank_frac':>10} {'hit-opt':>7}")
    for m in SIZES:
        sel = [r for r in rows if r["m"] == m]
        meths = ["random-sampling", "local-search", "qaoa-ideal", "qaoa-noisy-x1"]
        data = {me: np.array([r["ar_best"] for r in sorted((r for r in sel if r["method"] == me), key=lambda r: r["inst"])]) for me in meths}
        for me in meths:
            rs = [r for r in sel if r["method"] == me]
            md = lambda f: np.nanmedian([r[f] for r in rs]) if not all(r[f] != r[f] for r in rs) else float("nan")
            lo, hi = boot_ci(data[me])
            print(f"{m:>2} {me:16s} {np.median(data[me]):.3f} [{lo:.3f},{hi:.3f}]".ljust(32) +
                  f"{md('ar_mean'):8.3f} {md('p_opt'):7.3f} {md('makespan_ratio'):9.3f} {md('depth'):6.0f} {md('rank_frac'):10.2e} {np.mean([r['ar_best'] >= 1 - 1e-12 for r in rs]):7.2f}")
        ps = []
        for other in ["random-sampling", "local-search"]:
            d = data["qaoa-noisy-x1"] - data[other]
            try:
                p = wilcoxon(d).pvalue if np.any(d != 0) else 1.0
            except ValueError:
                p = 1.0
            ps.append((other, float(np.median(d)), p))
        order = sorted(range(2), key=lambda i: ps[i][2])
        adj, run = [0] * 2, 0.0
        for rank, i in enumerate(order):
            run = max(run, min(1.0, (2 - rank) * ps[i][2]))
            adj[i] = run
        for i, (other, md_, p) in enumerate(ps):
            print(f"   m={m} QAOA(noisy x1) - {other}: median paired diff {md_:+.3f}, Wilcoxon p={p:.4g}, Holm p={adj[i]:.4g}")
        rf = {me: np.array([r["rank_frac"] for r in sorted((r for r in sel if r["method"] == me), key=lambda r: r["inst"])]) for me in meths}
        rp = []
        for other in ["random-sampling", "local-search"]:
            d = rf["qaoa-noisy-x1"] - rf[other]
            try:
                rp.append(wilcoxon(d).pvalue if np.any(d != 0) else 1.0)
            except ValueError:
                rp.append(1.0)
        o2 = sorted(range(2), key=lambda i: rp[i])
        ra, run = [0, 0], 0.0
        for rank, i in enumerate(o2):
            run = max(run, min(1.0, (2 - rank) * rp[i]))
            ra[i] = run
        print(f"   rank_frac (lower=better) Wilcoxon Holm p: noisy-QAOA vs random {ra[0]:.4g}, vs local-search {ra[1]:.4g}")
        print(f"   surrogate Spearman(E,C) median {np.median([r['spearman_E_C'] for r in sel]):.3f}")
    print(f"saved {OUT}  ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
