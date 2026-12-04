"""Exact classical baseline for objective A: a mixed-integer program (HiGHS via scipy) for the Ising ground state.

The instance energy is E(z) = sum_{i<j} J_ij z_i z_j with J_ij > 0 and z = 1 - 2x, i.e. E = sum J - 2 * sum_{i<j} J_ij y_ij
where y_ij = x_i xor x_j, so minimising E is the maximum cut with weights J. With binary x and y, y_ij <= x_i + x_j and
y_ij <= 2 - x_i - x_j are enough for a maximisation, and x_0 = 0 breaks the global flip symmetry.

Usage: python experiments/exact_baseline.py [instances=5] [sizes=12,16,20,24,28,32,40] [out=results/exact_baseline.csv] [time_limit_s=300]

For n <= 20 the optimum is also found by enumeration (the instance of qaoa.make_instance, same seeds as
scale_study.py) and compared with the MIP. For larger n the instance uses the same recipe without enumeration."""
import csv
import os
import sys
import time

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import lil_matrix

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from quantum_poc.qaoa import make_instance

N_INST = int(sys.argv[1]) if len(sys.argv) > 1 else 5
SIZES = [int(s) for s in sys.argv[2].split(",")] if len(sys.argv) > 2 else [12, 16, 20, 24, 28, 32, 40]
OUT = sys.argv[3] if len(sys.argv) > 3 else "results/exact_baseline.csv"
TL = float(sys.argv[4]) if len(sys.argv) > 4 else 300.0


def coupling(n, seed, balance=0.5):
    rng = np.random.default_rng(seed)
    pts = rng.random((n, 2))
    d = np.linalg.norm(pts[:, None] - pts[None], axis=-1)
    lam = balance * d[np.triu_indices(n, 1)].mean() / n
    J = np.triu(d / 2 + 2 * lam, 1)
    return J / np.abs(J).max()


def solve(J, time_limit):
    n = J.shape[0]
    iu = np.triu_indices(n, 1)
    npair = len(iu[0])
    nv = n + npair
    c = np.zeros(nv)
    c[n:] = -2.0 * J[iu]                      # minimise -2 sum J y  (E = sum J + that)
    A = lil_matrix((2 * npair, nv))
    ub = np.zeros(2 * npair)
    for p, (i, j) in enumerate(zip(*iu)):
        A[2 * p, n + p] = 1; A[2 * p, i] = -1; A[2 * p, j] = -1; ub[2 * p] = 0.0           # y <= xi + xj
        A[2 * p + 1, n + p] = 1; A[2 * p + 1, i] = 1; A[2 * p + 1, j] = 1; ub[2 * p + 1] = 2.0   # y <= 2 - xi - xj
    lo = np.zeros(nv)
    hi = np.ones(nv)
    hi[0] = 0.0                               # x_0 = 0
    t0 = time.time()
    res = milp(c, constraints=LinearConstraint(A.tocsr(), -np.inf, ub), integrality=np.concatenate([np.ones(n), np.zeros(npair)]),
               bounds=Bounds(lo, hi), options={"time_limit": time_limit, "disp": False})
    dt = time.time() - t0
    if res.x is None:
        return None, dt, res.status, float("nan")
    x = np.round(res.x[:n]).astype(int)
    z = 1 - 2 * x
    E = float(z @ J @ z)
    return E, dt, res.status, float(getattr(res, "mip_gap", float("nan")))


if __name__ == "__main__":
    os.makedirs(os.path.dirname(OUT) or ".", exist_ok=True)
    rows = []
    for n in SIZES:
        for k in range(N_INST):
            seed = 1000 * n + k
            J = coupling(n, seed)
            E, dt, status, gap = solve(J, TL)
            row = dict(n=n, inst=k, mip_energy=E, mip_time_s=dt, mip_status=status, mip_gap=gap, enum_energy=float("nan"),
                       match=float("nan"))
            if n <= 20 and E is not None:
                inst = make_instance(n, seed)
                row["enum_energy"] = inst.e_min
                row["match"] = int(abs(inst.e_min - E) < 1e-6)
            rows.append(row)
            print("n=%d inst=%d  %.2fs status=%s match=%s" % (n, k, dt, status, row["match"]), flush=True)
        with open(OUT, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
    print("saved", OUT)
