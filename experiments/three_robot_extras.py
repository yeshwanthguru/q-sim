"""Three-robot study, extra conditions: QAOA depth p in {1, 3} at noise x1, and noise x{0.5, 2, 4} at p = 2.

Usage: python experiments/three_robot_extras.py [instances=20] [sizes=6,7] [out=results/three_robot_extras.csv] [shots=128] [workers=6]

Same instances, objective, surrogate and scoring as three_robot_study.py (instance seed 1000*m + k); only the QAOA
depth and the noise scale change. One row per (m, instance, condition) with the best-of-shots plan's rank_frac
(0 = true optimum) and the sampled optimum probability. The baselines (random sampling, local search, p = 2 noise x1)
are in results/three_robot_study.csv."""
import csv
import os
import sys
import time
from multiprocessing import Pool

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
args = sys.argv[1:]
N_INST = int(args[0]) if len(args) > 0 else 20
SIZES = [int(s) for s in args[1].split(",")] if len(args) > 1 else [6, 7]
OUT = args[2] if len(args) > 2 else "results/three_robot_extras.csv"
SHOTS = int(args[3]) if len(args) > 3 else 128
WORKERS = int(args[4]) if len(args) > 4 else 6
sys.argv = [sys.argv[0]]                     # three_robot_study parses sys.argv at import time
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, ".."))
import three_robot_study as t                # noqa: E402
from quantum_poc import AerNoisyBackend      # noqa: E402

CONDS = [("p1_x1", 1, 1.0), ("p3_x1", 3, 1.0), ("p2_x0.5", 2, 0.5), ("p2_x2", 2, 2.0), ("p2_x4", 2, 4.0)]


def run_task(a):
    m, k = a
    inst = t.make_instance(m, seed=1000 * m + k)
    C = inst["C"]
    out = []
    for name, p, noise in CONDS:
        g, b = t.tune(inst, p, seed=k)
        qc = t.qaoa_circuit(inst, g, b)
        r = AerNoisyBackend(noise).run(qc, SHOTS, seed=k)
        en = {int(s, 2): v for s, v in r.counts.items()}
        tot = sum(en.values())
        xb = min(en, key=lambda x: C[x])
        rf = float(np.searchsorted(inst["Cs"], C[xb] - 1e-9) / len(C))
        out.append(dict(m=m, inst=k, cond=name, p=p, noise=noise, ar_best=t.ar(inst, C[xb]),
                        ar_mean=t.ar(inst, sum(C[x] * v for x, v in en.items()) / tot),
                        p_opt=sum(v for x, v in en.items() if C[x] <= inst["cmin"] + 1e-9) / tot,
                        rank_frac=rf, hit=int(rf == 0.0), depth=r.timing.get("depth", 0)))
    return out


if __name__ == "__main__":
    t0 = time.time()
    os.makedirs(os.path.dirname(OUT) or ".", exist_ok=True)
    tasks = [(m, k) for m in SIZES for k in range(N_INST)]
    rows = []
    with Pool(WORKERS) as pool:
        for i, o in enumerate(pool.imap(run_task, tasks)):
            rows.extend(o)
            print("task %d/%d done (%.0fs)" % (i + 1, len(tasks), time.time() - t0), flush=True)
    with open(OUT, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print("saved", OUT)
