"""Does tuning QAOA angles ON the noisy backend recover the ideal-vs-noisy gap?
Warm-start from noise-free angles, refine with COBYLA on the sampled mean energy of the noisy backend
(fixed seed = common random numbers), then evaluate both angle sets with fresh seeds.
Usage: python experiments/noise_aware_tuning.py [instances=20] [n=12] [noise=1.0] [evals=30]
"""
import os
import sys
import time

import numpy as np
from scipy.optimize import minimize
from scipy.stats import wilcoxon

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from quantum_poc import AerNoisyBackend
from quantum_poc.qaoa import make_instance, tune, qaoa_circuit, score_counts

N_INST = int(sys.argv[1]) if len(sys.argv) > 1 else 20
N = int(sys.argv[2]) if len(sys.argv) > 2 else 12
NOISE = float(sys.argv[3]) if len(sys.argv) > 3 else 1.0
EVALS = int(sys.argv[4]) if len(sys.argv) > 4 else 30
P, TUNE_SHOTS, EVAL_SHOTS, EVAL_REPEATS = 2, 256, 128, 5
be = AerNoisyBackend(NOISE)

res = []
t0 = time.time()
for k in range(N_INST):
    inst = make_instance(N, seed=9000 + k)
    g0, b0, _ = tune(inst, P, seed=k)

    def f(x):
        counts = be.run(qaoa_circuit(inst, x[:P], x[P:]), TUNE_SHOTS, seed=12345 + k).counts
        return sum(inst.C[int(s, 2)] * v for s, v in counts.items()) / TUNE_SHOTS

    r = minimize(f, np.concatenate([g0, b0]), method="COBYLA", options={"maxiter": EVALS, "rhobeg": 0.1})
    x_noisy = r.x

    def evaluate(x):
        ms = [score_counts(inst, be.run(qaoa_circuit(inst, x[:P], x[P:]), EVAL_SHOTS, seed=777 + 10 * k + s).counts)
              for s in range(EVAL_REPEATS)]
        return {key: float(np.mean([m[key] for m in ms])) for key in ms[0]}

    a, b = evaluate(np.concatenate([g0, b0])), evaluate(x_noisy)
    res.append((a, b))
    print(f"instance {k + 1}/{N_INST}  ideal-tuned AR_mean {a['ar_mean']:.3f} -> noise-tuned {b['ar_mean']:.3f}"
          f"  ({time.time() - t0:.0f}s)", flush=True)

print(f"\nn={N}, p={P}, noise x{NOISE}, {N_INST} instances, {EVALS} COBYLA evals on the noisy backend")
for key in ["ar_mean", "ar_best", "p_opt"]:
    va = np.array([a[key] for a, _ in res])
    vb = np.array([b[key] for _, b in res])
    d = vb - va
    try:
        pv = wilcoxon(d).pvalue if np.any(d != 0) else 1.0
    except ValueError:
        pv = 1.0
    print(f"{key:8s} ideal-tuned {va.mean():.3f} | noise-tuned {vb.mean():.3f} | mean diff {d.mean():+.4f} | Wilcoxon p={pv:.3f}")
