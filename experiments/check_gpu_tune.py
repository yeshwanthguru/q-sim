"""Check that the GPU angle tuning reproduces the CPU tuning (angles, energy) and time both.
Usage: python experiments/check_gpu_tune.py [n=14] [instances=3]"""
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from quantum_poc.qaoa import make_instance, tune as tune_cpu
from gpu_tune import tune as tune_gpu

n = int(sys.argv[1]) if len(sys.argv) > 1 else 14
K = int(sys.argv[2]) if len(sys.argv) > 2 else 3
for k in range(K):
    inst = make_instance(n, seed=1000 * n + k)
    t = time.time(); gc, bc, fc = tune_cpu(inst, 2, seed=k); tc = time.time() - t
    t = time.time(); gg, bg, fg = tune_gpu(inst, 2, seed=k); tg = time.time() - t
    print("n=%d inst=%d  cpu %.1fs  gpu %.1fs  max|dangle|=%.2e  |dE|=%.2e" %
          (n, k, tc, tg, max(np.abs(gc - gg).max(), np.abs(bc - bg).max()), abs(fc - fg)), flush=True)
