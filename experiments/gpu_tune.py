"""GPU (CuPy) version of the QAOA angle tuning in quantum_poc.qaoa.tune, for the 16 to 20 qubit scaling study.

Same algorithm as the NumPy version (exact state-vector evolution, COBYLA with 6 restarts of 200 evaluations,
identical random start points for a given seed); only the state-vector arithmetic runs on the GPU. Results agree
with the CPU version up to floating-point rounding (see experiments/check_gpu_tune.py).

Used by scale_study.py when the environment variable TUNE_DEVICE=GPU is set."""
import numpy as np
import cupy as cp
from scipy.optimize import minimize


def _energy(C_gpu, n, params, p):
    gammas, betas = params[:p], params[p:]
    psi = cp.full(2 ** n, 2 ** (-n / 2), dtype=cp.complex128)
    for g, b in zip(gammas, betas):
        psi *= cp.exp(-1j * float(g) * C_gpu)
        c, s = np.cos(b), -1j * np.sin(b)
        for q in range(n):
            v = psi.reshape(2 ** (n - q - 1), 2, 2 ** q)
            psi = cp.stack([c * v[:, 0] + s * v[:, 1], s * v[:, 0] + c * v[:, 1]], axis=1).reshape(-1)
    return float(cp.sum(cp.abs(psi) ** 2 * C_gpu).real)


def tune(inst, p, restarts=6, seed=0):
    C_gpu = cp.asarray(inst.C)
    rng = np.random.default_rng(seed)
    best = None
    for _ in range(restarts):
        x0 = np.concatenate([rng.uniform(0, 1.5, p), rng.uniform(0, 1.5, p)])
        r = minimize(lambda x: _energy(C_gpu, inst.n, x, p), x0, method="COBYLA",
                     options={"maxiter": 200, "rhobeg": 0.4})
        if best is None or r.fun < best.fun:
            best = r
    return best.x[:p], best.x[p:], float(best.fun)
