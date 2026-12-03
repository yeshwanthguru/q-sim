"""QAOA for balanced 2-robot waypoint assignment (an Ising / MaxCut-style problem).

Problem: split n waypoints between two robots to minimise the total within-group
distance, with a balance penalty so neither robot gets everything:

    E(z) = sum_{i<j} J_ij z_i z_j,   z_i = +/-1,   J_ij = d_ij/2 + 2*lam   (normalised)

(from  sum_{i<j} d_ij (1+z_i z_j)/2  +  lam (sum_i z_i)^2 , constants dropped).
n qubits = n waypoints, so size scales 1:1 with qubit count.

Angles are tuned on an exact noise-free NumPy simulation, then the circuit is run on a
backend (ideal / noisy / hardware): the standard "train ideal, execute noisy" protocol.
Conventions: |+>^n start, cost layer exp(-i*gamma*E) = RZZ(2*gamma*J), mixer exp(-i*beta*X) = RX(2*beta).
"""
from dataclasses import dataclass
import numpy as np
from qiskit import QuantumCircuit
from scipy.optimize import minimize


@dataclass
class Instance:
    n: int
    pts: np.ndarray
    J: np.ndarray        # (n, n) upper-triangular couplings, normalised so max|J| = 1
    C: np.ndarray        # (2^n,) energy of every basis state
    e_min: float
    e_max: float
    h: np.ndarray = None  # (n,) linear terms (makespan surrogate only)
    T: np.ndarray = None  # (2^n,) TRUE makespan-proxy per state (makespan surrogate only)


STARTS = np.array([[0.0, 0.0], [1.0, 1.0]])  # robot start positions (same as loopsim)


def _z(n):
    x = np.arange(2 ** n)
    return 1 - 2 * ((x[:, None] >> np.arange(n)) & 1)        # bit q -> qubit q (qiskit order)


def _nn_len(start, P):
    pos, rem, total = start, list(range(len(P))), 0.0
    while rem:
        d = np.linalg.norm(P[rem] - pos, axis=1)
        j = int(np.argmin(d))
        total += d[j]
        pos = P[rem[j]]
        rem.pop(j)
    return total


def make_makespan_instance(n, seed):
    """Makespan-aligned objective. True cost T[x] = max over the two robots of the
    nearest-neighbour tour length of its group (what the controller really executes).
    T is not Ising-form, so we fit E(z) = sum h_i z_i + sum J_ij z_i z_j to it by least
    squares: a hardware-efficient (RZ + RZZ) phase separator. Planner quality is then
    limited by how well the surrogate ranks states (reported by the study)."""
    rng = np.random.default_rng(seed)
    pts = rng.random((n, 2))
    z = _z(n)
    T = np.empty(2 ** n)
    for x in range(2 ** n):
        grp = z[x] == 1
        T[x] = max(_nn_len(STARTS[0], pts[grp]), _nn_len(STARTS[1], pts[~grp]))
    iu = np.triu_indices(n, 1)
    X = np.column_stack([np.ones(2 ** n), z, z[:, iu[0]] * z[:, iu[1]]])
    coef = np.linalg.lstsq(X, T, rcond=None)[0]
    h = coef[1:1 + n].copy()
    J = np.zeros((n, n))
    J[iu] = coef[1 + n:]
    s = max(np.abs(h).max(), np.abs(J).max())
    h, J = h / s, J / s
    C = np.einsum("si,ij,sj->s", z, J, z) + z @ h
    return Instance(n, pts, J, C, float(C.min()), float(C.max()), h=h, T=T)


def make_instance(n, seed, balance=0.5):
    rng = np.random.default_rng(seed)
    pts = rng.random((n, 2))
    d = np.linalg.norm(pts[:, None] - pts[None], axis=-1)
    lam = balance * d[np.triu_indices(n, 1)].mean() / n
    J = np.triu(d / 2 + 2 * lam, 1)
    J /= np.abs(J).max()
    x = np.arange(2 ** n)
    z = 1 - 2 * ((x[:, None] >> np.arange(n)) & 1)          # bit q -> qubit q (qiskit order)
    C = np.einsum("si,ij,sj->s", z, J, z)
    return Instance(n, pts, J, C, float(C.min()), float(C.max()))


# ---------- exact NumPy QAOA (used only for angle tuning) ----------
def qaoa_state(inst, gammas, betas):
    n = inst.n
    psi = np.full(2 ** n, 2 ** (-n / 2), dtype=complex)
    for g, b in zip(gammas, betas):
        psi *= np.exp(-1j * g * inst.C)
        c, s = np.cos(b), -1j * np.sin(b)
        for q in range(n):
            v = psi.reshape(2 ** (n - q - 1), 2, 2 ** q)
            psi = np.stack([c * v[:, 0] + s * v[:, 1], s * v[:, 0] + c * v[:, 1]], axis=1).reshape(-1)
    return psi


def qaoa_energy(inst, params, p):
    psi = qaoa_state(inst, params[:p], params[p:])
    return float(np.real(np.sum(np.abs(psi) ** 2 * inst.C)))


def tune(inst, p, restarts=6, seed=0):
    rng = np.random.default_rng(seed)
    best = None
    for _ in range(restarts):
        x0 = np.concatenate([rng.uniform(0, 1.5, p), rng.uniform(0, 1.5, p)])
        r = minimize(lambda x: qaoa_energy(inst, x, p), x0, method="COBYLA",
                     options={"maxiter": 200, "rhobeg": 0.4})
        if best is None or r.fun < best.fun:
            best = r
    return best.x[:p], best.x[p:], float(best.fun)


# ---------- circuit for backends ----------
def qaoa_circuit(inst, gammas, betas):
    n = inst.n
    qc = QuantumCircuit(n, n)
    qc.h(range(n))
    for g, b in zip(gammas, betas):
        for i in range(n):
            for j in range(i + 1, n):
                qc.rzz(2 * g * inst.J[i, j], i, j)
        if inst.h is not None:
            for q in range(n):
                qc.rz(2 * g * inst.h[q], q)
        for q in range(n):
            qc.rx(2 * b, q)
    qc.measure(range(n), range(n))
    return qc


# ---------- metrics ----------
def score_counts(inst, counts):
    """Metrics from measured samples. AR in [0,1]: 1 = optimal, ~0.5 = random guessing."""
    span = inst.e_max - inst.e_min
    tot = sum(counts.values())
    en = {int(k, 2): v for k, v in counts.items()}
    mean_e = sum(inst.C[x] * v for x, v in en.items()) / tot
    best_e = min(inst.C[x] for x in en)
    p_opt = sum(v for x, v in en.items() if inst.C[x] <= inst.e_min + 1e-9) / tot
    return {"ar_mean": (inst.e_max - mean_e) / span,
            "ar_best": (inst.e_max - best_e) / span,
            "p_opt": p_opt}


def best_bitstring(inst, counts):
    return min(counts, key=lambda k: inst.C[int(k, 2)])


def best_by_true_cost(inst, counts):
    """Sampled assignment (as an int) with the lowest TRUE makespan, for a makespan instance."""
    return int(min(counts, key=lambda k: inst.T[int(k, 2)]), 2)
