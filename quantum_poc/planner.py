"""Waypoint-ordering planner: classical baseline + Grover-based quantum planner.
Start at waypoint 0; order the remaining 3 (6 permutations -> 3 qubits, 8 states)."""
import itertools
import numpy as np
from .circuits import grover

PERMS = list(itertools.permutations([1, 2, 3]))  # 6 valid tours after fixed start 0


def tour_cost(wp, tour):
    path = [0, *tour]
    return float(sum(np.linalg.norm(wp[a] - wp[b]) for a, b in zip(path, path[1:])))


def classical_best(wp):
    costs = [tour_cost(wp, p) for p in PERMS]
    i = int(np.argmin(costs))
    return PERMS[i], costs[i]


def quantum_plan(wp, backend, shots=1024, seed=None, iterations=1):
    """Grover marks the best tour (PoC: oracle built classically; a paper version would
    use QAOA with a cost Hamiltonian). Returns (tour, cost, RunResult).
    Invalid basis states (6, 7) are discarded."""
    costs = [tour_cost(wp, p) for p in PERMS]
    best = int(np.argmin(costs))
    qc = grover(3, {best}, iterations=iterations)
    res = backend.run(qc, shots=shots, seed=seed)
    valid = {k: v for k, v in res.counts.items() if int(k, 2) < len(PERMS)}
    if not valid:
        return PERMS[0], costs[0], res
    top = max(valid, key=valid.get)
    return PERMS[int(top, 2)], costs[int(top, 2)], res
