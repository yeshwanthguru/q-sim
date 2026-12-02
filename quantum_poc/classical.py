"""Classical baselines for the same Ising problem, given the same sample budget."""
import numpy as np


def random_sampling(inst, shots, seed):
    rng = np.random.default_rng(seed)
    xs = rng.integers(0, 2 ** inst.n, shots)
    return _ar(inst, inst.C[xs].min())


def local_search(inst, restarts=20, seed=0):
    """Greedy 1-flip descent from random starts (a strong, cheap classical heuristic)."""
    rng = np.random.default_rng(seed)
    n, best = inst.n, np.inf
    for _ in range(restarts):
        x = int(rng.integers(0, 2 ** n))
        improved = True
        while improved:
            improved = False
            for q in range(n):
                y = x ^ (1 << q)
                if inst.C[y] < inst.C[x]:
                    x, improved = y, True
        best = min(best, inst.C[x])
    return _ar(inst, best)


def _ar(inst, e):
    return float((inst.e_max - e) / (inst.e_max - inst.e_min))


def local_search_best(inst, restarts=20, seed=0, cost=None):
    """Like local_search but returns the best bitstring index (the actual assignment)."""
    cost = inst.C if cost is None else cost
    rng = np.random.default_rng(seed)
    n, best_x = inst.n, None
    for _ in range(restarts):
        x = int(rng.integers(0, 2 ** n))
        improved = True
        while improved:
            improved = False
            for q in range(n):
                y = x ^ (1 << q)
                if cost[y] < cost[x]:
                    x, improved = y, True
        if best_x is None or cost[x] < cost[best_x]:
            best_x = x
    return best_x
