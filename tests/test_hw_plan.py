import numpy as np
from quantum_poc.qaoa import make_makespan_instance, best_by_true_cost


def test_best_by_true_cost_picks_lowest_makespan_sample():
    inst = make_makespan_instance(6, seed=1)
    xs = [3, 17, 40, 62]
    counts = {format(x, "06b"): 5 for x in xs}
    x = best_by_true_cost(inst, counts)
    assert x in xs
    assert inst.T[x] == min(inst.T[v] for v in xs)
