import numpy as np
from quantum_poc import AerIdealBackend
from quantum_poc.qaoa import (make_instance, qaoa_state, qaoa_circuit, qaoa_energy,
                              tune, score_counts)
from quantum_poc.classical import random_sampling, local_search


def test_cost_vector_matches_bruteforce():
    inst = make_instance(5, seed=1)
    x = 0b10110
    z = np.array([1 - 2 * ((x >> q) & 1) for q in range(5)])
    assert abs(inst.C[x] - z @ inst.J @ z) < 1e-12


def test_circuit_matches_numpy_state():
    """Backend circuit and the tuning simulator must agree, or tuned angles are meaningless."""
    inst = make_instance(5, seed=2)
    g, b = [0.37, 0.21], [0.55, 0.12]
    probs = np.abs(qaoa_state(inst, g, b)) ** 2
    shots = 200000
    counts = AerIdealBackend().run(qaoa_circuit(inst, g, b), shots, seed=3).counts
    emp = sum(inst.C[int(k, 2)] * v for k, v in counts.items()) / shots
    assert abs(emp - float(np.sum(probs * inst.C))) < 0.02


def test_tuning_beats_random_and_improves_with_depth():
    inst = make_instance(6, seed=4)
    uniform_e = float(inst.C.mean())
    _, _, e1 = tune(inst, 1)
    _, _, e2 = tune(inst, 2)
    assert e1 < uniform_e and e2 <= e1 + 1e-6


def test_score_and_baselines_in_range():
    inst = make_instance(6, seed=5)
    g, b, _ = tune(inst, 2)
    counts = AerIdealBackend().run(qaoa_circuit(inst, g, b), 2048, seed=6).counts
    m = score_counts(inst, counts)
    assert 0 <= m["ar_mean"] <= 1 and m["ar_best"] >= m["ar_mean"] - 1e-9
    assert 0 <= random_sampling(inst, 2048, 0) <= 1 and local_search(inst) > 0.99


def test_makespan_circuit_matches_numpy_and_surrogate_quality():
    from quantum_poc.qaoa import make_makespan_instance
    from scipy.stats import spearmanr
    inst = make_makespan_instance(6, seed=9)
    g, b = [0.3], [0.4]
    probs = np.abs(qaoa_state(inst, g, b)) ** 2
    shots = 200000
    counts = AerIdealBackend().run(qaoa_circuit(inst, g, b), shots, seed=1).counts
    emp = sum(inst.C[int(k, 2)] * v for k, v in counts.items()) / shots
    assert abs(emp - float(np.sum(probs * inst.C))) < 0.02       # RZ terms consistent
    assert spearmanr(inst.C, inst.T)[0] > 0.5                    # surrogate ranks states sensibly
