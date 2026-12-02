import numpy as np
from quantum_poc import AerIdealBackend, AerNoisyBackend, LatencyInjector
from quantum_poc.circuits import bell, grover
from quantum_poc.planner import classical_best, quantum_plan


def test_bell_ideal():
    r = AerIdealBackend().run(bell(), 2000, seed=1)
    assert set(r.counts) <= {"00", "11"}
    assert abs(r.counts["00"] - 1000) < 150


def test_bell_noise_leaks_to_01_10():
    r = AerNoisyBackend(4.0).run(bell(), 4000, seed=1)
    assert r.counts.get("01", 0) + r.counts.get("10", 0) > 0


def test_grover_4q():
    r = AerIdealBackend().run(grover(4, {0b1011}), 2000, seed=2)
    assert max(r.counts, key=r.counts.get) == "1011"
    assert r.counts["1011"] / 2000 > 0.9


def test_latency_recorded():
    r = LatencyInjector(AerIdealBackend(), latency_s=2.0).run(bell(), 100, seed=0)
    assert r.timing["injected_latency"] == 2.0 and r.timing["total"] >= 2.0


def test_planner_matches_classical():
    wp = np.random.default_rng(3).random((4, 3))
    tour, cost, _ = quantum_plan(wp, AerIdealBackend(), 2000, seed=4)
    assert abs(cost - classical_best(wp)[1]) < 1e-9
