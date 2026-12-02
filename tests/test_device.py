import numpy as np
from quantum_poc import AerIdealBackend
from quantum_poc.device_backend import FakeDeviceBackend
from quantum_poc.circuits import bell
from quantum_poc.qaoa import make_instance, tune, qaoa_circuit


def test_device_backend_bell_is_noisy_but_correlated():
    r = FakeDeviceBackend().run(bell(), 4000, seed=1)
    p_good = (r.counts.get("00", 0) + r.counts.get("11", 0)) / 4000
    assert 0.85 < p_good < 1.0              # noisy, but clearly correlated
    assert r.timing["two_qubit_gates"] >= 1


def test_device_routing_makes_qaoa_deeper_than_ideal_transpile():
    inst = make_instance(8, seed=1)
    g, b, _ = tune(inst, 1)
    qc = qaoa_circuit(inst, g, b)
    dev = FakeDeviceBackend().run(qc, 128, seed=1)
    assert dev.timing["two_qubit_gates"] > 2 * len([1 for i in range(8) for j in range(i + 1, 8)])  # routing adds gates
    assert sum(dev.counts.values()) == 128
