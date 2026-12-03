import numpy as np
from qiskit import QuantumCircuit
from quantum_poc import AerIdealBackend
from quantum_poc.bloch import exact_bloch, tomography_circuits, bloch_from_counts


def _circ():
    qc = QuantumCircuit(3, 3)
    qc.h(0); qc.rx(0.7, 1); qc.cx(1, 2); qc.rz(0.4, 0)
    qc.measure(range(3), range(3))
    return qc


def test_exact_known_states():
    qc = QuantumCircuit(2, 2)
    qc.h(0)                      # qubit 0 on +x, qubit 1 on +z
    v = exact_bloch(qc)
    assert np.allclose(v[0], [1, 0, 0]) and np.allclose(v[1], [0, 0, 1])


def test_tomography_matches_exact():
    qc = _circ()
    be = AerIdealBackend()
    counts = [be.run(c, 20000, seed=3).counts for c in tomography_circuits(qc)]
    assert np.abs(bloch_from_counts(counts, 3) - exact_bloch(qc)).max() < 0.03
