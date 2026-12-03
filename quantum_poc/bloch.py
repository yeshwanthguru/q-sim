"""Single-qubit Bloch vectors of a QAOA circuit: exact (statevector) and from measurements.

The QAOA state is entangled, so each qubit's reduced state is mixed and its Bloch vector lies inside the unit
sphere; noise shrinks it further. Measurements give the vector by single-qubit tomography: <Z> from the
Z-basis run, <X> after a Hadamard, <Y> after S-dagger and a Hadamard. Qiskit order: qubit i is bitstring
character n-1-i."""
import numpy as np
from qiskit import QuantumCircuit
from qiskit.quantum_info import Statevector, partial_trace

PAULI = {"x": np.array([[0, 1], [1, 0]], complex), "y": np.array([[0, -1j], [1j, 0]]),
         "z": np.array([[1, 0], [0, -1]], complex)}


def exact_bloch(qc):
    """(n, 3) array of exact <X>, <Y>, <Z> per qubit for a circuit (final measurements ignored)."""
    sv = Statevector(qc.remove_final_measurements(inplace=False))
    n = qc.num_qubits
    out = np.zeros((n, 3))
    for q in range(n):
        rho = partial_trace(sv, [i for i in range(n) if i != q]).data
        out[q] = [np.real(np.trace(rho @ PAULI[a])) for a in "xyz"]
    return out


def tomography_circuits(qc):
    """Three circuits (measure in X, Y, Z) from a QAOA circuit with final measurements; order x, y, z."""
    base = qc.remove_final_measurements(inplace=False)
    n = base.num_qubits
    out = []
    for basis in "xyz":
        c = QuantumCircuit(n, n)
        c.compose(base, inplace=True)
        if basis == "y":
            c.sdg(range(n))
        if basis in "xy":
            c.h(range(n))
        c.measure(range(n), range(n))
        out.append(c)
    return out


def _expect(counts, n):
    tot = sum(counts.values())
    e = np.zeros(n)
    for bits, v in counts.items():
        bits = bits.replace(" ", "")
        for q in range(n):
            e[q] += v * (1 if bits[n - 1 - q] == "0" else -1)
    return e / tot


def bloch_from_counts(counts_xyz, n):
    """(n, 3) Bloch vectors from the counts of the x, y, z tomography circuits."""
    return np.column_stack([_expect(c, n) for c in counts_xyz])
