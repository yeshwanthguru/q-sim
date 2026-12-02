import math
from qiskit import QuantumCircuit
from qiskit.circuit.library import DiagonalGate as Diagonal


def bell():
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.cx(0, 1)
    qc.measure([0, 1], [0, 1])
    return qc


def grover(n, marked: set, iterations=None):
    """Grover search for `marked` basis states (ints) on n qubits, via a diagonal oracle."""
    N = 2 ** n
    if iterations is None:
        iterations = max(1, int(math.floor(math.pi / 4 * math.sqrt(N / len(marked)))))
    oracle = Diagonal([-1 if i in marked else 1 for i in range(N)])
    diffuser = Diagonal([1] + [-1] * (N - 1))  # reflection about |0..0>; with H layers = about uniform
    qc = QuantumCircuit(n, n)
    qc.h(range(n))
    for _ in range(iterations):
        qc.append(oracle, range(n))
        qc.h(range(n))
        qc.append(diffuser, range(n))
        qc.h(range(n))
    qc.measure(range(n), range(n))
    return qc
