"""Offline simulation of a real device using IBM's published calibration snapshots shipped with
qiskit-ibm-runtime (fake backends). No account, token or network access is used: circuits are routed
onto the device's coupling map and basis gates, and simulated with that snapshot's noise model."""
import time

from qiskit import transpile
from qiskit_aer import AerSimulator
from .backend import QuantumBackend, RunResult


class FakeDeviceBackend(QuantumBackend):
    def __init__(self, device="FakeSherbrooke", optimization_level=1):
        from qiskit_ibm_runtime import fake_provider
        self.fake = getattr(fake_provider, device)()
        self.sim = AerSimulator.from_backend(self.fake)
        self.opt = optimization_level
        self.name = f"device-{device.replace('Fake', '').lower()}"

    def run(self, circuit, shots=1024, seed=None):
        t0 = time.perf_counter()
        tc = transpile(circuit, self.fake, optimization_level=self.opt, seed_transpiler=seed)
        counts = self.sim.run(tc, shots=shots, seed_simulator=seed).result().get_counts()
        dt = time.perf_counter() - t0
        ops = tc.count_ops()
        n2q = sum(v for k, v in ops.items() if k in ("cx", "ecr", "cz"))
        return RunResult(dict(counts), shots, self.name,
                         {"exec": dt, "total": dt, "depth": tc.depth(), "two_qubit_gates": n2q})
