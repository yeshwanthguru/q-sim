import os
import time
from qiskit import transpile
from qiskit_aer import AerSimulator
from qiskit_aer.noise import NoiseModel, depolarizing_error, ReadoutError
from .backend import QuantumBackend, RunResult

BASIS = ["rz", "sx", "x", "cx", "id"]
# Optional GPU simulation (needs qiskit-aer-gpu): set AER_DEVICE=GPU. Default is unchanged (CPU, automatic method).
_EXTRA = {"device": "GPU", "method": "statevector"} if os.environ.get("AER_DEVICE", "CPU").upper() == "GPU" else {}


class AerIdealBackend(QuantumBackend):
    name = "aer-ideal"

    def __init__(self):
        self.sim = AerSimulator(**_EXTRA)

    def run(self, circuit, shots=1024, seed=None):
        t0 = time.perf_counter()
        tc = transpile(circuit, self.sim, optimization_level=1, seed_transpiler=seed)
        counts = self.sim.run(tc, shots=shots, seed_simulator=seed).result().get_counts()
        dt = time.perf_counter() - t0
        return RunResult(dict(counts), shots, self.name, {"exec": dt, "total": dt})


class AerNoisyBackend(QuantumBackend):
    """Depolarizing + readout noise. noise_scale multiplies the baseline rates
    (baseline ~ typical superconducting chip: 1q 3e-4, 2q 1e-2, readout 2%)."""

    def __init__(self, noise_scale=1.0, p1=3e-4, p2=1e-2, p_ro=0.02):
        self.noise_scale = noise_scale
        self.name = f"aer-noisy-x{noise_scale}"
        nm = NoiseModel(basis_gates=BASIS)
        s = noise_scale
        nm.add_all_qubit_quantum_error(depolarizing_error(min(p1 * s, 0.75), 1), ["rz", "sx", "x"])
        nm.add_all_qubit_quantum_error(depolarizing_error(min(p2 * s, 0.9), 2), ["cx"])
        p = min(p_ro * s, 0.5)
        nm.add_all_qubit_readout_error(ReadoutError([[1 - p, p], [p, 1 - p]]))
        self.sim = AerSimulator(noise_model=nm, basis_gates=BASIS, **_EXTRA)

    def run(self, circuit, shots=1024, seed=None):
        t0 = time.perf_counter()
        tc = transpile(circuit, basis_gates=BASIS, optimization_level=1, seed_transpiler=seed)
        counts = self.sim.run(tc, shots=shots, seed_simulator=seed).result().get_counts()
        dt = time.perf_counter() - t0
        return RunResult(dict(counts), shots, self.name, {"exec": dt, "total": dt, "depth": tc.depth()})


class LatencyInjector(QuantumBackend):
    """Wraps any backend and adds modelled queue/shot latency. By default the
    delay is recorded but not slept (fast sweeps); set real_sleep=True to block."""

    def __init__(self, inner: QuantumBackend, latency_s=0.0, per_shot_s=0.0, real_sleep=False):
        self.inner, self.latency_s, self.per_shot_s, self.real_sleep = inner, latency_s, per_shot_s, real_sleep
        self.name = f"{inner.name}+lat{latency_s}s"

    def run(self, circuit, shots=1024, seed=None):
        r = self.inner.run(circuit, shots, seed)
        extra = self.latency_s + self.per_shot_s * shots
        if self.real_sleep:
            time.sleep(extra)
        r.timing["injected_latency"] = extra
        r.timing["total"] = r.timing.get("exec", 0.0) + extra
        r.backend = self.name
        return r
