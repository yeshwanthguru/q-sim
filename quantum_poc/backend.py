"""Backend interface: every backend (ideal sim, noisy sim, real QPU) returns
counts plus timing metadata, so planners never care which one they are using."""
from abc import ABC, abstractmethod
from dataclasses import dataclass, field


@dataclass
class RunResult:
    counts: dict            # bitstring -> shots (qiskit bit order)
    shots: int
    backend: str
    timing: dict = field(default_factory=dict)  # seconds: exec, injected_latency, total


class QuantumBackend(ABC):
    name = "abstract"

    @abstractmethod
    def run(self, circuit, shots: int = 1024, seed: int | None = None) -> RunResult:
        ...
