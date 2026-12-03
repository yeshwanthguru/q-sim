"""IBM Quantum (Runtime) hardware access with a hard QPU-time budget guard.

Credentials are read only from the environment (QISKIT_IBM_TOKEN, optional QISKIT_IBM_INSTANCE); nothing is
stored in the repository. Jobs are submitted asynchronously and collected later, because Open Plan queue
waits can last hours. Every submission is recorded in a JSON ledger so the budget survives restarts."""
import json
import os
import time


class BudgetExceeded(RuntimeError):
    pass


class Ledger:
    """Tracks submitted jobs and QPU seconds. Unknown usage is charged at `assume_s` seconds per job."""

    def __init__(self, path, budget_s, assume_s=8.0):
        self.path, self.budget_s, self.assume_s = path, float(budget_s), float(assume_s)
        self.jobs = []
        if os.path.exists(path):
            with open(path) as f:
                self.jobs = json.load(f)["jobs"]

    def charged(self):
        return sum(j["quantum_seconds"] if j.get("quantum_seconds") is not None else self.assume_s for j in self.jobs)

    def check(self):
        if self.charged() + self.assume_s > self.budget_s:
            raise BudgetExceeded(f"budget {self.budget_s:.0f}s: {self.charged():.1f}s charged, "
                                 f"next job assumed {self.assume_s:.0f}s")

    def add(self, **rec):
        self.check()
        self.jobs.append(dict(quantum_seconds=None, **rec))
        self.save()

    def save(self):
        os.makedirs(os.path.dirname(self.path) or ".", exist_ok=True)
        with open(self.path, "w") as f:
            json.dump({"budget_s": self.budget_s, "jobs": self.jobs}, f, indent=1)


def get_service():
    from qiskit_ibm_runtime import QiskitRuntimeService
    token = os.environ.get("QISKIT_IBM_TOKEN")
    if not token:
        raise RuntimeError("QISKIT_IBM_TOKEN is not set in the environment")
    kw = dict(channel="ibm_quantum_platform", token=token)
    if os.environ.get("QISKIT_IBM_INSTANCE"):
        kw["instance"] = os.environ["QISKIT_IBM_INSTANCE"]
    return QiskitRuntimeService(**kw)


def pick_backend(service, min_qubits=14, name=None):
    if name:
        return service.backend(name)
    return service.least_busy(operational=True, simulator=False, min_num_qubits=min_qubits)


def submit(ledger, backend, circuit, shots, tag):
    """Transpile for the device and submit one SamplerV2 job; returns the job id."""
    from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager
    from qiskit_ibm_runtime import SamplerV2
    ledger.check()
    isa = generate_preset_pass_manager(backend=backend, optimization_level=1).run(circuit)
    job = SamplerV2(mode=backend).run([isa], shots=shots)
    ops = isa.count_ops()
    ledger.add(job_id=job.job_id(), backend=backend.name, shots=shots, tag=tag, submitted=time.time(),
               depth=isa.depth(), two_qubit_gates=sum(v for k, v in ops.items() if k in ("cx", "ecr", "cz")))
    return job.job_id()


def parse_metrics(m):
    """Extract queue, execution and usage seconds from Runtime job metrics (missing fields -> None)."""
    from datetime import datetime

    def ts(s):
        return datetime.fromisoformat(s.replace("Z", "+00:00")).timestamp() if s else None

    t = (m or {}).get("timestamps", {}) or {}
    created, running, finished = ts(t.get("created")), ts(t.get("running")), ts(t.get("finished"))
    usage = (m or {}).get("usage", {}) or {}
    return dict(queue_s=(running - created) if created and running else None,
                exec_s=(finished - running) if running and finished else None,
                total_s=(finished - created) if created and finished else None,
                quantum_seconds=usage.get("qpu_charge_time_seconds", usage.get("quantum_seconds")))


def collect(ledger, service):
    """Fetch finished jobs; returns {job_id: (counts, timing)} and updates the ledger with real usage."""
    out = {}
    for j in ledger.jobs:
        job = service.job(j["job_id"])
        status = str(job.status())
        if "DONE" not in status:
            j["status"] = status
            continue
        res = job.result()
        counts = res[0].data.c.get_counts()
        tm = parse_metrics(job.metrics())
        j.update(status="DONE", **tm)
        out[j["job_id"]] = (counts, tm)
    ledger.save()
    return out


class IBMLiveBackend:
    """QuantumBackend-compatible wrapper that makes a blocking call to a real IBM device and waits for the
    result (one SamplerV2 job per run). Used by the live closed-loop study (experiments/run_live.py); every
    job goes through the budget ledger. timing holds the measured queue, execution and round-trip seconds."""

    def __init__(self, ledger, service, backend, tag_prefix="live"):
        self.ledger, self.service, self.backend, self.tag_prefix = ledger, service, backend, tag_prefix
        self.name = f"ibm:{backend.name}"
        self._n = 0

    def run(self, circuit, shots=128, seed=None):
        from .backend import RunResult
        self._n += 1
        t0 = time.time()
        jid = submit(self.ledger, self.backend, circuit, shots, f"{self.tag_prefix}-{self._n}")
        job = self.service.job(jid)
        res = job.result()
        wall = time.time() - t0
        counts = res[0].data.c.get_counts()
        tm = parse_metrics(job.metrics())
        for j in self.ledger.jobs:
            if j["job_id"] == jid:
                j.update(status="DONE", **tm)
        self.ledger.save()
        return RunResult(counts=counts, shots=shots, backend=self.name,
                         timing=dict(wall_s=wall, **{k: v for k, v in tm.items() if v is not None}))
