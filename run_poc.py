"""PoC: Bell + Grover(4q) + waypoint planner across ideal / noisy / latency backends."""
import numpy as np
from quantum_poc import AerIdealBackend, AerNoisyBackend, LatencyInjector
from quantum_poc.circuits import bell, grover
from quantum_poc.planner import classical_best, quantum_plan

backs = [AerIdealBackend()] + [AerNoisyBackend(s) for s in (0.5, 1, 2, 4)]
print("== Bell: P(00)+P(11) ==")
for b in backs:
    r = b.run(bell(), 4000, seed=1)
    print(f"{b.name:16s} {(r.counts.get('00', 0) + r.counts.get('11', 0)) / 4000:.3f}")
print("== Grover 4q, P(marked 1011) ==")
for b in backs:
    r = b.run(grover(4, {0b1011}), 4000, seed=1)
    print(f"{b.name:16s} {r.counts.get('1011', 0) / 4000:.3f}  depth={r.timing.get('depth', '-')}")
print("== Waypoint planner (20 instances): fraction optimal tour found ==")
rng = np.random.default_rng(0)
insts = [rng.random((4, 3)) for _ in range(20)]
for b in backs:
    ok = sum(abs(quantum_plan(w, b, 1024, seed=i)[1] - classical_best(w)[1]) < 1e-9
             for i, w in enumerate(insts))
    print(f"{b.name:16s} {ok / 20:.2f}")
lat = LatencyInjector(AerIdealBackend(), latency_s=5.0, per_shot_s=0.001)
_, _, r = quantum_plan(insts[0], lat, 1024, seed=0)
print(f"latency demo: total={r.timing['total']:.2f}s (injected {r.timing['injected_latency']:.2f}s)"
      " -> misses a 10 Hz loop (0.1 s budget)")
