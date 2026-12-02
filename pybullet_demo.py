"""PyBullet demo: a sphere visits 4 waypoints. The quantum planner runs asynchronously in a
thread; the control loop keeps following the last valid plan (initially the naive order)
until the new plan arrives. Uses DIRECT mode (headless); switch to p.GUI to watch."""
import threading
import time
import numpy as np
import pybullet as p
from quantum_poc import AerNoisyBackend, LatencyInjector
from quantum_poc.planner import quantum_plan, tour_cost

wp = np.random.default_rng(5).random((4, 3)) * [2, 2, 0.5] + [0, 0, 0.3]
plan = {"tour": (1, 2, 3), "ready_at": None}
T0 = time.time()


def planner():
    b = LatencyInjector(AerNoisyBackend(1.0), latency_s=1.0, real_sleep=True)
    tour, cost, r = quantum_plan(wp, b, 1024, seed=0)
    plan["tour"], plan["ready_at"] = tour, time.time() - T0
    print(f"new plan {tour} cost={cost:.2f} (naive {tour_cost(wp, (1, 2, 3)):.2f}) "
          f"after {r.timing['total']:.2f}s")


p.connect(p.DIRECT)
body = p.createMultiBody(0.1, p.createCollisionShape(p.GEOM_SPHERE, radius=0.05), basePosition=wp[0])
threading.Thread(target=planner, daemon=True).start()
pos, k, dt = wp[0].copy(), 0, 1 / 100
t_end = time.time() + 6
while time.time() < t_end:
    order = [0, *plan["tour"]]
    target = wp[order[min(k + 1, 3)]]
    d = target - pos
    if np.linalg.norm(d) < 0.02:
        k = min(k + 1, 3)
    pos += d / (np.linalg.norm(d) + 1e-9) * 1.0 * dt
    p.resetBasePositionAndOrientation(body, pos.tolist(), [0, 0, 0, 1])
    p.stepSimulation()
    time.sleep(dt)
print("done; final tour", plan["tour"], "plan arrived at", plan["ready_at"])
