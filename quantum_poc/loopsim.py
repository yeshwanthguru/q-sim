"""PyBullet control-loop episode with a (possibly slow) planner, on a virtual clock.

Two point robots (PyBullet spheres, zero gravity, velocity-controlled) must visit all
waypoints. A planner returns an assignment (bit i = which robot visits waypoint i) after a
latency L. Integration modes:
  none   : never use a plan; greedy fallback only
  async  : robots follow a greedy fallback until the plan arrives, then switch to it
  sync   : robots stop and wait for the plan (blocking call), then follow it
The plan is applied on the next control tick after it is ready, so the loop rate
quantises the effective latency: ceil(L / dt) * dt.
"""
import math
import numpy as np
import pybullet as p

_client = None
_bodies = None
from .qaoa import STARTS as ARENA_STARTS


def _init():
    global _client, _bodies
    if _client is None:
        _client = p.connect(p.DIRECT)
        p.setGravity(0, 0, 0)
        shape = p.createCollisionShape(p.GEOM_SPHERE, radius=0.02)
        _bodies = []
        for _ in range(2):
            b = p.createMultiBody(0.1, shape, basePosition=[0, 0, 0.05])
            p.changeDynamics(b, -1, linearDamping=0.0, angularDamping=0.0)
            p.setCollisionFilterGroupMask(b, -1, 0, 0)  # robots ignore each other
            _bodies.append(b)
    return _bodies


def _nearest(pos, cand, pts):
    d = np.linalg.norm(pts[cand] - pos, axis=1)
    return cand[int(np.argmin(d))]


def run_episode(pts, assign_x, latency_s, mode, rate_hz, speed=0.5, radius=0.04, max_t=120.0):
    """Returns dict(makespan, plan_used, stall)."""
    bodies = _init()
    n = len(pts)
    dt = 1.0 / rate_hz
    p.setTimeStep(dt)
    pos = ARENA_STARTS.copy()
    for b, q in zip(bodies, pos):
        p.resetBasePositionAndOrientation(b, [q[0], q[1], 0.05], [0, 0, 0, 1])
        p.resetBaseVelocity(b, [0, 0, 0], [0, 0, 0])
    group = np.array([(assign_x >> i) & 1 for i in range(n)]) if assign_x is not None else None
    ready_ticks = math.ceil(latency_s / dt - 1e-9) if mode != "none" else math.inf
    unvisited = np.ones(n, dtype=bool)
    t, tick, stall = 0.0, 0, 0.0

    if mode == "sync":                      # blocked: robots idle, clock advances
        stall = ready_ticks * dt
        t, tick = stall, ready_ticks

    while unvisited.any() and t < max_t:
        use_plan = group is not None and tick >= ready_ticks
        cand_all = np.flatnonzero(unvisited)
        targets = [None, None]
        for r in (0, 1):
            if use_plan:
                cand = cand_all[group[cand_all] == r]
            else:
                cand = np.array([c for c in cand_all if c != targets[1 - r]], dtype=int)
            if len(cand):
                targets[r] = _nearest(pos[r], cand, pts)
        for r in (0, 1):
            if targets[r] is None:
                v = np.zeros(2)
            else:
                d = pts[targets[r]] - pos[r]
                v = d / (np.linalg.norm(d) + 1e-12) * speed
            p.resetBaseVelocity(bodies[r], [v[0], v[1], 0], [0, 0, 0])
        p.stepSimulation()
        for r in (0, 1):
            pos[r] = p.getBasePositionAndOrientation(bodies[r])[0][:2]
        visited_now = [c for c in cand_all
                       if min(np.linalg.norm(pts[c] - pos[0]), np.linalg.norm(pts[c] - pos[1])) < radius]
        unvisited[visited_now] = False
        tick += 1
        t += dt
    return {"makespan": t, "plan_used": bool(group is not None and tick > ready_ticks), "stall": stall}
