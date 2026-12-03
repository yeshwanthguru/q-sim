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
        vis = p.createVisualShape(p.GEOM_SPHERE, radius=0.02)   # visual only; used when rendering frames
        _bodies = []
        for _ in range(2):
            b = p.createMultiBody(0.1, shape, vis, basePosition=[0, 0, 0.05])
            p.changeDynamics(b, -1, linearDamping=0.0, angularDamping=0.0)
            p.setCollisionFilterGroupMask(b, -1, 0, 0)  # robots ignore each other
            _bodies.append(b)
    return _bodies


def _nearest(pos, cand, pts):
    d = np.linalg.norm(pts[cand] - pos, axis=1)
    return cand[int(np.argmin(d))]


def run_episode(pts, assign_x, latency_s, mode, rate_hz, speed=0.5, radius=0.04, max_t=120.0, on_tick=None):
    """Returns dict(makespan, plan_used, stall). on_tick(t, pos, unvisited, use_plan) is called after every
    control tick (used only to record or render episodes)."""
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
        if on_tick is not None:
            on_tick(t, pos.copy(), unvisited.copy(), use_plan)
    return {"makespan": t, "plan_used": bool(group is not None and tick > ready_ticks), "stall": stall}


def stream_total_time(pts_list, xs, latency_s, lookahead, mode, rate_hz, serial_queue=False):
    """Total time to finish a stream of batches with plan lookahead.

    Batch k is announced `lookahead` batches ahead, so its plan request is sent when batch
    (k - lookahead) starts (at t = 0 for k < lookahead). A plan takes `latency_s`. With
    serial_queue=True the QPU serves one request at a time (ready_k = max(request_k, ready_{k-1}) + L);
    otherwise requests are served in parallel. Batch k then pays only the remaining latency
    max(0, ready_k - start_k) in sync mode, or runs on the greedy fallback until ready in async mode.
    Each batch restarts the robots from their start positions (a simplification)."""
    starts, ready_prev, t = [], 0.0, 0.0
    for k, (pts, x) in enumerate(zip(pts_list, xs)):
        req = 0.0 if k < lookahead else starts[k - lookahead]
        base = max(req, ready_prev) if serial_queue else req
        ready = base + latency_s
        ready_prev = ready
        starts.append(t)
        r = run_episode(pts, x, max(0.0, ready - t), mode, rate_hz)
        t += r["makespan"]
    return t


def run_episode_live(pts, planner, mode, rate_hz, speed=0.5, radius=0.04, max_t=120.0, realtime=True):
    """Closed-loop episode in which the plan comes from a LIVE planner call (wall-clock latency).

    `planner.start()` is called once at t = 0 and must return immediately; `planner.poll()` returns the
    assignment (an int) once the call has finished, else None; `planner.wait()` blocks until it has.
    async : robots follow the greedy fallback and switch to the plan on the first tick after it arrives.
    sync  : robots stand still until the plan arrives (the blocking call is the stall).
    With realtime=True the loop is paced at rate_hz in wall-clock time, so the simulated clock and the
    planner's real latency are the same clock. Returns dict(makespan, plan_used, stall, switch_t)."""
    import time
    bodies = _init()
    n = len(pts)
    dt = 1.0 / rate_hz
    p.setTimeStep(dt)
    pos = ARENA_STARTS.copy()
    for b, q in zip(bodies, pos):
        p.resetBasePositionAndOrientation(b, [q[0], q[1], 0.05], [0, 0, 0, 1])
        p.resetBaseVelocity(b, [0, 0, 0], [0, 0, 0])
    unvisited = np.ones(n, dtype=bool)
    wall0 = time.time()
    planner.start()
    group, switch_t, stall = None, None, 0.0
    if mode == "sync":
        x = planner.wait()
        stall = time.time() - wall0
        group, switch_t = np.array([(x >> i) & 1 for i in range(n)]), stall
    t = stall
    while unvisited.any() and t < max_t:
        tick_start = time.time()
        if group is None:
            x = planner.poll()
            if x is not None:
                group, switch_t = np.array([(x >> i) & 1 for i in range(n)]), t
        use_plan = group is not None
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
        unvisited[[c for c in cand_all
                   if min(np.linalg.norm(pts[c] - pos[0]), np.linalg.norm(pts[c] - pos[1])) < radius]] = False
        t += dt
        if realtime:
            time.sleep(max(0.0, dt - (time.time() - tick_start)))
    return {"makespan": t, "plan_used": switch_t is not None, "stall": stall, "switch_t": switch_t}
