"""Render a frame sequence of one control-loop episode from the PyBullet scene used in the experiments.

The plan is QAOA (noise x1, 128 shots) with true-cost re-ranking, applied in async mode after a latency L.
The instance is the one with the median makespan ratio (async plan / greedy-only) among the first N_TRY
instances of the latency study (seeds 777+k, n=10), so it is not hand-picked for a good-looking result.
Frames are PyBullet camera images (software renderer, top-down view); trails are the recorded robot
positions.

  python experiments/render_frames.py [--latency 1.0] [--out figures/fig_frames.png]
  python experiments/render_frames.py --hw results/hw_plan.json [--job TAG] [--out figures/fig_frames_hw.png]

With --hw, the plan is the best true-cost sample from a real-hardware run saved by experiments/hw_plan.py
(same instance seed, same tuned angles) and the latency is that job's measured round trip, unless --latency
is given. Robots and loop stay simulated; if the measured latency exceeds the episode length the plan is
never applied and the frames show only the fallback, which is reported.
"""
import argparse
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pybullet as p

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from quantum_poc import AerNoisyBackend
from quantum_poc.qaoa import make_makespan_instance, tune, qaoa_circuit, best_by_true_cost, STARTS
from quantum_poc import loopsim

ap = argparse.ArgumentParser()
ap.add_argument("--latency", type=float, default=None, help="plan latency in s (default 1.0, or measured with --hw)")
ap.add_argument("--out", default="figures/fig_frames.png")
ap.add_argument("--hw", default=None, help="JSON written by experiments/hw_plan.py collect")
ap.add_argument("--job", default=None, help="tag of the hardware job to use (default: first)")
args = ap.parse_args()
OUT = args.out
N, N_TRY, RATE, SHOTS = 10, 12, 50, 128
backend = AerNoisyBackend(1.0)
RC = ["#1b6ca8", "#d95f02"]


def plan_for(k):
    inst = make_makespan_instance(N, seed=777 + k)
    g, b, _ = tune(inst, 2, seed=k)
    counts = backend.run(qaoa_circuit(inst, g, b), SHOTS, seed=k).counts
    return inst, best_by_true_cost(inst, counts)


if args.hw:
    jobs = json.load(open(args.hw))
    job = next(j for j in jobs if args.job in (None, j["tag"]))
    inst = make_makespan_instance(job["n"], seed=job["seed"])
    x = best_by_true_cost(inst, job["counts"])
    L = args.latency if args.latency is not None else float(job["total_s"])
    print(f"hardware plan from {job['backend']} job {job['tag']} (seed {job['seed']}), latency {L:.1f} s")
else:
    L = args.latency if args.latency is not None else 1.0
    cands = []
    for k in range(N_TRY):
        inst, x = plan_for(k)
        g = loopsim.run_episode(inst.pts, None, 0.0, "none", RATE)["makespan"]
        a = loopsim.run_episode(inst.pts, x, L, "async", RATE)["makespan"]
        cands.append((a / g, k, inst, x))
    cands.sort(key=lambda c: c[0])
    ratio, k, inst, x = cands[len(cands) // 2]
    print(f"instance seed {777 + k}, async/greedy ratio {ratio:.3f} (median of {N_TRY})")
pts = inst.pts

# ---- record the episode, rendering frames from the PyBullet scene ----
bodies = loopsim._init()
floor = p.createMultiBody(0, baseVisualShapeIndex=p.createVisualShape(
    p.GEOM_BOX, halfExtents=[0.6, 0.6, 0.005], rgbaColor=[0.97, 0.97, 0.97, 1]), basePosition=[0.5, 0.5, -0.01])
wps = [p.createMultiBody(0, baseVisualShapeIndex=p.createVisualShape(p.GEOM_SPHERE, radius=0.025,
       rgbaColor=[0.25, 0.25, 0.25, 1]), basePosition=[q[0], q[1], 0.0]) for q in pts]
for b, c in zip(bodies, RC):
    h = c.lstrip("#")
    p.changeVisualShape(b, -1, rgbaColor=[int(h[i:i + 2], 16) / 255 for i in (0, 2, 4)] + [1])
W = 480
view = p.computeViewMatrix([0.5, 0.5, 2.0], [0.5, 0.5, 0.0], [0, 1, 0])
proj = p.computeProjectionMatrixFOV(fov=2 * np.degrees(np.arctan(0.6 / 2.0)), aspect=1.0, nearVal=0.1, farVal=5.0)
EXT = (-0.1, 1.1, -0.1, 1.1)   # world extent seen by the camera at z = 0 (perspective, view half-width 0.6 at z=0)

rec = []   # (t, pos, unvisited, use_plan)
loopsim.run_episode(pts, x, L, "async", RATE, on_tick=lambda t, pos, unv, up: rec.append((t, pos, unv, up)))
t_end = rec[-1][0]
t_switch = next((t for t, _, _, up in rec if up), None)
if t_switch is None:
    print(f"WARNING: latency {L:.1f} s exceeds the episode ({t_end:.2f} s); the plan is never applied")
    picks = [rec[0][0], t_end / 4, t_end / 2, 3 * t_end / 4, t_end]
else:
    picks = [rec[0][0], 0.9 * t_switch, t_switch + 0.4, 0.5 * (t_switch + t_end), t_end]
idx = [int(np.argmin([abs(r[0] - tp) for r in rec])) for tp in picks]


def frame(i):
    t, pos, unv, up = rec[i]
    for b, q in zip(bodies, pos):
        p.resetBasePositionAndOrientation(b, [q[0], q[1], 0.05], [0, 0, 0, 1])
    for w, u in zip(wps, unv):
        p.changeVisualShape(w, -1, rgbaColor=[0.25, 0.25, 0.25, 1] if u else [0.8, 0.8, 0.8, 1])
    img = p.getCameraImage(W, W, view, proj, renderer=p.ER_TINY_RENDERER)[2]
    return np.reshape(img, (W, W, 4))[:, :, :3]


fig, axes = plt.subplots(1, len(idx), figsize=(12.5, 2.9))
for ax, i in zip(axes, idx):
    t, pos, unv, up = rec[i]
    ax.imshow(frame(i), extent=EXT, origin="upper")
    for r in (0, 1):
        tr = np.array([STARTS[r]] + [q[r] for _, q, _, _ in rec[:i + 1]])
        sw = sum(1 for _, _, _, u in rec[:i + 1] if not u)       # ticks before the plan was applied
        ax.plot(tr[:sw + 1, 0], tr[:sw + 1, 1], color=RC[r], lw=1.0, ls=":")
        ax.plot(tr[sw:, 0], tr[sw:, 1], color=RC[r], lw=1.4)
    ax.set_xlim(-0.05, 1.05); ax.set_ylim(-0.05, 1.05)
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_title(f"t = {t:.2f} s  ({'plan' if up else 'fallback'})", fontsize=9)
fig.tight_layout()
os.makedirs(os.path.dirname(OUT), exist_ok=True)
fig.savefig(OUT, dpi=200, bbox_inches="tight")
print("saved", OUT, "| t_switch", None if t_switch is None else round(t_switch, 2), "t_end", round(t_end, 2))
