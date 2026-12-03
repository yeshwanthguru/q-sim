"""Render a frame sequence of one control-loop episode from the PyBullet scene used in the experiments.

The plan is QAOA (noise x1, 128 shots) with true-cost re-ranking, applied in async mode after a latency L.
The instance is the one with the median makespan ratio (async plan / greedy-only) among the first N_TRY
instances of the latency study (seeds 777+k, n=10), so it is not hand-picked for a good-looking result.
Frames are PyBullet camera images (software renderer, top-down orthographic view); trails are the recorded
robot positions. Usage: python experiments/render_frames.py [latency_s=1.0] [out=figures/fig_frames.png]
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pybullet as p

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from quantum_poc import AerNoisyBackend
from quantum_poc.qaoa import make_makespan_instance, tune, qaoa_circuit, STARTS
from quantum_poc import loopsim

L = float(sys.argv[1]) if len(sys.argv) > 1 else 1.0
OUT = sys.argv[2] if len(sys.argv) > 2 else "figures/fig_frames.png"
N, N_TRY, RATE, SHOTS = 10, 12, 50, 128
backend = AerNoisyBackend(1.0)
RC = ["#1b6ca8", "#d95f02"]


def plan_for(k):
    inst = make_makespan_instance(N, seed=777 + k)
    g, b, _ = tune(inst, 2, seed=k)
    counts = backend.run(qaoa_circuit(inst, g, b), SHOTS, seed=k).counts
    return inst, int(min(counts, key=lambda s: inst.T[int(s, 2)]), 2)


cands = []
for k in range(N_TRY):
    inst, x = plan_for(k)
    g = loopsim.run_episode(inst.pts, None, 0.0, "none", RATE)["makespan"]
    a = loopsim.run_episode(inst.pts, x, L, "async", RATE)["makespan"]
    cands.append((a / g, k, inst, x))
cands.sort(key=lambda c: c[0])
ratio, k, inst, x = cands[len(cands) // 2]
pts = inst.pts
print(f"instance seed {777 + k}, async/greedy ratio {ratio:.3f} (median of {N_TRY})")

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
t_switch = next(t for t, _, _, up in rec if up)
t_end = rec[-1][0]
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
print("saved", OUT, "| t_switch", round(t_switch, 2), "t_end", round(t_end, 2))
