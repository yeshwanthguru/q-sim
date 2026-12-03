"""Watch the PyBullet control loop: records one episode and writes an animated GIF (real-time speed) so the two
robots can be seen moving to the waypoints, driving the greedy fallback (dotted trail) until the plan arrives
(solid trail). The experiments themselves run headless (p.DIRECT); this script only renders frames from the same scene.

  python experiments/watch_sim.py [--seed 788] [--latency 1.0] [--mode async|sync|none] [--out figures/sim_episode.gif]
  python experiments/watch_sim.py --plan results/live_ibm_plans.json   # use a plan sampled on real hardware
"""
import argparse
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
import numpy as np
import pybullet as p

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from quantum_poc import AerNoisyBackend, loopsim
from quantum_poc.qaoa import make_makespan_instance, tune, qaoa_circuit, best_by_true_cost, STARTS

ap = argparse.ArgumentParser()
ap.add_argument("--seed", type=int, default=788)
ap.add_argument("--latency", type=float, default=1.0)
ap.add_argument("--mode", choices=["async", "sync", "none"], default="async")
ap.add_argument("--plan", default=None, help="JSON from run_live.py / hw_plan.py; uses the first call for --seed")
ap.add_argument("--out", default="figures/sim_episode.gif")
a = ap.parse_args()
N, RATE, SHOTS, EVERY = 10, 50, 128, 5          # every 5th tick of the 50 Hz loop -> 10 frames/s = real time
RC = ["#1b6ca8", "#d95f02"]

inst = make_makespan_instance(N, seed=a.seed)
if a.plan:
    rec_j = next(j for j in json.load(open(a.plan)) if j["seed"] == a.seed)
    x = best_by_true_cost(inst, rec_j["counts"])
    print("plan from", rec_j["backend"], rec_j["tag"])
else:
    g, b, _ = tune(inst, 2, seed=a.seed - 777)
    x = best_by_true_cost(inst, AerNoisyBackend(1.0).run(qaoa_circuit(inst, g, b), SHOTS, seed=1).counts)
pts = inst.pts
rec = []
res = loopsim.run_episode(pts, x, a.latency, a.mode, RATE,
                          on_tick=lambda t, pos, unv, up: rec.append((t, pos, unv.copy(), up)))
print(f"makespan {res['makespan']:.2f} s, plan used: {res['plan_used']}, {len(rec)} ticks")
frames = list(range(0, len(rec), EVERY)) + [len(rec) - 1]

fig, ax = plt.subplots(figsize=(4.6, 4.6))
ax.set_xlim(-0.05, 1.05); ax.set_ylim(-0.05, 1.05); ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
wp = ax.scatter(pts[:, 0], pts[:, 1], s=70, color="#404040", zorder=2)
tr = [ax.plot([], [], color=RC[r], lw=1.4, ls=":")[0] for r in (0, 1)]
tp = [ax.plot([], [], color=RC[r], lw=1.8)[0] for r in (0, 1)]
rb = [ax.plot([], [], "o", color=RC[r], ms=11, zorder=3)[0] for r in (0, 1)]
title = ax.set_title("")


def update(f):
    i = frames[f]
    t, pos, unv, up = rec[i]
    wp.set_color(["#404040" if u else "#cccccc" for u in unv])
    for r in (0, 1):
        path = np.array([STARTS[r]] + [q[r] for _, q, _, _ in rec[:i + 1]])
        sw = sum(1 for _, _, _, u in rec[:i + 1] if not u)
        tr[r].set_data(path[:sw + 1, 0], path[:sw + 1, 1])
        tp[r].set_data(path[sw:, 0], path[sw:, 1])
        rb[r].set_data([pos[r][0]], [pos[r][1]])
    title.set_text(f"t = {t:.2f} s   {a.mode}   " + ("following PLAN" if up else "greedy fallback"))
    return []


os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
FuncAnimation(fig, update, frames=len(frames)).save(a.out, writer=PillowWriter(fps=10))
print("saved", a.out)
