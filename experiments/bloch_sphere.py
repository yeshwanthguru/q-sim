"""Bloch-sphere figure: per-qubit states of the QAOA circuit used in the hardware study (objective A, n = 10,
p = 2, instance seed 9000, angles tuned noise-free as in the other studies).

Exact statevector, ideal-simulator tomography and noisy-simulator tomography (noise x1) are always drawn;
real-hardware tomography is added when --hw points to the JSON written by experiments/hw_bloch.py collect.
Usage: python experiments/bloch_sphere.py [--shots 2048] [--hw results/hw_bloch.json] [--out figures/fig9_bloch.png]
"""
import argparse
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from quantum_poc import AerIdealBackend, AerNoisyBackend
from quantum_poc.bloch import exact_bloch, tomography_circuits, bloch_from_counts
from quantum_poc.qaoa import make_instance, tune, qaoa_circuit

ap = argparse.ArgumentParser()
ap.add_argument("--shots", type=int, default=2048)
ap.add_argument("--hw", default=None)
ap.add_argument("--out", default="figures/fig9_bloch.png")
args = ap.parse_args()
N, SEED = 10, 9000

inst = make_instance(N, seed=SEED)
g, b, _ = tune(inst, 2, seed=0)
qc = qaoa_circuit(inst, g, b)
series = {"exact": exact_bloch(qc)}
for name, be in (("ideal sim", AerIdealBackend()), ("noisy sim x1", AerNoisyBackend(1.0))):
    series[name] = bloch_from_counts([be.run(c, args.shots, seed=1).counts for c in tomography_circuits(qc)], N)
if args.hw:
    h = json.load(open(args.hw))
    series[f"hardware ({h['backend']})"] = bloch_from_counts([h["counts"][a] for a in "xyz"], N)

style = {"exact": ("#222222", "o", 40), "ideal sim": ("#1b6ca8", "^", 30), "noisy sim x1": ("#d95f02", "s", 30)}
hw_key = next((k for k in series if k.startswith("hardware")), None)
if hw_key:
    style[hw_key] = ("#2a9d4b", "D", 34)

fig = plt.figure(figsize=(10.5, 4.6))
ax = fig.add_subplot(1, 2, 1, projection="3d")
u, v = np.mgrid[0:2 * np.pi:60j, 0:np.pi:30j]
ax.plot_surface(np.cos(u) * np.sin(v), np.sin(u) * np.sin(v), np.cos(v), color="#9ec3e6", alpha=0.10, linewidth=0)
t = np.linspace(0, 2 * np.pi, 200)
for xs, ys, zs in ((np.cos(t), np.sin(t), 0 * t), (np.cos(t), 0 * t, np.sin(t)), (0 * t, np.cos(t), np.sin(t))):
    ax.plot(xs, ys, zs, color="#888", lw=0.6)
for vec, lab in (((1.25, 0, 0), "x"), ((0, 1.25, 0), "y"), ((0, 0, 1.25), "z")):
    ax.plot([0, vec[0] * 0.9], [0, vec[1] * 0.9], [0, vec[2] * 0.9], color="#666", lw=0.8)
    ax.text(*vec, lab, fontsize=10, ha="center")
ax.text(0, 0, 1.4, r"$|0\rangle$", ha="center", fontsize=9)
ax.text(0, 0, -1.5, r"$|1\rangle$", ha="center", fontsize=9)
for name, vecs in series.items():
    c, mk, s = style[name]
    for v_ in vecs:
        ax.plot([0, v_[0]], [0, v_[1]], [0, v_[2]], color=c, lw=0.6, alpha=0.5)
    ax.scatter(vecs[:, 0], vecs[:, 1], vecs[:, 2], color=c, marker=mk, s=s, label=name, depthshade=False)
ax.set_box_aspect((1, 1, 1)); ax.set_axis_off(); ax.view_init(elev=42, azim=-62)
ax.set_xlim(-1.1, 1.1); ax.set_ylim(-1.1, 1.1); ax.set_zlim(-1.1, 1.1)
ax.legend(frameon=False, fontsize=8, loc="lower left", bbox_to_anchor=(-0.05, -0.02))
ax.set_title("Single-qubit states (10 qubits)", fontsize=10)

ax2 = fig.add_subplot(1, 2, 2)
w = 0.8 / len(series)
for i, (name, vecs) in enumerate(series.items()):
    c, mk, s = style[name]
    ax2.bar(np.arange(N) + (i - (len(series) - 1) / 2) * w, np.linalg.norm(vecs, axis=1), w, color=c, label=name)
ax2.set_xticks(range(N)); ax2.set_xlabel("qubit"); ax2.set_ylabel("length of Bloch vector (1 = pure)")
ax2.set_ylim(0, 1.0); ax2.spines[["top", "right"]].set_visible(False)
ax2.set_title("Mixedness: entanglement plus noise", fontsize=10)
fig.tight_layout()
os.makedirs(os.path.dirname(args.out), exist_ok=True)
fig.savefig(args.out, dpi=200, bbox_inches="tight")
print("saved", args.out)
for name, vecs in series.items():
    print(f"{name:22s} mean |r| = {np.linalg.norm(vecs, axis=1).mean():.3f}   "
          f"mean |r - exact| = {np.linalg.norm(vecs - series['exact'], axis=1).mean():.3f}")
