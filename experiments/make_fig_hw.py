"""Figure 8: simulator versus real hardware on the same 15 circuits (5 instances at each n = 10, 12, 14).
Each point is one instance: x = offline Sherbrooke device model, y = ibm_fez hardware (results/hw_timing.csv).
Usage: python experiments/make_fig_hw.py"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

hw = pd.read_csv("results/hw_timing.csv")
sim = pd.read_csv("results/device_multi.csv")
sim = sim[sim.backend == "FakeSherbrooke"][["n", "inst", "ar_mean", "ar_best"]]
m = hw.merge(sim, on=["n", "inst"], suffixes=("_hw", "_sim"))
assert len(m) == 15

plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
col = {10: "#1b6ca8", 12: "#d95f02", 14: "#2a9d4b"}
fig, axes = plt.subplots(1, 2, figsize=(9, 3.6))
for ax, key, title, lim, pos in ((axes[0], "ar_mean", "Mean-sample AR", (0.70, 0.82), (0.04, 0.95, "top")),
                                 (axes[1], "ar_best", "Best-of-128 AR", (0.88, 1.02), (0.96, 0.05, "bottom"))):
    for n in (10, 12, 14):
        g = m[m.n == n]
        ax.scatter(g[key + "_sim"], g[key + "_hw"], s=28, color=col[n], label=f"n={n}")
    ax.plot(lim, lim, color="k", lw=0.8, ls="--")
    r = np.corrcoef(m[key + "_sim"], m[key + "_hw"])[0, 1]
    d = (m[key + "_hw"] - m[key + "_sim"]).mean()
    ax.text(pos[0], pos[1], f"mean (hw - model) = {d:+.3f}\nPearson r = {r:.2f}", transform=ax.transAxes, va=pos[2],
            ha="left" if pos[0] < 0.5 else "right", fontsize=8.5)
    ax.set_xlim(lim); ax.set_ylim(lim); ax.set_aspect("equal")
    ax.set_xlabel("device model (Sherbrooke snapshot)"); ax.set_ylabel("real hardware (ibm_fez)")
    ax.set_title(title, fontsize=10)
axes[0].legend(frameon=False, fontsize=8, loc="lower right")
fig.tight_layout()
fig.savefig("figures/fig8_sim_vs_hardware.png", dpi=200, bbox_inches="tight")
print("saved figures/fig8_sim_vs_hardware.png")
for key in ("ar_mean", "ar_best"):
    d = m[key + "_hw"] - m[key + "_sim"]
    print(key, "mean diff", round(d.mean(), 4), "sd", round(d.std(), 4), "r", round(np.corrcoef(m[key + "_sim"], m[key + "_hw"])[0, 1], 3))
