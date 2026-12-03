"""Report and figure for the live closed-loop study (experiments/run_live.py).

  python experiments/make_fig_live.py [results/live_ibm.csv] [--out figures/fig10_live.png]

Prints, per mode, the median makespan ratio against the greedy baseline (paired by instance), a paired Wilcoxon
signed-rank p-value (two-sided, uncorrected), the fraction of episodes in which the plan arrived in time, and the
live call latency distribution. The figure plots the ratio of each async/sync episode against its measured call latency."""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

ap = argparse.ArgumentParser()
ap.add_argument("csv", nargs="?", default="results/live_ibm.csv")
ap.add_argument("--out", default="figures/fig10_live.png")
a = ap.parse_args()
d = pd.read_csv(a.csv)
d = d[d.error.isna() | (d.error == "")] if "error" in d else d
live = d[d["mode"] != "greedy"].copy()
n_inst = live.seed.nunique()
print(f"{a.csv}: {n_inst} instances, {len(live)} live episodes")
lat = live.latency_s.astype(float)
print(f"live call latency: median {lat.median():.1f} s, min {lat.min():.1f}, max {lat.max():.1f}")
for mode in ("async", "sync"):
    g = live[live["mode"] == mode]
    r = g.ratio.astype(float)
    try:
        p = wilcoxon(r - 1.0).pvalue if len(r) >= 6 and (r != 1).any() else float("nan")
    except ValueError:
        p = float("nan")
    print(f"{mode:5s}: median ratio {r.median():.3f} (mean {r.mean():.3f}); better than greedy in {(r < 1).sum()}/{len(r)}, "
          f"worse in {(r > 1).sum()}; plan arrived in time/used in {int(g.plan_used.sum())}/{len(g)}; Wilcoxon p = {p:.3f} (uncorrected)")

plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
fig, ax = plt.subplots(figsize=(5.2, 3.6))
for mode, col, mk in (("async", "#1b6ca8", "o"), ("sync", "#d95f02", "s")):
    g = live[live["mode"] == mode]
    ax.scatter(g.latency_s.astype(float), g.ratio.astype(float), s=26, color=col, marker=mk, label=mode)
ax.axhline(1.0, color="k", lw=0.8, ls="--")
ax.set_xlabel("measured call latency (s)")
ax.set_ylabel("makespan / greedy-only")
ax.set_title(f"Live closed loop ({n_inst} instances)", fontsize=10)
ax.legend(frameon=False)
fig.tight_layout()
os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
fig.savefig(a.out, dpi=200, bbox_inches="tight")
print("saved", a.out)
