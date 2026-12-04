"""Confidence intervals for the latency replay.

(a) Stream-level bootstrap of the simulated replay (results/latency_replay.csv): whole streams are resampled (12 streams, with all
    their draws) and the median ratio over all rows is recomputed; 95% percentile interval, for every (source, queue, mode, D).
(b) Latency-sample bootstrap of the scheduling model (analytic_model.py): the 35 measured round-trip latencies are
    resampled with replacement, the model ratio is evaluated at the resampled median latency, and the 95% interval of
    that ratio is reported. This shows how much the conclusions depend on having only 35 latency samples.

Usage: python experiments/replay_bootstrap.py   (writes results/replay_bootstrap.csv)"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from analytic_model import stream_ratio

ALPHA, T, N, B = 0.127, 3.28, 8, 5000
rng = np.random.default_rng(0)

rp = pd.read_csv("results/latency_replay.csv")
rows = []
for (src, q, m, D), g in rp.groupby(["source", "queue", "mode", "lookahead"]):
    by = {k: v.ratio.to_numpy() for k, v in g.groupby("stream")}
    keys = list(by)
    meds = np.empty(B)
    for b in range(B):                      # resample whole streams, then take the median over all their rows
        pick = rng.integers(0, len(keys), len(keys))
        meds[b] = np.median(np.concatenate([by[keys[i]] for i in pick]))
    lo, hi = np.percentile(meds, [2.5, 97.5])
    rows.append(dict(kind="simulation", source=src, queue=q, mode=m, D=int(D), median=float(g.ratio.median()),
                     lo=float(lo), hi=float(hi)))

hw = pd.read_csv("results/hw_timing.csv").total_s.to_numpy()
lv = pd.read_csv("results/live_ibm.csv")
live = lv[(lv["mode"] != "greedy") & lv.latency_s.notna()].latency_s.to_numpy()
lat = np.concatenate([hw, live])
print("latency samples:", len(lat), "median %.2f" % np.median(lat))
res = np.median(lat[rng.integers(0, len(lat), (B, len(lat)))], axis=1)
print("median latency 95%% CI: %.2f to %.2f s" % tuple(np.percentile(res, [2.5, 97.5])))
for q in ("parallel", "serial"):
    for m in ("async", "sync"):
        for D in (1, 2, 4, 8):
            vals = np.array([stream_ratio(L, T, D, N, m, q == "serial", ALPHA) for L in res])
            lo, hi = np.percentile(vals, [2.5, 97.5])
            rows.append(dict(kind="model_latency_bootstrap", source="resampled median", queue=q, mode=m, D=D,
                             median=float(stream_ratio(np.median(lat), T, D, N, m, q == "serial", ALPHA)),
                             lo=float(lo), hi=float(hi)))
out = pd.DataFrame(rows)
out.to_csv("results/replay_bootstrap.csv", index=False)
pd.set_option("display.width", 160)
print(out[(out.source == "constant") | (out.kind != "simulation")].round(3).to_string())
print(out[out.source == "empirical"].round(3).to_string())
