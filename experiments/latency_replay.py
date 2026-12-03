"""Replay the lookahead stream study with MEASURED (variable) QPU round-trip latencies instead of a constant.
Latencies: 15 hardware jobs (results/hw_timing.csv, total_s) + 20 live async/sync calls (results/live_ibm.csv,
latency_s). Per request, latency is drawn from (a) the empirical distribution (bootstrap) or (b) a lognormal
fitted to the 35 samples; a 'constant' source at the empirical median is included for comparison.
Instances/plans are built exactly as in lookahead_study.py (seeds 51000+100*s+k, noisy x1 QAOA, tune depth 2).
Usage: python experiments/latency_replay.py [streams=12] [K=8] [n=10] [draws=5] [out=results/latency_replay.csv]
"""
import csv
import json
import os
import sys
import time

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from quantum_poc import AerNoisyBackend
from quantum_poc.qaoa import make_makespan_instance, tune, qaoa_circuit, best_bitstring
from quantum_poc.loopsim import run_episode

STREAMS = int(sys.argv[1]) if len(sys.argv) > 1 else 12
K = int(sys.argv[2]) if len(sys.argv) > 2 else 8
N = int(sys.argv[3]) if len(sys.argv) > 3 else 10
DRAWS = int(sys.argv[4]) if len(sys.argv) > 4 else 5
OUT = sys.argv[5] if len(sys.argv) > 5 else "results/latency_replay.csv"
RATE, SHOTS = 50, 128
DEPTHS = [1, 2, 4, 8]
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")


def load_latencies():
    hw = pd.read_csv(os.path.join(ROOT, "results", "hw_timing.csv"))["total_s"].dropna().to_numpy(float)
    lv = pd.read_csv(os.path.join(ROOT, "results", "live_ibm.csv"))
    lv = lv[lv["mode"].isin(["async", "sync"])]["latency_s"].dropna().to_numpy(float)
    return hw, lv


def fit_and_save(hw, lv, path):
    x = np.concatenate([hw, lv])
    lx = np.log(x)
    mu, sigma = float(lx.mean()), float(lx.std(ddof=1))
    ks = stats.kstest(x, "lognorm", args=(sigma, 0, np.exp(mu)))
    q = lambda a: {f"p{p}": float(np.percentile(a, p)) for p in (5, 25, 50, 75, 95)}
    out = dict(n=int(len(x)), n_hw_timing=int(len(hw)), n_live=int(len(lv)),
               summary=dict(mean=float(x.mean()), std=float(x.std(ddof=1)), min=float(x.min()), max=float(x.max()),
                            **q(x)),
               lognormal=dict(mu=mu, sigma=sigma, median=float(np.exp(mu)), mean=float(np.exp(mu + sigma ** 2 / 2)),
                              ks_stat=float(ks.statistic), ks_pvalue_optimistic=float(ks.pvalue),
                              note="parameters fitted to the same data (MLE on log), so the KS p-value is optimistic"),
               samples=[float(v) for v in x])
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(out, f, indent=1)
    return x, mu, sigma, out


def stream_total_time_var(pts_list, xs, lats, lookahead, mode, rate_hz, serial_queue=False):
    """Like loopsim.stream_total_time but request k has its own latency lats[k]. Reuses run_episode."""
    starts, ready_prev, t = [], 0.0, 0.0
    for k, (pts, x) in enumerate(zip(pts_list, xs)):
        req = 0.0 if k < lookahead else starts[k - lookahead]
        base = max(req, ready_prev) if serial_queue else req
        ready = base + float(lats[k])
        ready_prev = ready
        starts.append(t)
        r = run_episode(pts, x, max(0.0, ready - t), mode, rate_hz)
        t += r["makespan"]
    return t


if __name__ == "__main__":
    hw, lv = load_latencies()
    x, mu, sigma, fit = fit_and_save(hw, lv, os.path.join(ROOT, "results", "latency_fit.json"))
    med = float(np.median(x))
    print(f"{len(x)} latencies: median {med:.2f}s mean {x.mean():.2f}s min {x.min():.2f} max {x.max():.2f}; "
          f"lognormal mu={mu:.3f} sigma={sigma:.3f} KS={fit['lognormal']['ks_stat']:.3f}")
    backend = AerNoisyBackend(1.0)
    rows, t0 = [], time.time()
    for s in range(STREAMS):
        insts = [make_makespan_instance(N, seed=51000 + 100 * s + k) for k in range(K)]
        pts = [i.pts for i in insts]
        xs = []
        for k, inst in enumerate(insts):
            g, b, _ = tune(inst, 2, seed=k)
            counts = backend.run(qaoa_circuit(inst, g, b), SHOTS, seed=s * 100 + k).counts
            xs.append(int(best_bitstring(inst, counts), 2))
        greedy = sum(run_episode(p, None, 0.0, "none", RATE)["makespan"] for p in pts)
        rng = np.random.default_rng(900 + s)
        draws = [("constant", 0, np.full(K, med))]
        for d in range(DRAWS):
            draws.append(("empirical", d, rng.choice(x, K, replace=True)))
            draws.append(("lognormal", d, rng.lognormal(mu, sigma, K)))
        for source, d, lats in draws:
            for queue in ["parallel", "serial"]:
                for mode in ["async", "sync"]:
                    for D in DEPTHS:
                        tot = stream_total_time_var(pts, xs, lats, D, mode, RATE, serial_queue=(queue == "serial"))
                        rows.append(dict(stream=s, draw=d, queue=queue, mode=mode, lookahead=D, source=source,
                                         total=tot, greedy_total=greedy, ratio=tot / greedy))
        print(f"stream {s + 1}/{STREAMS} ({time.time() - t0:.0f}s)", flush=True)
    os.makedirs(os.path.dirname(os.path.join(ROOT, OUT)), exist_ok=True)
    with open(os.path.join(ROOT, OUT), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["stream", "draw", "queue", "mode", "lookahead", "source", "total",
                                          "greedy_total", "ratio"])
        w.writeheader()
        w.writerows(rows)
    df = pd.DataFrame(rows)
    print(f"\nmedian total/greedy-only ({STREAMS} streams x {K} batches, n={N}; {DRAWS} draws); constant = {med:.2f} s")
    print(f"{'queue':9s} {'mode':6s} {'D':>2} {'constant':>9} {'empirical':>10} {'lognormal':>10}")
    for queue in ["parallel", "serial"]:
        for mode in ["async", "sync"]:
            for D in DEPTHS:
                m = lambda src: df[(df.queue == queue) & (df["mode"] == mode) & (df.lookahead == D) &
                                   (df.source == src)].ratio.median()
                print(f"{queue:9s} {mode:6s} {D:2d} {m('constant'):9.3f} {m('empirical'):10.3f} {m('lognormal'):10.3f}")
    print(f"greedy-only median total {df.greedy_total.median():.1f} s; saved {OUT}")
