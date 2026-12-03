"""Sensitivity of the latency thresholds to robot speed, loop rate and number of waypoints n.
Plans: noisy x1 QAOA, 128 shots, surrogate pick (same construction as lookahead_study.py), computed once per
instance and reused across all speed/rate settings. Timing is then varied on the virtual clock of loopsim.
Settings: full speed x rate grid at n=10 (9) + n in {8,12} at rate 50 for each speed (6; n=10/rate 50 is in the grid).
For each setting (12 streams x 8 batches; the first batch of each stream is the 'single task' instance):
  (i)  sync single-task makespan / greedy-only vs latency {0.1,0.3,1,3,10}; threshold = first latency with median > 1.1
  (ii) stream (8 batches) async total / greedy-only, serial + parallel queue, D in {1,2,4}, L in {0.5,1,2,3.5,5,10};
       threshold = latency at which median serial-queue ratio reaches 1.0 (grid and log-interpolated).
Usage: python experiments/sensitivity.py [streams=12] [out=results/sensitivity.csv] [procs=8]
"""
import csv
import math
import os
import sys
import time
from multiprocessing import Pool, get_context

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

STREAMS = int(sys.argv[1]) if len(sys.argv) > 1 else 12
OUT = sys.argv[2] if len(sys.argv) > 2 else "results/sensitivity.csv"
PROCS = int(sys.argv[3]) if len(sys.argv) > 3 else 8
B = 8                      # batches per stream
SHOTS = 128
SYNC_L = [0.1, 0.3, 1.0, 3.0, 10.0]
STREAM_L = [0.5, 1.0, 2.0, 3.5, 5.0, 10.0]
DEPTHS = [1, 2, 4]
SPEEDS, RATES = [0.25, 0.5, 1.0], [10, 50, 100]
SETTINGS = [(sp, r, 10) for sp in SPEEDS for r in RATES] + [(sp, 50, n) for sp in SPEEDS for n in (8, 12)]
MAX_T = 120.0


def make_plan(args):
    n, s, k = args
    from quantum_poc import AerNoisyBackend
    from quantum_poc.qaoa import make_makespan_instance, tune, qaoa_circuit, best_bitstring
    inst = make_makespan_instance(n, seed=51000 + 100 * s + k)
    g, b, _ = tune(inst, 2, seed=k)
    counts = AerNoisyBackend(1.0).run(qaoa_circuit(inst, g, b), SHOTS, seed=s * 100 + k).counts
    return (n, s, k), (inst.pts, int(best_bitstring(inst, counts), 2))


PLANS = {}


def stream_total(pts_list, xs, L, D, rate, speed, serial):
    """Copy of loopsim.stream_total_time (async only) with a speed argument."""
    from quantum_poc.loopsim import run_episode
    starts, ready_prev, t = [], 0.0, 0.0
    for k, (pts, x) in enumerate(zip(pts_list, xs)):
        req = 0.0 if k < D else starts[k - D]
        ready = (max(req, ready_prev) if serial else req) + L
        ready_prev = ready
        starts.append(t)
        t += run_episode(pts, x, max(0.0, ready - t), "async", rate, speed=speed)["makespan"]
    return t


def run_setting(setting):
    from quantum_poc.loopsim import run_episode
    speed, rate, n = setting
    rows = []
    for s in range(STREAMS):
        pts_list = [PLANS[(n, s, k)][0] for k in range(B)]
        xs = [PLANS[(n, s, k)][1] for k in range(B)]
        gm = [run_episode(p, None, 0.0, "none", rate, speed=speed, max_t=MAX_T)["makespan"] for p in pts_list]
        base = dict(speed=speed, rate=rate, n=n, stream=s)
        rows.append(dict(base, study="greedy", queue="-", latency=0.0, lookahead=0, value=gm[0], greedy=gm[0],
                         ratio=1.0, batch_dur=float(np.mean(gm)), capped=int(gm[0] >= MAX_T - 1)))
        for L in SYNC_L:
            m = run_episode(pts_list[0], xs[0], L, "sync", rate, speed=speed, max_t=MAX_T)["makespan"]
            rows.append(dict(base, study="sync_single", queue="-", latency=L, lookahead=0, value=m, greedy=gm[0],
                             ratio=m / gm[0], batch_dur=gm[0], capped=int(m >= MAX_T - 1)))
        for serial in (True, False):
            for L in STREAM_L:
                for D in DEPTHS:
                    tot = stream_total(pts_list, xs, L, D, rate, speed, serial)
                    rows.append(dict(base, study="stream_async", queue="serial" if serial else "parallel",
                                     latency=L, lookahead=D, value=tot, greedy=sum(gm), ratio=tot / sum(gm),
                                     batch_dur=float(np.mean(gm)), capped=0))
    return rows


def crossing(lats, vals, level, above=True):
    """First latency (grid) where vals >= level (above) ; plus log-linear interpolated crossing. None if never."""
    for i, v in enumerate(vals):
        if (v >= level if above else v > level):
            if i == 0:
                return lats[0], lats[0]
            x0, x1, y0, y1 = math.log(lats[i - 1]), math.log(lats[i]), vals[i - 1], v
            f = 0.0 if y1 == y0 else (level - y0) / (y1 - y0)
            return lats[i], math.exp(x0 + f * (x1 - x0))
    return None, None


if __name__ == "__main__":
    t0 = time.time()
    ns = sorted({s[2] for s in SETTINGS})
    jobs = [(n, s, k) for n in ns for s in range(STREAMS) for k in range(B)]
    with Pool(PROCS) as pool:
        PLANS.update(dict(pool.map(make_plan, jobs, chunksize=4)))
        print(f"plans built: {len(PLANS)} ({time.time() - t0:.0f}s)", flush=True)
    with get_context("fork").Pool(PROCS) as pool:      # fork after PLANS is filled
        res = []
        for i, r in enumerate(pool.imap(run_setting, SETTINGS)):
            res.extend(r)
            print(f"setting {i + 1}/{len(SETTINGS)} {SETTINGS[i]} ({time.time() - t0:.0f}s)", flush=True)
    os.makedirs(os.path.dirname(OUT) or ".", exist_ok=True)
    cols = ["speed", "rate", "n", "stream", "study", "queue", "latency", "lookahead", "value", "greedy", "ratio",
            "batch_dur", "capped"]
    with open(OUT, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(res)

    def med(setting, study, queue, L, D):
        v = [r["ratio"] for r in res if (r["speed"], r["rate"], r["n"]) == setting and r["study"] == study
             and r["queue"] == queue and r["latency"] == L and r["lookahead"] == D]
        return float(np.median(v))

    print(f"\n{STREAMS} streams x {B} batches per setting; medians of ratio to greedy-only. batch = mean greedy batch duration (s).")
    hdr = (f"{'speed':>5} {'rate':>4} {'n':>3} {'batch':>6} {'capped%':>7} | {'sync>1.1 grid':>13} {'interp':>7} {'/batch':>6}"
           f" | serial async reaches 1.0: " + " ".join(f"D={d} grid/interp/ratio-to-batch".rjust(30) for d in DEPTHS))
    print(hdr)
    summary = []
    for st in SETTINGS:
        sub = [r for r in res if (r["speed"], r["rate"], r["n"]) == st]
        bd = float(np.mean([r["batch_dur"] for r in sub if r["study"] == "greedy"]))
        capped = 100 * np.mean([r["capped"] for r in sub if r["study"] in ("greedy", "sync_single")])
        sv = [med(st, "sync_single", "-", L, 0) for L in SYNC_L]
        sg, si = crossing(SYNC_L, sv, 1.1, above=False)
        line = f"{st[0]:5.2f} {st[1]:4d} {st[2]:3d} {bd:6.2f} {capped:7.1f} | "
        line += (f"{sg:13.1f} {si:7.2f} {si / bd:6.2f}" if sg is not None else f"{'>10':>13} {'-':>7} {'-':>6}")
        line += " | "
        for D in DEPTHS:
            av = [med(st, "stream_async", "serial", L, D) for L in STREAM_L]
            ag, ai = crossing(STREAM_L, av, 1.0)
            summary.append((st, D, ag, ai, bd))
            line += (f"{ag:5.1f}/{ai:5.2f}/{ai / bd:5.2f}".rjust(30) if ag is not None else f"{'>10 (max ' + format(max(av), '.3f') + ')':>30}")
        print(line)
    print("\nserial-queue async median ratio vs latency, D=2 (and parallel D=2 in brackets):")
    print(f"{'speed':>5} {'rate':>4} {'n':>3} | " + " ".join(f"L={L:<4g}" .rjust(13) for L in STREAM_L))
    for st in SETTINGS:
        print(f"{st[0]:5.2f} {st[1]:4d} {st[2]:3d} | " + " ".join(
            f"{med(st, 'stream_async', 'serial', L, 2):.3f}({med(st, 'stream_async', 'parallel', L, 2):.3f})".rjust(13)
            for L in STREAM_L))
    print("\nsync single-task median ratio vs latency:")
    print(f"{'speed':>5} {'rate':>4} {'n':>3} | " + " ".join(f"L={L:<4g}".rjust(8) for L in SYNC_L))
    for st in SETTINGS:
        print(f"{st[0]:5.2f} {st[1]:4d} {st[2]:3d} | " + " ".join(f"{med(st, 'sync_single', '-', L, 0):8.3f}" for L in SYNC_L))
    print(f"\nsaved {OUT}  total runtime {time.time() - t0:.0f}s")
