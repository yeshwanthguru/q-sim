"""Analytic scheduling model of the latency results, checked against the simulations.

Model (no robot dynamics): a stream of N batches, each lasting T seconds under the greedy planner and
(1 - alpha) T seconds when the quantum plan is available from the start. Batch k is announced D batches
ahead, so its request is sent when batch k - D starts (at t = 0 for k < D) and the plan is ready L seconds
later (parallel queue) or after the previous request has finished (serial queue). Let w be the time the
plan is still missing when batch k starts.
  sync : the batch stalls for w, then runs with the plan:           d = w + (1 - alpha) T
  async: greedy until the plan arrives, then the plan (linear gain): d = T (1 - alpha max(0, 1 - w / T))
Single task (D = 0, one batch): sync ratio = (1 - alpha) + L / T.

Closed-form consequences (steady state, parallel queue): w = max(0, L - D T) in async mode, so the full gain
alpha is obtained for L <= D (1 - alpha) T (approximately L <= D T) and vanishes at L = (D + 1) T; in sync mode the mean stall is
w = max(0, (L - D (1 - alpha) T) / (D + 1)) per batch (the stall alternates between batches). For a serial queue the requests complete L apart, so
for L > T the lag grows by L - T per batch and an asynchronous plan never arrives in time.

Usage: python experiments/analytic_model.py   (reads results/*.csv, writes results/analytic_model_check.csv
and figures/fig12_analytic_model.png)
"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def stream_ratio(L, T, D, N, mode, serial, alpha):
    """Model total time over greedy-only total time for a stream of N batches."""
    t, ready_prev, starts = 0.0, 0.0, []
    for k in range(N):
        req = 0.0 if k < D else starts[k - D]
        base = max(req, ready_prev) if serial else req
        ready = base + L
        ready_prev = ready
        starts.append(t)
        w = max(0.0, ready - t)
        if mode == "sync":
            d = w + (1 - alpha) * T
        else:
            d = T * (1 - alpha * max(0.0, 1 - w / T))
        t += d
    return t / (N * T)


def fit_alpha(rows, mode, serial, N):
    best = None
    for a in np.linspace(0.0, 0.3, 301):
        err = sum((stream_ratio(L, T, D, N, mode, serial, a) - r) ** 2 for L, T, D, r in rows)
        if best is None or err < best[0]:
            best = (err, a)
    return best[1]


def main():
    out = []
    # 1) parallel-queue test: async, 8 batches, 3 speeds, D in {1,2,3,4,6}, L/T grid
    pq = pd.read_csv("results/parallel_queue_test48.csv")
    med = pq.groupby(["speed", "lookahead", "lat_over_T"]).agg(L=("latency", "median"), T=("T", "median"),
                                                               ratio=("ratio", "median")).reset_index()
    rows = [(r.L, r["T"], int(r.lookahead), r.ratio) for _, r in med.iterrows()]
    N = 8
    alpha = fit_alpha(rows, "async", False, N)
    med["model"] = [stream_ratio(L, T, D, N, "async", False, alpha) for L, T, D, _ in rows]
    mae = (med.model - med.ratio).abs().mean()
    mx = (med.model - med.ratio).abs().max()
    print("parallel async: alpha=%.3f  MAE=%.4f  max=%.4f  (%d cells)" % (alpha, mae, mx, len(med)))
    out.append(dict(study="parallel_async", alpha=alpha, mae=mae, maxerr=mx, cells=len(med)))
    med.to_csv("results/analytic_model_check.csv", index=False)

    # 2) out-of-sample: replay with constant 9.04 s latency (sync/async, serial/parallel, D)
    rp = pd.read_csv("results/latency_replay.csv")
    src = [s for s in rp.source.unique() if "const" in str(s).lower()]
    print("replay sources:", rp.source.unique().tolist())
    c = rp[rp.source == src[0]]
    Tg = c.greedy_total.median() / 8
    L = 9.04
    print("replay: T=%.2f s, L=%.2f s" % (Tg, L))
    for (q, m, D), g in c.groupby(["queue", "mode", "lookahead"]):
        obs = g.ratio.median()
        mod = stream_ratio(L, Tg, int(D), 8, m, q == "serial", alpha)
        out.append(dict(study="replay_const_%s_%s_D%d" % (q, m, D), obs=obs, model=mod))
        print("  %-8s %-5s D=%d  obs %.3f  model %.3f" % (q, m, D, obs, mod))

    # 3) single-task blocking: ratio = (1 - alpha) + L / T, fitted on L <= 3 s
    se = pd.read_csv("results/sensitivity.csv")
    sg = se[(se.n == 10) & (se.rate == 50)]
    Tgr = sg[sg.study == "greedy"].groupby("speed").batch_dur.median()
    sb = sg[sg.study == "sync_single"].groupby(["speed", "latency"]).ratio.median().reset_index()
    for sp, g in sb.groupby("speed"):
        T = Tgr[sp]
        g = g[g.latency <= 3]
        a = float(np.mean(1 - (g.ratio - g.latency / T)))
        err = (g.ratio - ((1 - a) + g.latency / T)).abs().max()
        thr = 0.10 + a
        print("single sync speed %.2f T=%.2f s: alpha=%.3f max err %.3f; threshold L*/T=%.3f (ratio 1.1)" %
              (sp, T, a, err, thr))
        out.append(dict(study="single_sync_speed%.2f" % sp, alpha=a, maxerr=err, threshold_over_T=thr))
    pd.DataFrame(out).to_csv("results/analytic_model_summary.csv", index=False)

    # figure: parallel async, model vs data for the middle speed
    fig, axs = plt.subplots(1, 2, figsize=(9, 3.4))
    sp = 0.5
    m = med[med.speed == sp]
    for D, col in zip((1, 2, 4), ("C0", "C1", "C2")):
        g = m[m.lookahead == D].sort_values("lat_over_T")
        axs[0].plot(g.lat_over_T, g.ratio, "o", color=col, label="D=%d simulation" % D)
        xs = np.linspace(0.25, 6, 100)
        T = g["T"].iloc[0]
        axs[0].plot(xs, [stream_ratio(x * T, T, D, N, "async", False, alpha) for x in xs], "-", color=col)
    axs[0].set_xlabel("latency / batch duration  L/T")
    axs[0].set_ylabel("total time / greedy-only")
    axs[0].set_title("Parallel queue, async (line: model)", fontsize=9)
    axs[0].legend(fontsize=7)
    xs = np.linspace(0.02, 1.9, 100)
    for sp2, col in zip((0.25, 0.5, 1.0), ("C0", "C1", "C2")):
        g = sb[(sb.speed == sp2) & (sb.latency <= 3)]
        T = Tgr[sp2]
        a = float(np.mean(1 - (g.ratio - g.latency / T)))
        axs[1].plot(g.latency / T, g.ratio, "o", color=col, label="speed %.2f" % sp2)
        axs[1].plot(xs, (1 - a) + xs, "-", color=col)
    axs[1].axhline(1.1, ls=":", color="gray")
    axs[1].set_xlabel("latency / batch duration  L/T")
    axs[1].set_ylabel("blocking ratio to greedy")
    axs[1].set_title("Single task, blocking call (line: model)", fontsize=9)
    axs[1].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig("figures/fig12_analytic_model.png", dpi=200)


if __name__ == "__main__":
    main()
