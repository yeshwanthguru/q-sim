"""Generate paper figures from results/*.csv into figures/*.png. Usage: python experiments/make_figures.py"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyBboxPatch

os.makedirs("figures", exist_ok=True)
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 150})
C = {"ideal": "#1b6ca8", "noise": "#d95f02", "random": "#7f7f7f", "classical": "#2a9d4b", "quantum": "#7b3fa0", "bad": "#c0392b"}
rng = np.random.default_rng(0)


def ci(v):
    v = np.asarray(v, float)
    return np.percentile([np.median(rng.choice(v, len(v))) for _ in range(500)], [2.5, 97.5])


# ---- Fig 1: architecture ----
fig, ax = plt.subplots(figsize=(8, 3.2))
ax.axis("off")
boxes = [(0.02, "PyBullet\ncontrol loop\n(2 robots)", "#e8f1fa"), (0.27, "Async planner\n+ greedy fallback", "#fdf0e3"),
         (0.52, "Latency injector\n(queue + shots)", "#f3e8fa"), (0.77, "QuantumBackend\n(ideal | noisy |\ndevice model |\nIBM QPU)", "#e6f4ea")]
for x, t, col in boxes:
    ax.add_patch(FancyBboxPatch((x, 0.3), 0.2, 0.4, boxstyle="round,pad=0.01", fc=col, ec="#444"))
    ax.text(x + 0.1, 0.5, t, ha="center", va="center", fontsize=9)
for x in (0.22, 0.47, 0.72):
    ax.annotate("", xy=(x + 0.045, 0.5), xytext=(x + 0.005, 0.5), arrowprops=dict(arrowstyle="->", color="#444", lw=1.3))
ax.text(0.5, 0.88, "Plan request (waypoint assignment) flows right; counts + timing metadata flow back", ha="center", fontsize=9)
ax.text(0.5, 0.12, "A plan is applied on the next control tick after its latency elapses; until then the fallback drives the robots",
        ha="center", fontsize=8.5, color="#555")
fig.savefig("figures/fig1_architecture.png", bbox_inches="tight")
plt.close(fig)

# ---- Fig 2: approximation ratio vs noise (sweep30, p=2) ----
df = pd.read_csv("results/qaoa_sweep30.csv")
fig, axes = plt.subplots(1, 2, figsize=(9, 3.4), sharex=True)
order = ["aer-ideal", "aer-noisy-x0.5", "aer-noisy-x1", "aer-noisy-x2", "aer-noisy-x4"]
labels = ["ideal", "x0.5", "x1", "x2", "x4"]
for ax, metric, title in [(axes[0], "ar_mean", "Mean sample AR"), (axes[1], "ar_best", "Best of 128 samples AR")]:
    for n, col in [(10, "#1b6ca8"), (12, "#d95f02"), (14, "#7b3fa0")]:
        meds, los, his = [], [], []
        for be in order:
            v = df[(df.n == n) & (df.p == 2) & (df.backend == be)][metric].values
            meds.append(np.median(v)); lo, hi = ci(v); los.append(lo); his.append(hi)
        ax.plot(labels, meds, "-o", color=col, label=f"n={n}")
        ax.fill_between(labels, los, his, color=col, alpha=0.15)
        if metric == "ar_best":
            r = df[(df.n == n) & (df.backend == "random-sampling")][metric].median()
            ax.axhline(r, color=col, ls=":", lw=1)
    ax.set_title(title); ax.set_xlabel("noise scale"); ax.set_ylabel("approximation ratio")
axes[1].text(0.02, 0.04, "dotted = random sampling baseline", transform=axes[1].transAxes, fontsize=8, color="#555")
axes[0].legend(frameon=False)
fig.tight_layout(); fig.savefig("figures/fig2_ar_vs_noise.png"); plt.close(fig)

# ---- Fig 3: latency vs ratio by mode (latency_v3 @50Hz and stream) ----
lat = pd.read_csv("results/latency_v3.csv")
base = lat[lat.method == "greedy-only"].set_index(["inst", "rate"]).makespan
fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.6), sharey=True)
L = [0.0, 0.01, 0.1, 1.0, 10.0]
for ax, (title, getter) in zip(axes[:1], [("Single task (3.5 s), 50 Hz", None)]):
    for m, col, ls in [("quantum-sync", C["bad"], "-"), ("quantum-async", C["quantum"], "-"), ("quantum-rerank-async", C["classical"], "--")]:
        meds, los, his = [], [], []
        for l in L:
            g = lat[(lat.rate == 50) & (lat.method == m) & (lat.latency.round(3) == l)]
            r = g.makespan.values / base.loc[list(zip(g.inst, g.rate))].values
            meds.append(np.median(r)); lo, hi = ci(r); los.append(lo); his.append(hi)
        x = np.arange(len(L))
        ax.plot(x, meds, ls, marker="o", color=col, label=m); ax.fill_between(x, los, his, color=col, alpha=0.12)
    ax.set_xticks(np.arange(len(L))); ax.set_xticklabels(["0", "10ms", "0.1s", "1s", "10s"])
    ax.axhline(1, color="k", lw=0.8); ax.set_yscale("log"); ax.set_title(title)
    ax.set_xlabel("planner latency"); ax.set_ylabel("makespan / greedy-only (log)"); ax.legend(frameon=False, fontsize=8)
st = pd.read_csv("results/stream.csv")
sb = st[st.method == "greedy-only"].set_index("stream").total
ax = axes[1]
SL = [0.1, 1.0, 5.0, 10.0, 30.0, 60.0]
for m, col, ls in [("quantum-sync", C["bad"], "-"), ("quantum-async", C["quantum"], "-"), ("quantum-rerank-async", C["classical"], "--")]:
    meds, los, his = [], [], []
    for l in SL:
        g = st[(st.method == m) & (st.latency == l)]
        r = g.total.values / sb.loc[g.stream].values
        meds.append(np.median(r)); lo, hi = ci(r); los.append(lo); his.append(hi)
    x = np.arange(len(SL))
    ax.plot(x, meds, ls, marker="o", color=col, label=m); ax.fill_between(x, los, his, color=col, alpha=0.12)
ax.set_xticks(np.arange(len(SL))); ax.set_xticklabels(["0.1", "1", "5", "10", "30", "60"])
ax.axhline(1, color="k", lw=0.8); ax.set_yscale("log"); ax.set_title("Stream of 8 batches with lookahead, 50 Hz")
ax.set_xlabel("planner latency (s)")
fig.tight_layout(); fig.savefig("figures/fig3_latency_vs_ratio.png"); plt.close(fig)

# ---- Fig 4: planner quality (classical_rerank, n=10,12,14) ----
cr = pd.concat([pd.read_csv("results/classical_rerank.csv"), pd.read_csv("results/classical_rerank14.csv")])
methods = ["random-128", "boltzmann-matched", "QAOA-noisy-x1", "flip-neighbourhood(0.15)", "hamming<=2-ball", "QAOA-ideal", "classical-local-search(true cost)"]
names = ["random", "Boltzmann matched", "QAOA noise x1", "flip neighbourhood", "Hamming <=2 ball", "QAOA ideal", "local search (true)"]
cols = [C["random"], C["classical"], C["noise"], C["classical"], C["classical"], C["ideal"], C["classical"]]
fig, axes = plt.subplots(1, 3, figsize=(11, 3.4), sharey=True)
for ax, n in zip(axes, [10, 12, 14]):
    means, errs = [], []
    for m in methods:
        v = cr[(cr.n == n) & (cr.method == m)].gap.values
        means.append(v.mean()); errs.append(1.96 * v.std(ddof=1) / np.sqrt(len(v)))
    ax.bar(range(len(methods)), means, yerr=errs, color=cols, capsize=2)
    ax.set_xticks(range(len(methods))); ax.set_xticklabels(names, fontsize=7, rotation=40, ha="right")
    ax.set_title(f"n = {n}"); ax.set_ylim(1.0, 1.28); ax.axhline(1, color="k", lw=0.8)
axes[0].set_ylabel("true cost / optimum (mean, 95% CI)")
fig.tight_layout(); fig.savefig("figures/fig4_planner_quality.png"); plt.close(fig)
print("figures written:", sorted(os.listdir("figures")))

# ---- Fig 5: lookahead depth x latency heatmaps ----
la = pd.read_csv("results/lookahead.csv")
lbase = la[la["mode"] == "greedy-only"].set_index("stream").total
LL, DD = sorted(la[la["mode"] != "greedy-only"].latency.unique()), sorted(la[la["mode"] != "greedy-only"].lookahead.unique())
fig, axes = plt.subplots(1, 4, figsize=(13, 3.3), sharey=True)
for ax, (queue, mode) in zip(axes, [("parallel", "async"), ("parallel", "sync"), ("serial", "async"), ("serial", "sync")]):
    M = np.zeros((len(LL), len(DD)))
    for i, l in enumerate(LL):
        for j, d in enumerate(DD):
            g = la[(la.queue == queue) & (la["mode"] == mode) & (la.latency == l) & (la.lookahead == d)]
            M[i, j] = np.median(g.total.values / lbase.loc[g.stream].values)
    im = ax.imshow(np.log2(M), cmap="RdBu_r", vmin=-1.5, vmax=1.5, aspect="auto", origin="lower")
    for i in range(len(LL)):
        for j in range(len(DD)):
            ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=7.5, color="white" if abs(np.log2(M[i, j])) > 1.0 else "black")
    ax.set_xticks(range(len(DD))); ax.set_xticklabels(DD); ax.set_yticks(range(len(LL))); ax.set_yticklabels([f"{int(l)} s" for l in LL])
    ax.set_title(f"{queue} queue, {mode}", fontsize=9.5); ax.set_xlabel("lookahead (batches)")
axes[0].set_ylabel("planner latency")
fig.suptitle("Total time / greedy-only (blue < 1 = better, red > 1 = worse), batch duration about 3.5 s", fontsize=10)
fig.tight_layout(); fig.savefig("figures/fig5_lookahead.png"); plt.close(fig)
print("fig5 written")

# ---- Fig 6: serial vs parallel queue threshold (async, D=4) ----
th = pd.read_csv("results/lookahead_threshold.csv")
tbase = th[th["mode"] == "greedy-only"].set_index("stream").total
fig, ax = plt.subplots(figsize=(5.2, 3.5))
TL = sorted(th[th["mode"] != "greedy-only"].latency.unique())
for queue, col in [("parallel", C["quantum"]), ("serial", C["bad"])]:
    for mode, ls in [("async", "-"), ("sync", "--")]:
        v = [np.median(th[(th.queue == queue) & (th["mode"] == mode) & (th.latency == l) & (th.lookahead == 4)].total.values
                       / tbase.loc[th[(th.queue == queue) & (th["mode"] == mode) & (th.latency == l) & (th.lookahead == 4)].stream].values)
             for l in TL]
        ax.plot(range(len(TL)), v, ls, marker="o", color=col, label=f"{queue}, {mode}")
ax.axhline(1, color="k", lw=0.8); ax.set_yscale("log")
ax.set_yticks([0.9, 1, 1.5, 2, 3]); ax.set_yticklabels(["0.9", "1", "1.5", "2", "3"]); ax.minorticks_off()
ax.set_xticks(range(len(TL))); ax.set_xticklabels([f"{l:g}" for l in TL])
ax.set_xlabel("planner latency (s); batch duration about 3.5 s"); ax.set_ylabel("total time / greedy-only (log)")
ax.set_title("Lookahead 4: serial queue loses the benefit near L = batch duration", fontsize=8.5)
ax.legend(frameon=False, fontsize=8)
fig.tight_layout(); fig.savefig("figures/fig6_queue_threshold.png"); plt.close(fig)

# ---- Fig 7: five device snapshots (best-of-128 AR) and mitigation recovery ----
dm = pd.read_csv("results/device_multi.csv")
mt = pd.read_csv("results/mitigation.csv")
fig, axes = plt.subplots(1, 2, figsize=(10, 3.5))
devs = ["random", "FakeSherbrooke", "FakeBrisbane", "FakeOsaka", "FakeKyoto", "FakeCusco"]
w = 0.14
for i, d in enumerate(devs):
    meds = [dm[(dm.n == n) & (dm.backend == d)].ar_best.median() for n in [10, 12, 14]]
    axes[0].bar(np.arange(3) + (i - 2.5) * w, meds, w, label=d.replace("Fake", ""),
                color=C["random"] if d == "random" else None)
axes[0].set_xticks(range(3)); axes[0].set_xticklabels(["n=10", "n=12", "n=14"]); axes[0].set_ylim(0.9, 1.01)
axes[0].set_ylabel("median best-of-128 AR"); axes[0].set_title("Five device snapshots vs random", fontsize=9)
axes[0].legend(frameon=False, fontsize=7, ncol=2)
ms = ["raw", "readout-mit", "zne2", "zne3", "ideal"]
for i, n in enumerate([10, 12, 14]):
    means = [mt[(mt.n == n) & (mt.method == m)].ar.mean() for m in ms]
    axes[1].bar(np.arange(len(ms)) + (i - 1) * 0.27, means, 0.27, label=f"n={n}")
axes[1].set_xticks(range(len(ms))); axes[1].set_xticklabels(["raw", "readout", "ZNE{1,2}", "ZNE{1,2,3}", "ideal"], fontsize=8)
axes[1].set_ylim(0.77, 0.86); axes[1].set_ylabel("mean AR of expected energy")
axes[1].set_title("Mitigation (expected energy, not best-of-shots)", fontsize=9); axes[1].legend(frameon=False, fontsize=8)
fig.tight_layout(); fig.savefig("figures/fig7_devices_mitigation.png"); plt.close(fig)
print("fig6, fig7 written")
