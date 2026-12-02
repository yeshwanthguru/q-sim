"""Holm-corrected tests for the latency study and the classical re-rank comparison.
Usage: python experiments/holm_corrections.py
"""
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon


def holm(ps):
    ps = np.asarray(ps, float)
    order = np.argsort(ps)
    out, prev = np.empty(len(ps)), 0.0
    for rank, i in enumerate(order):
        prev = max(prev, min(1.0, ps[i] * (len(ps) - rank)))
        out[i] = prev
    return out


def wil(d):
    d = np.asarray(d, float)
    if not np.any(d != 0):
        return 1.0
    try:
        return wilcoxon(d).pvalue
    except ValueError:
        return 1.0


# ---- latency study: each (rate, method, latency) vs greedy-only, family = all tests in the table ----
df = pd.read_csv("results/latency_v3.csv")
base = df[df.method == "greedy-only"].set_index(["inst", "rate"]).makespan
keys, ps, meds = [], [], []
d2 = df[df.method != "greedy-only"].copy()
# classical planners have a per-instance measured latency: group them by method and rate only
d2["latency"] = np.where(d2.method.str.startswith("quantum"), d2.latency, 0.0)
for (rate, method, lat), g in d2.groupby(["rate", "method", "latency"]):
    ratio = g.makespan.values / base.loc[list(zip(g.inst, g.rate))].values
    keys.append((rate, method, lat))
    ps.append(wil(ratio - 1.0))
    meds.append(np.median(ratio))
hp = holm(ps)
print(f"== latency study: ratio vs greedy-only, Holm over {len(ps)} tests (family-wise alpha 0.05) ==")
print("Rows that are significantly BETTER or WORSE than greedy after correction, at 50 Hz:")
for (rate, method, lat), m, p, h in sorted(zip(keys, meds, ps, hp)):
    if rate == 50 and (method.startswith("quantum") or "classical" in method):
        verdict = ("better" if m < 1 else "worse") if h < 0.05 else "n.s."
        print(f"{method:24s} lat={lat:7.3f}s ratio={m:6.3f} p={p:.4f} Holm p={h:.4f} {verdict}")
n_sig = sum(h < 0.05 for h in hp)
print(f"({n_sig} of {len(ps)} tests significant after Holm across all rates)")

# ---- classical re-rank: each method vs QAOA-noisy-x1, family = methods within each n ----
for fn in ["results/classical_rerank.csv", "results/classical_rerank14.csv"]:
    try:
        cr = pd.read_csv(fn)
    except FileNotFoundError:
        print(f"\n{fn}: not found yet")
        continue
    for n, g in cr.groupby("n"):
        ref = g[g.method == "QAOA-noisy-x1"].set_index("inst").gap
        names, pv, md = [], [], []
        for m, gm in g[g.method != "QAOA-noisy-x1"].groupby("method"):
            d = gm.set_index("inst").gap - ref.reindex(gm.inst).values
            names.append(m)
            pv.append(wil(d))
            md.append(d.mean())
        h = holm(pv)
        print(f"\n== {fn} n={n}: method vs noisy QAOA (mean gap difference; negative = method better), Holm ==")
        for m, d, p, hh in zip(names, md, pv, h):
            tag = ("method better" if d < 0 else "QAOA better") if hh < 0.05 else "n.s."
            print(f"{m:36s} diff {d:+.3f}  p={p:.4f}  Holm p={hh:.4f}  {tag}")
