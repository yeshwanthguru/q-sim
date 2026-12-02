"""Median + 95% bootstrap CI per (n, p, backend) from a qaoa_sweep CSV, plus paired
Wilcoxon of each QAOA backend's best-of-shots vs random sampling (Holm-corrected within each n).
Usage: python experiments/summarize_sweep.py results/qaoa_sweep30.csv
"""
import sys
from collections import defaultdict

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

df = pd.read_csv(sys.argv[1])
rng = np.random.default_rng(0)


def ci(v):
    v = np.asarray(v, float)
    v = v[~np.isnan(v)]
    if len(v) == 0:
        return float("nan"), float("nan"), float("nan")
    b = [np.median(rng.choice(v, len(v))) for _ in range(1000)]
    return np.median(v), *np.percentile(b, [2.5, 97.5])


print(f"{'n':>3} {'p':>2} {'backend':16s} {'AR_mean [95% CI]':>24} {'AR_best [95% CI]':>24} {'P(opt)':>7}")
for (n, p, be), g in df.groupby(["n", "p", "backend"]):
    m = ci(g.ar_mean)
    bst = ci(g.ar_best)
    po = np.nanmedian(g.p_opt) if g.p_opt.notna().any() else float("nan")
    print(f"{n:>3} {p:>2} {be:16s} {m[0]:7.3f} [{m[1]:.3f},{m[2]:.3f}]   {bst[0]:7.3f} [{bst[1]:.3f},{bst[2]:.3f}]   {po:7.3f}")

print("\n== best-of-128: QAOA backend vs random sampling (paired Wilcoxon, Holm-corrected per n) ==")
for n, gn in df.groupby("n"):
    rnd = gn[gn.backend == "random-sampling"].set_index("inst").ar_best
    tests = []
    for (p, be), g in gn[gn.p > 0].groupby(["p", "backend"]):
        d = g.set_index("inst").ar_best - rnd.reindex(g.inst).values
        try:
            pv = wilcoxon(d).pvalue if np.any(d != 0) else 1.0
        except ValueError:
            pv = 1.0
        tests.append((p, be, d.median(), pv))
    order = np.argsort([t[3] for t in tests])
    holm, prev = {}, 0.0
    for rank, i in enumerate(order):
        prev = max(prev, min(1.0, tests[i][3] * (len(tests) - rank)))
        holm[i] = prev
    for i, (p, be, md, pv) in enumerate(tests):
        flag = "better" if (md > 0 and holm[i] < 0.05) else ("worse" if (md < 0 and holm[i] < 0.05) else "n.s.")
        print(f"n={n:>2} p={p} {be:16s} median diff {md:+.3f}  p={pv:.3f}  Holm p={holm[i]:.3f}  {flag}")
