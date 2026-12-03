"""Real-hardware timing and quality study on the IBM Open Plan, with a hard QPU-time budget.

  submit : python experiments/hw_timing.py submit [instances=5] [sizes=10,12,14] [budget_s=150] [backend=]
  status : python experiments/hw_timing.py status
  collect: python experiments/hw_timing.py collect      (writes results/hw_timing.csv + prints a summary)

Needs QISKIT_IBM_TOKEN in the environment. Circuits are the same objective-A, p = 2 QAOA circuits used in the
simulator studies (same instances and tuned angles), 128 shots each. The ledger (results/hw_ledger.json)
caps total QPU seconds; unknown usage is charged at a conservative 8 s per job until collected.
"""
import csv
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from quantum_poc.ibm_backend import BudgetExceeded, Ledger, collect, get_service, pick_backend, submit
from quantum_poc.qaoa import make_instance, tune, qaoa_circuit, score_counts
from quantum_poc.classical import random_sampling

LEDGER = "results/hw_ledger.json"
OUT = "results/hw_timing.csv"
SHOTS = 128
cmd = sys.argv[1] if len(sys.argv) > 1 else "status"

if cmd == "submit":
    n_inst = int(sys.argv[2]) if len(sys.argv) > 2 else 5
    sizes = [int(s) for s in sys.argv[3].split(",")] if len(sys.argv) > 3 else [10, 12, 14]
    budget = float(sys.argv[4]) if len(sys.argv) > 4 else 150.0
    name = sys.argv[5] if len(sys.argv) > 5 else None
    ledger = Ledger(LEDGER, budget)
    service = get_service()
    backend = pick_backend(service, max(sizes), name)
    print("backend:", backend.name, "| budget", budget, "s | already charged", round(ledger.charged(), 1), "s")
    done = {j["tag"] for j in ledger.jobs}
    for n in sizes:
        for k in range(n_inst):
            tag = f"n{n}-i{k}"
            if tag in done:
                continue
            inst = make_instance(n, seed=9000 + k)
            g, b, _ = tune(inst, 2, seed=k)
            try:
                jid = submit(ledger, backend, qaoa_circuit(inst, g, b), SHOTS, tag)
            except BudgetExceeded as e:
                print("STOP:", e)
                sys.exit(0)
            print("submitted", tag, jid, flush=True)

elif cmd in ("status", "collect"):
    ledger = Ledger(LEDGER, 1e9)
    service = get_service()
    res = collect(ledger, service)
    n_done = sum(1 for j in ledger.jobs if j.get("status") == "DONE")
    print(f"{n_done}/{len(ledger.jobs)} jobs done; QPU seconds used: "
          f"{sum(j['quantum_seconds'] or 0 for j in ledger.jobs):.1f}")
    if cmd == "collect" and res:
        rows = []
        for j in ledger.jobs:
            if j["job_id"] not in res:
                continue
            n, k = (int(x[1:]) for x in j["tag"].split("-"))
            inst = make_instance(n, seed=9000 + k)
            m = score_counts(inst, res[j["job_id"]][0])
            rows.append(dict(n=n, inst=k, backend=j["backend"], queue_s=j["queue_s"], exec_s=j["exec_s"],
                             total_s=j["total_s"], quantum_seconds=j["quantum_seconds"], depth=j["depth"],
                             two_q=j["two_qubit_gates"], ar_mean=m["ar_mean"], ar_best=m["ar_best"],
                             rand_best=random_sampling(inst, SHOTS, k)))
        os.makedirs("results", exist_ok=True)
        with open(OUT, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        for n in sorted({r["n"] for r in rows}):
            rs = [r for r in rows if r["n"] == n]
            med = lambda key: np.median([r[key] for r in rs if r[key] is not None])
            print(f"n={n}: {len(rs)} jobs | queue {med('queue_s'):.0f}s, exec {med('exec_s'):.1f}s | "
                  f"2q gates {med('two_q'):.0f} | AR_mean {med('ar_mean'):.3f} | best {med('ar_best'):.3f} "
                  f"vs random {med('rand_best'):.3f}")
        print("saved", OUT)
else:
    sys.exit(__doc__)
