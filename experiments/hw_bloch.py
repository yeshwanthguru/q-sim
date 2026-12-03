"""Single-qubit tomography of the hardware-study QAOA circuit on a real IBM device (for the Bloch-sphere figure).

  submit : python experiments/hw_bloch.py submit [shots=2048] [budget_s=30] [backend=]
  status : python experiments/hw_bloch.py status
  collect: python experiments/hw_bloch.py collect      (writes results/hw_bloch.json)
  plot   : python experiments/bloch_sphere.py --hw results/hw_bloch.json --out figures/fig9_bloch.png

Same circuit as results/hw_timing.csv instance n=10, inst 0 (make_instance(10, 9000), tune(inst, 2, seed=0)),
measured in the X, Y and Z bases: three jobs. Needs QISKIT_IBM_TOKEN in the environment. The ledger
(results/hw_bloch_ledger.json) enforces the QPU-time budget, assuming 8 s per uncollected job.
"""
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from quantum_poc.bloch import tomography_circuits
from quantum_poc.ibm_backend import BudgetExceeded, Ledger, collect, get_service, pick_backend, submit
from quantum_poc.qaoa import make_instance, tune, qaoa_circuit

LEDGER, OUT, N, SEED = "results/hw_bloch_ledger.json", "results/hw_bloch.json", 10, 9000
cmd = sys.argv[1] if len(sys.argv) > 1 else "status"

if cmd == "submit":
    shots = int(sys.argv[2]) if len(sys.argv) > 2 else 2048
    budget = float(sys.argv[3]) if len(sys.argv) > 3 else 30.0
    name = sys.argv[4] if len(sys.argv) > 4 and sys.argv[4] else None
    ledger = Ledger(LEDGER, budget)
    backend = pick_backend(get_service(), N, name)
    print("backend:", backend.name, "| budget", budget, "s | already charged", round(ledger.charged(), 1), "s")
    inst = make_instance(N, seed=SEED)
    g, b, _ = tune(inst, 2, seed=0)
    done = {j["tag"] for j in ledger.jobs}
    for basis, qc in zip("xyz", tomography_circuits(qaoa_circuit(inst, g, b))):
        tag = f"bloch-{basis}"
        if tag in done:
            continue
        try:
            print("submitted", tag, submit(ledger, backend, qc, shots, tag), flush=True)
        except BudgetExceeded as e:
            print("STOP:", e)
            break
elif cmd in ("status", "collect"):
    ledger = Ledger(LEDGER, 1e9)
    res = collect(ledger, get_service())
    n_done = sum(1 for j in ledger.jobs if j.get("status") == "DONE")
    print(f"{n_done}/{len(ledger.jobs)} jobs done; QPU seconds used: "
          f"{sum(j['quantum_seconds'] or 0 for j in ledger.jobs):.1f}")
    if cmd == "collect":
        if n_done < 3:
            sys.exit("need all three jobs (x, y, z) to be done before collecting")
        by_tag = {j["tag"]: j for j in ledger.jobs if j["job_id"] in res}
        out = dict(backend=by_tag["bloch-x"]["backend"], n=N, seed=SEED, shots=by_tag["bloch-x"]["shots"],
                   counts={a: res[by_tag[f"bloch-{a}"]["job_id"]][0] for a in "xyz"},
                   total_s={a: by_tag[f"bloch-{a}"]["total_s"] for a in "xyz"})
        json.dump(out, open(OUT, "w"), indent=1)
        print("saved", OUT)
else:
    sys.exit(__doc__)
