"""Run the makespan planner's QAOA circuit on a real IBM device and save the samples, so that
experiments/render_frames.py can drive the simulated robots with a plan that came from hardware.

  submit : python experiments/hw_plan.py submit [seed=788] [budget_s=20] [backend=] [repeats=1]
  status : python experiments/hw_plan.py status
  collect: python experiments/hw_plan.py collect      (writes results/hw_plan.json)
  render : python experiments/render_frames.py --hw results/hw_plan.json --out figures/fig_frames_hw.png

Needs QISKIT_IBM_TOKEN in the environment (optional QISKIT_IBM_INSTANCE); nothing is stored in the repository.
The instance and tuned angles are rebuilt from the seed exactly as in the simulator study
(make_makespan_instance(10, seed), tune(inst, 2, seed=seed - 777)), 128 shots, objective B. Each job is about
2 QPU seconds; the ledger (results/hw_plan_ledger.json) enforces the budget, assuming 8 s per uncollected job.
The saved file holds the raw counts plus measured queue, execution and round-trip seconds.
"""
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from quantum_poc.ibm_backend import BudgetExceeded, Ledger, collect, get_service, pick_backend, submit
from quantum_poc.qaoa import make_makespan_instance, tune, qaoa_circuit

LEDGER = "results/hw_plan_ledger.json"
OUT = "results/hw_plan.json"
N, SHOTS = 10, 128
cmd = sys.argv[1] if len(sys.argv) > 1 else "status"


def seed_of(tag):
    return int(tag.split("-")[1][1:])


if cmd == "submit":
    seed = int(sys.argv[2]) if len(sys.argv) > 2 else 788
    budget = float(sys.argv[3]) if len(sys.argv) > 3 else 20.0
    name = sys.argv[4] if len(sys.argv) > 4 and sys.argv[4] else None
    repeats = int(sys.argv[5]) if len(sys.argv) > 5 else 1
    ledger = Ledger(LEDGER, budget)
    backend = pick_backend(get_service(), N, name)
    print("backend:", backend.name, "| budget", budget, "s | already charged", round(ledger.charged(), 1), "s")
    inst = make_makespan_instance(N, seed=seed)
    g, b, _ = tune(inst, 2, seed=seed - 777)
    qc = qaoa_circuit(inst, g, b)
    done = {j["tag"] for j in ledger.jobs}
    for r in range(repeats):
        tag = f"plan-s{seed}-r{r}"
        if tag in done:
            continue
        try:
            print("submitted", tag, submit(ledger, backend, qc, SHOTS, tag), flush=True)
        except BudgetExceeded as e:
            print("STOP:", e)
            break

elif cmd in ("status", "collect"):
    ledger = Ledger(LEDGER, 1e9)
    res = collect(ledger, get_service())
    n_done = sum(1 for j in ledger.jobs if j.get("status") == "DONE")
    print(f"{n_done}/{len(ledger.jobs)} jobs done; QPU seconds used: "
          f"{sum(j['quantum_seconds'] or 0 for j in ledger.jobs):.1f}")
    if cmd == "collect" and res:
        out = [dict(tag=j["tag"], seed=seed_of(j["tag"]), n=N, backend=j["backend"], shots=j["shots"],
                    counts=res[j["job_id"]][0], queue_s=j["queue_s"], exec_s=j["exec_s"], total_s=j["total_s"],
                    quantum_seconds=j["quantum_seconds"]) for j in ledger.jobs if j["job_id"] in res]
        with open(OUT, "w") as f:
            json.dump(out, f, indent=1)
        for o in out:
            print(f"{o['tag']}: round trip {o['total_s']:.1f} s (queue {o['queue_s']:.1f}, exec {o['exec_s']:.1f})")
        print("saved", OUT)
else:
    sys.exit(__doc__)
