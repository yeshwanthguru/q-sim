"""Live closed-loop study: the PyBullet control loop calls a quantum backend DURING the episode and the
planner's real (wall-clock) latency decides when the plan arrives. Unlike the latency sweeps, nothing is injected
when --backend ibm is used: the call goes to a real IBM device and the robots wait or keep driving while it runs.

  offline dry run : python experiments/run_live.py --backend fake --latency 2.0 --instances 3
  on IBM hardware : python experiments/run_live.py --backend ibm --instances 10 --budget 60 [--device ibm_fez]

For each instance (makespan objective, n = 10, seed 777 + k, QAOA p = 2 with angles tuned offline on the exact
simulator, 128 shots, true-cost re-ranking of the samples) it runs three episodes at 50 Hz in real time:
  greedy : no plan (virtual clock, baseline makespan)
  async  : greedy fallback until the live plan arrives, then follow the plan
  sync   : robots wait for the live plan (blocking call), then follow it
Every async and sync episode makes its own backend call (2 jobs per instance, about 2 QPU seconds each).
Outputs: results/live_<backend>.csv (one row per episode) and results/live_<backend>_plans.json (counts and
timings per call, in the format render_frames.py --hw reads). Credentials: QISKIT_IBM_TOKEN (+ optional
QISKIT_IBM_INSTANCE) from the environment only. The ledger (results/live_ledger.json) enforces --budget.
"""
import argparse
import csv
import json
import os
import sys
import threading
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from quantum_poc import AerNoisyBackend, LatencyInjector
from quantum_poc.loopsim import run_episode, run_episode_live
from quantum_poc.qaoa import make_makespan_instance, tune, qaoa_circuit, best_by_true_cost

N, SHOTS, RATE = 10, 128, 50


class LivePlanner:
    """Runs backend.run() in a background thread so the control loop keeps ticking while the call is pending."""

    def __init__(self, backend, circuit, inst, shots, seed):
        self.backend, self.circuit, self.inst, self.shots, self.seed = backend, circuit, inst, shots, seed
        self._done, self.result, self.error, self.x, self.latency_s = threading.Event(), None, None, None, None

    def start(self):
        self._t0 = time.time()
        threading.Thread(target=self._work, daemon=True).start()

    def _work(self):
        print(f"    [{time.strftime('%H:%M:%S')}] call submitted to {self.backend.name}", flush=True)
        try:
            self.result = self.backend.run(self.circuit, self.shots, self.seed)
            self.x = best_by_true_cost(self.inst, self.result.counts)
        except Exception as e:           # a failed call must not hang the loop; it just means no plan
            self.error = repr(e)
            self.x = None
        self.latency_s = time.time() - self._t0
        tm = (self.result.timing if self.result else {}) or {}
        print(f"    [{time.strftime('%H:%M:%S')}] call returned after {self.latency_s:.1f} s "
              f"(queue {tm.get('queue_s', float('nan')):.1f} s, exec {tm.get('exec_s', float('nan')):.1f} s)"
              + (f" ERROR {self.error}" if self.error else ""), flush=True)
        self._done.set()

    def poll(self):
        return self.x if self._done.is_set() else None

    def wait(self):
        self._done.wait()
        return self.x if self.x is not None else 0     # sync with a failed call: any plan; flagged by `error`


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", choices=["fake", "ibm"], default="fake")
    ap.add_argument("--instances", type=int, default=10)
    ap.add_argument("--latency", type=float, default=2.0, help="fake backend only: seconds slept per call")
    ap.add_argument("--budget", type=float, default=60.0, help="ibm only: QPU-second cap")
    ap.add_argument("--device", default=None, help="ibm only: backend name (default: least busy)")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    tag = a.backend
    out = a.out or f"results/live_{tag}.csv"
    plans_out = out.replace(".csv", "_plans.json")
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)

    if a.backend == "ibm":
        from quantum_poc.ibm_backend import IBMLiveBackend, Ledger, get_service, pick_backend
        service = get_service()
        dev = pick_backend(service, N, a.device)
        ledger = Ledger("results/live_ledger.json", a.budget)
        backend = IBMLiveBackend(ledger, service, dev, tag_prefix="live")
        print("device:", dev.name, "| budget", a.budget, "s | already charged", round(ledger.charged(), 1), "s")
    else:
        backend = LatencyInjector(AerNoisyBackend(1.0), latency_s=a.latency, real_sleep=True)
        print("fake backend: noisy simulator +", a.latency, "s slept per call")

    rows, plans = [], []
    for k in range(a.instances):
        seed = 777 + k
        inst = make_makespan_instance(N, seed=seed)
        g, b, _ = tune(inst, 2, seed=k)
        qc = qaoa_circuit(inst, g, b)
        base = run_episode(inst.pts, None, 0.0, "none", RATE)["makespan"]
        rows.append(dict(seed=seed, mode="greedy", makespan=base, ratio=1.0, plan_used=False, latency_s="",
                         switch_t="", stall=0.0, error="", queue_s="", exec_s="", qpu_s=""))
        for mode in ("async", "sync"):
            pl = LivePlanner(backend, qc, inst, SHOTS, k)
            try:
                r = run_episode_live(inst.pts, pl, mode, RATE)
            except Exception as e:                 # e.g. BudgetExceeded raised inside the thread is stored in pl.error
                print("episode failed:", repr(e))
                break
            pl._done.wait()   # an async episode can end before the call returns; wait so latency is recorded and calls never overlap
            tm = (pl.result.timing if pl.result else {}) or {}
            rows.append(dict(seed=seed, mode=mode, makespan=round(r["makespan"], 3), ratio=round(r["makespan"] / base, 4),
                             plan_used=r["plan_used"], latency_s=round(pl.latency_s, 2) if pl.latency_s else "",
                             switch_t="" if r["switch_t"] is None else round(r["switch_t"], 2),
                             stall=round(r["stall"], 2), error=pl.error or "", queue_s=tm.get("queue_s", ""),
                             exec_s=tm.get("exec_s", ""), qpu_s=tm.get("quantum_seconds", "")))
            if pl.result:
                plans.append(dict(tag=f"live-s{seed}-{mode}", seed=seed, n=N, backend=pl.result.backend, shots=SHOTS,
                                  counts=pl.result.counts, total_s=pl.latency_s, mode=mode, **{
                                      k2: tm.get(k2) for k2 in ("queue_s", "exec_s", "quantum_seconds")}))
            print(f"seed {seed} {mode:5s} makespan {r['makespan']:.2f}s (greedy {base:.2f}s, ratio {r['makespan'] / base:.2f}) "
                  f"plan_used={r['plan_used']} call {pl.latency_s if pl.latency_s else float('nan'):.1f}s", flush=True)
            if pl.error:
                print("  call error:", pl.error)
                if "BudgetExceeded" in pl.error:
                    break
        else:
            continue
        break
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    with open(plans_out, "w") as f:
        json.dump(plans, f, indent=1)
    print("saved", out, "and", plans_out)


if __name__ == "__main__":
    main()
