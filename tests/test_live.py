import time
import numpy as np
from quantum_poc.loopsim import run_episode, run_episode_live
from quantum_poc.qaoa import make_makespan_instance, best_by_true_cost


class _Planner:
    """Fake live planner: the plan 'arrives' after `delay` seconds of wall time."""
    def __init__(self, x, delay):
        self.x, self.delay = x, delay

    def start(self):
        self.t0 = time.time()

    def poll(self):
        return self.x if time.time() - self.t0 >= self.delay else None

    def wait(self):
        time.sleep(max(0.0, self.delay - (time.time() - self.t0)))
        return self.x


def _plan(inst):
    return int(np.argmin(inst.T))


def test_async_without_plan_matches_greedy_and_sync_stalls():
    inst = make_makespan_instance(8, seed=3)
    x = _plan(inst)
    base = run_episode(inst.pts, None, 0.0, "none", 50)["makespan"]
    never = run_episode_live(inst.pts, _Planner(x, 1e9), "async", 50, realtime=False)
    assert never["plan_used"] is False and abs(never["makespan"] - base) < 0.05
    sync = run_episode_live(inst.pts, _Planner(x, 0.3), "sync", 50, realtime=False)
    assert sync["plan_used"] and sync["stall"] >= 0.3
    assert sync["makespan"] >= sync["stall"]


def test_async_with_instant_plan_follows_it():
    inst = make_makespan_instance(8, seed=3)
    x = _plan(inst)
    r = run_episode_live(inst.pts, _Planner(x, 0.0), "async", 50, realtime=False)
    assert r["plan_used"] and r["switch_t"] == 0.0
