import numpy as np
from quantum_poc.loopsim import run_episode
from quantum_poc.qaoa import make_instance


def _inst():
    inst = make_instance(8, seed=7)
    return inst, int(np.argmin(inst.C))


def test_sync_makespan_includes_stall():
    inst, x = _inst()
    a = run_episode(inst.pts, x, 0.0, "sync", 50)
    b = run_episode(inst.pts, x, 1.0, "sync", 50)
    assert abs((b["makespan"] - a["makespan"]) - 1.0) < 0.05 and b["stall"] == 1.0


def test_async_with_huge_latency_equals_greedy():
    inst, x = _inst()
    g = run_episode(inst.pts, None, 0.0, "none", 50)
    late = run_episode(inst.pts, x, 1e6, "async", 50)
    assert abs(g["makespan"] - late["makespan"]) < 0.03 and not late["plan_used"]


def test_rate_quantises_latency():
    inst, x = _inst()
    r10 = run_episode(inst.pts, x, 0.01, "sync", 10)   # 10 ms rounds up to one 100 ms tick
    r100 = run_episode(inst.pts, x, 0.01, "sync", 100)
    assert abs(r10["stall"] - 0.1) < 1e-9 and abs(r100["stall"] - 0.01) < 1e-9


def test_all_waypoints_visited_quickly():
    inst, x = _inst()
    assert run_episode(inst.pts, x, 0.0, "async", 100)["makespan"] < 30
