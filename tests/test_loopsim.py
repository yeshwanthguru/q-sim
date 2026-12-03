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


def test_stream_deep_lookahead_parallel_pays_latency_once():
    from quantum_poc.loopsim import stream_total_time
    insts = [make_instance(8, seed=20 + k) for k in range(4)]
    pts = [i.pts for i in insts]
    xs = [int(np.argmin(i.C)) for i in insts]
    base = stream_total_time(pts, xs, 0.0, 4, "sync", 50)
    waited = stream_total_time(pts, xs, 2.0, 4, "sync", 50)
    assert abs((waited - base) - 2.0) < 0.1          # one up-front wait, everything else hidden


def test_stream_serial_queue_throttles_even_with_deep_lookahead():
    from quantum_poc.loopsim import stream_total_time
    insts = [make_instance(8, seed=30 + k) for k in range(4)]
    pts = [i.pts for i in insts]
    xs = [int(np.argmin(i.C)) for i in insts]
    t = stream_total_time(pts, xs, 10.0, 4, "sync", 50, serial_queue=True)
    assert t >= 40.0                                  # 4th plan is ready at 4*L = 40 s
    par = stream_total_time(pts, xs, 10.0, 4, "sync", 50, serial_queue=False)
    assert par < t


def test_stream_zero_latency_independent_of_lookahead():
    from quantum_poc.loopsim import stream_total_time
    insts = [make_instance(8, seed=40 + k) for k in range(3)]
    pts = [i.pts for i in insts]
    xs = [int(np.argmin(i.C)) for i in insts]
    a = stream_total_time(pts, xs, 0.0, 1, "async", 50)
    b = stream_total_time(pts, xs, 0.0, 3, "async", 50, serial_queue=True)
    assert abs(a - b) < 1e-9
