import pytest
from quantum_poc.ibm_backend import BudgetExceeded, Ledger, parse_metrics


def test_budget_guard_blocks_after_limit(tmp_path):
    led = Ledger(str(tmp_path / "l.json"), budget_s=20, assume_s=8)
    led.add(job_id="a")
    led.add(job_id="b")            # 16 s charged
    with pytest.raises(BudgetExceeded):
        led.add(job_id="c")        # 16 + 8 > 20


def test_real_usage_replaces_assumed_charge(tmp_path):
    led = Ledger(str(tmp_path / "l.json"), budget_s=20, assume_s=8)
    led.add(job_id="a")
    led.jobs[0]["quantum_seconds"] = 2.0
    assert led.charged() == 2.0
    led.add(job_id="b"); led.add(job_id="c")   # 2 + 8 + 8 = 18 <= 20 after checks


def test_ledger_persists(tmp_path):
    p = str(tmp_path / "l.json")
    Ledger(p, 100).add(job_id="a")
    assert len(Ledger(p, 100).jobs) == 1


def test_parse_metrics():
    m = {"timestamps": {"created": "2026-12-03T10:00:00Z", "running": "2026-12-03T10:10:00Z",
                        "finished": "2026-12-03T10:10:04Z"}, "usage": {"qpu_charge_time_seconds": 3}}
    r = parse_metrics(m)
    assert r["queue_s"] == 600 and r["exec_s"] == 4 and r["total_s"] == 604 and r["quantum_seconds"] == 3
    assert parse_metrics({"usage": {"quantum_seconds": 5}})["quantum_seconds"] == 5
    assert parse_metrics(None)["queue_s"] is None
