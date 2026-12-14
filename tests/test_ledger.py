import json
import multiprocessing

import pytest

from benchwarden import ledger

LIMITS = {"per_caller": None, "per_day": None, "total": None}


def test_reserve_and_settle_count_the_cap_while_open(tmp_path):
    path = tmp_path / "l.jsonl"
    job = ledger.reserve(path, "a", 2.0, LIMITS)
    assert ledger.totals(ledger.read(path), "a")["caller"] == 2.0
    ledger.settle(path, job, 0.4, metered_delta=0.5)
    t = ledger.totals(ledger.read(path), "a", ledger.today())
    assert t["caller"] == 0.4 and t["day"] == 0.4 and t["open"] == 0


@pytest.mark.parametrize("key,caller", [("per_caller", "a"), ("per_day", "b"), ("total", "b")])
def test_each_limit_refuses(tmp_path, key, caller):
    path = tmp_path / "l.jsonl"
    ledger.reserve(path, "a", 2.0, LIMITS)
    with pytest.raises(ledger.OverBudget):
        ledger.reserve(path, caller, 1.5, {**LIMITS, key: 3.0})
    ledger.reserve(path, caller, 1.0, {**LIMITS, key: 3.0})


def test_older_rows_count_as_settled_runs(tmp_path):
    path = tmp_path / "l.jsonl"
    path.write_text(json.dumps({"run": "20261201-214053-layer-h100", "stage": "layer", "cap": 5.0, "spent": 0.46}) + "\n",
                    encoding="utf-8")
    t = ledger.totals(ledger.read(path), "legacy", "2026-12-01")
    assert t["caller"] == 0.46 and t["day"] == 0.46
    assert "| legacy | 1 | 0 | 0.46 |" in ledger.table(ledger.read(path))


def grab(args):
    path, name = args
    try:
        ledger.reserve(path, name, 1.0, {"per_caller": None, "per_day": None, "total": 3.0})
        return True
    except ledger.OverBudget:
        return False


def test_concurrent_callers_cannot_pass_the_total(tmp_path):
    path = tmp_path / "l.jsonl"
    with multiprocessing.get_context("spawn").Pool(8) as pool:
        won = pool.map(grab, [(path, f"c{i}") for i in range(16)])
    assert sum(won) == 3
    assert ledger.totals(ledger.read(path))["total"] == 3.0


def test_stale_lock_is_broken(tmp_path):
    path = tmp_path / "l.jsonl"
    lock = tmp_path / "l.jsonl.lock"
    lock.write_text("1")
    import os
    import time
    old = time.time() - ledger.STALE_LOCK_S - 5
    os.utime(lock, (old, old))
    ledger.reserve(path, "a", 1.0, LIMITS)
    assert not lock.exists()


def test_a_pool_counts_its_own_total_only(tmp_path):
    path = tmp_path / "l.jsonl"
    ledger.reserve(path, "a", 8.0, LIMITS, pool="competition")
    ledger.reserve(path, "a", 8.0, {**LIMITS, "total": 10.0}, pool="starter")
    with pytest.raises(ledger.OverBudget, match="competition credit"):
        ledger.reserve(path, "a", 3.0, {**LIMITS, "total": 10.0}, pool="competition")
    assert ledger.totals(ledger.read(path), pool="starter")["total"] == 8.0
    assert ledger.totals(ledger.read(path))["total"] == 16.0


def test_several_bookings_pass_together_or_not_at_all(tmp_path):
    path = tmp_path / "l.jsonl"
    ids = ledger.reserve_all(path, "a", [(1.0, "x"), (2.0, "y")], {**LIMITS, "total": 3.0})
    assert len(ids) == 2 and ledger.totals(ledger.read(path))["total"] == 3.0
    with pytest.raises(ledger.OverBudget):
        ledger.reserve_all(path, "b", [(0.5, "x"), (0.5, "y")], {**LIMITS, "total": 3.0})
    assert len(ledger.read(path)) == 2


def test_runs_merge_the_reservation_and_the_settle_fields(tmp_path):
    path = tmp_path / "l.jsonl"
    job = ledger.reserve(path, "a", 2.0, LIMITS, label="layer", pool="starter")
    assert ledger.runs(ledger.read(path))[0]["spent"] is None
    ledger.settle(path, job, 0.4, 0.5, "ok", run="20261201-214053-layer-h100", stage="layer", gpu="H100")
    run = ledger.runs(ledger.read(path))[0]
    assert run["run"] == "20261201-214053-layer-h100" and run["spent"] == 0.4 and run["pool"] == "starter"
    assert run["caller"] == "a" and run["metered_delta"] == 0.5 and "kind" not in run


def test_older_rows_keep_every_field_for_the_report(tmp_path):
    path = tmp_path / "l.jsonl"
    path.write_text(json.dumps({"run": "20261201-214053-layer-h100", "stage": "layer", "pool": "competition", "cap": 5.0,
                                "spent": 0.46, "head": "abc", "left_behind": []}) + "\n", encoding="utf-8")
    run = ledger.runs(ledger.read(path))[0]
    assert run["head"] == "abc" and run["pool"] == "competition" and run["caller"] == "legacy"
    assert ledger.totals(ledger.read(path), pool="competition")["total"] == 0.46
