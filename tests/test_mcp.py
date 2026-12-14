import asyncio
import time
from pathlib import Path

import pytest

from benchwarden import launcher, ledger, mcp_server, pricing

FIXTURE = Path(__file__).parent / "fixtures" / "sums"


@pytest.fixture
def service(tmp_path, monkeypatch):
    monkeypatch.setattr(pricing, "live", lambda: pricing.FALLBACK)
    limits = {"per_caller": 3.0, "per_day": None, "total": None}
    return mcp_server.Service("e6", limits, 2.0, "ws", True, tmp_path / "results")


def wait(service, job_id):
    for _ in range(200):
        if service.jobs[job_id]["state"] != "running":
            return service.jobs[job_id]
        time.sleep(0.05)
    raise AssertionError("job did not finish")


def test_plan_and_budget_spend_nothing(service):
    out = service.plan_job("H100", 1.0)
    assert "H100" in out["plan"] and out["budget"]["left"]["per_caller"] == 3.0


def test_per_job_limit_is_a_refusal(service):
    fn = mcp_server.guarded(service.run_gpu_job)
    assert "per job limit" in fn(str(FIXTURE), "echo hi", "H100", 5.0)["refused"]


def test_caller_is_fixed_and_the_ledger_refusal_reaches_the_job(service, monkeypatch):
    ledger.reserve(service.ledger, "e6", 2.5, service.limits)
    monkeypatch.setattr(launcher, "preflight", lambda *a, **k: (0.0, 0.0, 0.0))
    started = service.run_gpu_job(str(FIXTURE), "echo hi", "H100", 1.0)
    job = wait(service, started["job_id"])
    assert job["state"] == "refused" and "caller e6" in job["error"]
    assert service.budget_status()["committed"]["caller"] == 2.5


def test_bad_bench_is_refused_before_booking(service, tmp_path):
    bad = tmp_path / "bench.py"
    bad.write_text("SHAPES = [1]\n", encoding="utf-8")
    assert "refused" in mcp_server.guarded(service.run_bakeoff)(str(bad))


def test_server_lists_the_tools(service):
    pytest.importorskip("mcp")
    server = mcp_server.build_server(service)
    tools = asyncio.run(server.list_tools())
    names = {t.name for t in tools}
    assert names == set(mcp_server.TOOLS)
    run = next(t for t in tools if t.name == "run_gpu_job")
    schema = getattr(run, "input_schema", None) or run.inputSchema
    assert {"src_dir", "command", "gpu", "max_usd"} <= set(schema["properties"])
