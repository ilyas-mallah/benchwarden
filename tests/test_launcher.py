"""The paid path with Modal replaced by a local stand in: refusals, ledger booking, caps, results."""
import io
import json
import tarfile
from pathlib import Path

import pytest

from benchwarden import bakeoff, launcher, ledger, modal_client, pricing

FIXTURE = Path(__file__).parent / "fixtures" / "sums"
RATES = {"gpu": {"H100": 3.95, "A100-80GB": 2.5}, "cpu_core": 0.05, "mem_gib": 0.01}


def paid(tmp_path, **kw):
    base = dict(gpus=["H100"], max_usd=1.0, go=True, budget_confirmed=True, workspace="ws", rates=dict(RATES),
                results=tmp_path / "results", ledger=tmp_path / "results" / "ledger.jsonl", quiet=True)
    return launcher.Options(**{**base, **kw})


@pytest.fixture
def fake_modal(monkeypatch):
    state = {"billing": [(5.0, 0.0, 50.0), (5.3, 0.0, 50.0)], "specs": [], "stopped": []}
    monkeypatch.setattr(modal_client, "workspace", lambda: "ws")
    monkeypatch.setattr(modal_client, "billing", lambda: state["billing"].pop(0) if len(state["billing"]) > 1
                        else state["billing"][0])
    monkeypatch.setattr(modal_client, "stop_apps", lambda prefix: state["stopped"].append(prefix) or [])

    def stream(spec_path, log_path, options, log):
        """Do what modal_side.py does, with the coordinator on this machine."""
        spec = json.loads(Path(spec_path).read_text(encoding="utf-8"))
        state["specs"].append(spec)
        payload = Path(spec["payload"]).read_bytes()
        for entry in spec["entries"]:
            out = Path(entry["out_dir"])
            out.mkdir(parents=True, exist_ok=True)
            if state.get("no_container"):  # what modal_side.py answers when no container ever started
                answer = {"result": None, "exit": None, "error": "NoCapacity('no container started within 300 s')",
                          "container_started": False, "client_wall_s": 300.0}
                (out / "answer.json").write_text(json.dumps(answer), encoding="utf-8")
                continue
            result = launcher.run_local(payload, entry["job"], out / "work", entry["job"]["deadline_s"])
            smi = state.get("smi", {}).get(entry["requested"], f"NVIDIA {entry['requested']} 80GB, 81559 MiB")
            answer = {"result": result, "exit": 0, "runtime_s": 3.0, "client_wall_s": 30.0, "nvidia_smi": smi,
                      "container_started": True}
            (out / "answer.json").write_text(json.dumps(answer), encoding="utf-8")
        Path(log_path).write_text("ok\n", encoding="utf-8")
        return 0, 31.0

    monkeypatch.setattr(launcher, "stream_modal", stream)
    return state


def test_dry_run_spends_nothing(tmp_path, fake_modal):
    o = paid(tmp_path, go=False)
    lines = []
    done = bakeoff.run(FIXTURE / "bench.py", o, log=lines.append, rounds=8, iters=2)
    assert done["run_dir"] is None and not fake_modal["specs"]
    assert any("Dry run" in line for line in lines)
    assert not (tmp_path / "results" / "ledger.jsonl").exists()


@pytest.mark.parametrize("change,needle", [
    ({"max_usd": None}, "--max-usd"),
    ({"budget_confirmed": False}, "--budget-confirmed"),
    ({"workspace": None}, "--workspace"),
    ({"workspace": "other"}, "active Modal profile"),
    ({"max_usd": 0.001}, "raise --max-usd"),
    ({"gpus": ["Z9"]}, "no rate known"),
])
def test_refusals_before_anything_starts(tmp_path, fake_modal, change, needle):
    with pytest.raises(launcher.Refusal, match=needle):
        bakeoff.run(FIXTURE / "bench.py", paid(tmp_path, **change), log=lambda *_: None, rounds=8)
    assert not fake_modal["specs"]


def test_card_guard(tmp_path, fake_modal):
    fake_modal["billing"] = [(5.0, 1.0, 5.0)]
    with pytest.raises(launcher.Refusal, match="billed"):
        bakeoff.run(FIXTURE / "bench.py", paid(tmp_path), log=lambda *_: None, rounds=8)


def test_paid_run_on_two_gpu_types_books_and_settles(tmp_path, fake_modal):
    o = paid(tmp_path, gpus=["H100", "A100-80GB"], max_usd=2.0)
    done = bakeoff.run(FIXTURE / "bench.py", o, log=lambda *_: None, rounds=8, iters=2)
    spec = fake_modal["specs"][0]
    assert [e["gpu"] for e in spec["entries"]] == ["H100!", "A100-80GB"]
    rate = sum(pricing.container_rate(RATES, g, 4, 32) for g in ("H100", "A100-80GB"))
    assert spec["entries"][0]["timeout_s"] == pricing.timeout_for(2.0, rate)
    assert all(e["job"]["deadline_s"] < e["timeout_s"] for e in spec["entries"])
    assert fake_modal["stopped"] == [spec["app_name"]]
    rows = ledger.read(o.ledger)
    assert [r["kind"] for r in rows] == ["reserve", "settle"]
    assert rows[1]["metered_delta"] == pytest.approx(0.3)
    assert 0 < rows[1]["spent"] <= 2.0
    assert "Across GPU types" in done["report"]
    assert (done["run_dir"] / "run.json").exists()


def test_a_start_that_never_got_a_container_settles_at_nothing(tmp_path, fake_modal):
    fake_modal["no_container"] = True
    o = paid(tmp_path, max_usd=2.0)
    lines = []
    bakeoff.run(FIXTURE / "bench.py", o, log=lines.append, rounds=8, iters=2)
    rows = ledger.read(o.ledger)
    settle = [r for r in rows if r["kind"] == "settle"][0]
    assert settle["spent"] == 0.0, "no container means no GPU time, so the cap must not be booked as spent"
    assert settle["note"].startswith("no container started")
    assert settle["gpu_seen"] is None
    assert ledger.totals(rows)["total"] == 0.0
    assert ledger.totals(rows)["open"] == 0


def test_settled_spend_frees_the_rest_of_the_cap(tmp_path, fake_modal):
    limits = {"per_caller": 1.5, "per_day": None, "total": None}
    bakeoff.run(FIXTURE / "bench.py", paid(tmp_path, limits=limits), log=lambda *_: None, rounds=8, iters=2)
    spent = ledger.totals(ledger.read(tmp_path / "results" / "ledger.jsonl"), "cli")["caller"]
    assert 0 < spent < 0.5
    fake_modal["billing"] = [(5.0, 0.0, 50.0), (5.1, 0.0, 50.0)]
    bakeoff.run(FIXTURE / "bench.py", paid(tmp_path, limits=limits), log=lambda *_: None, rounds=8, iters=2)
    with pytest.raises(ledger.OverBudget):
        ledger.reserve(tmp_path / "results" / "ledger.jsonl", "cli", 1.5, limits)


def test_split_cap_gives_equal_minutes():
    seconds, dollars = pricing.split_cap(3.0, [4.0, 2.0])
    assert seconds == 1800 and dollars == [2.0, 1.0]


def test_parse_live_rates():
    r = pricing.parse_rates({"gpu_hour_cost_h100": "3.95", "gpu_hour_cost_a100_80gb": "2.5", "cpu_hour_cost": 0.0473,
                             "memory_gib_hour_cost": 0.008})
    assert r["gpu"]["H100"] == 3.95 and r["gpu"]["A100-80GB"] == 2.5 and r["mem_gib"] == 0.008


def test_payload_holds_the_code_and_the_source():
    blob = launcher.build_payload(dirs={"src": FIXTURE}, files={"extra.txt": b"x"})
    names = tarfile.open(fileobj=io.BytesIO(blob), mode="r:gz").getnames()
    assert {"bw/coordinator.py", "bw/worker.py", "src/bench.py", "src/impls.py", "extra.txt"} <= set(names)


def test_an_upgraded_gpu_is_flagged(tmp_path, fake_modal):
    fake_modal["smi"] = {"H100": "NVIDIA H200, 143771 MiB, 620.70.06, 1980 MHz"}
    lines = []
    done = bakeoff.run(FIXTURE / "bench.py", paid(tmp_path), log=lines.append, rounds=8, iters=2)
    assert any("reported NVIDIA H200" in line for line in lines)
    assert "H100 (ran on NVIDIA H200)" in done["analyses"]
    assert done["summary"]["gpus"][0]["gpu_matches"] is False


def test_gpu_strings():
    assert launcher.modal_gpu("H100") == "H100!"
    assert launcher.modal_gpu("H100:8") == "H100!:8"
    assert launcher.modal_gpu("H100", allow_upgrade=True) == "H100"
    assert launcher.modal_gpu("B200") == "B200"
    assert launcher.gpu_matches("H100", "NVIDIA H100 80GB HBM3") is True
    assert launcher.gpu_matches("H100", "NVIDIA H200") is False
    assert launcher.gpu_matches("A100-80GB", "NVIDIA A100-SXM4-80GB") is True
    assert pricing.container_rate(RATES, "H100!:2", 0, 0) == 2 * 3.95
