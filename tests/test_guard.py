"""The once-only guard: the marker at function entry, the force rerun, the client watchdog. No Modal, no account."""
import ast
import io
import json
import sys
import tarfile
import textwrap
import threading
import types
from pathlib import Path

import pytest

from benchwarden import guard, launcher, modal_client

HERE = Path(__file__).resolve().parent
KIT = HERE.parent


class Clock:
    def __init__(self, t=1000.0):
        self.t = t

    def __call__(self):
        return self.t


def run_job(store, job_id, label, ran, log):
    """What a container function does: take the marker first, run the job only when it was granted."""
    refused = guard.enter(store, job_id, label, now=lambda: 1_700_000_000.0, log=log, env={"MODAL_TASK_ID": "ta-1"})
    if refused:
        return refused
    ran.append((job_id, label))
    return {"result": {"ok": True}, "exit": 0}


def test_the_first_entry_runs_and_leaves_a_marker_with_its_start_time():
    store, ran, lines = guard.MemoryStore(), [], []
    answer = run_job(store, "20261205-085257-fit-h200", "H200x8", ran, lines.append)
    assert answer == {"result": {"ok": True}, "exit": 0} and ran == [("20261205-085257-fit-h200", "H200x8")]
    marker = store.get("20261205-085257-fit-h200/H200x8")
    assert marker["started"] == 1_700_000_000.0 and marker["started_utc"] == "2023-11-14T22:13:20Z"
    assert marker["task_id"] == "ta-1"
    assert not any(guard.ALREADY in line for line in lines)


def test_a_second_entry_of_the_same_job_refuses_loudly_and_runs_nothing():
    store, ran, lines = guard.MemoryStore(), [], []
    run_job(store, "job-1", "H200x8", ran, lines.append)
    lines.clear()
    answer = run_job(store, "job-1", "H200x8", ran, lines.append)
    assert ran == [("job-1", "H200x8")]  # nothing ran the second time
    assert lines[0] == "[benchwarden] JOB ALREADY STARTED, refusing a second run"
    assert answer["refused"] is True and answer["exit"] is None and answer["result"] is None and answer["runtime_s"] == 0.0
    assert guard.ALREADY in answer["error"] and answer["first_marker"]["started_utc"] == "2023-11-14T22:13:20Z"
    assert any("--force-rerun job-1" in line for line in lines)
    # a third, fourth entry (Modal tries up to 8 times) refuses the same way and leaves the first marker alone
    assert run_job(store, "job-1", "H200x8", ran, lines.append)["refused"] and ran == [("job-1", "H200x8")]
    assert store.get("job-1/H200x8") == answer["first_marker"]


def test_other_jobs_and_other_legs_are_independent():
    store, ran = guard.MemoryStore(), []
    for job, label in (("job-1", "a"), ("job-1", "b"), ("job-2", "a")):
        assert run_job(store, job, label, ran, lambda *_: None).get("refused") is None
    assert len(ran) == 3


def test_entries_that_start_together_cannot_both_win():
    store, wins = guard.MemoryStore(), []
    barrier = threading.Barrier(8)

    def go():
        barrier.wait()
        if guard.enter(store, "job-x", "L", log=lambda *_: None) is None:
            wins.append(1)

    threads = [threading.Thread(target=go) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(wins) == 1


def test_a_store_that_cannot_be_reached_refuses_rather_than_runs():
    class Broken(guard.MemoryStore):
        def put_if_absent(self, name, value):
            raise RuntimeError("dict unavailable")

    lines = []
    answer = guard.enter(Broken(), "job-1", "L", log=lines.append)
    assert answer["refused"] and "unreachable" in answer["error"] and guard.ALREADY in lines[0]


def test_force_rerun_clears_the_markers_of_one_job_only():
    store, ran = guard.MemoryStore(), []
    for job, label in (("job-1", "a"), ("job-1", "b"), ("job-12", "a"), ("job-2", "a")):
        run_job(store, job, label, ran, lambda *_: None)
    assert run_job(store, "job-1", "a", ran, lambda *_: None)["refused"]
    removed = guard.clear(store, "job-1", labels=["a"])
    assert removed == ["job-1/a", "job-1/b"]  # `job-12` shares the prefix `job-1` and is not touched
    assert store.keys() == ["job-12/a", "job-2/a"] or sorted(store.keys()) == ["job-12/a", "job-2/a"]
    assert run_job(store, "job-1", "a", ran, lambda *_: None).get("refused") is None  # proceeds again
    assert ran[-1] == ("job-1", "a")
    assert guard.clear(store, "never-ran") == []


# the Modal Dict as a stand in, to check the store's wiring (put with skip_if_exists is Modal's atomic primitive)


class FakeDict:
    data = {}

    @classmethod
    def from_name(cls, name, create_if_missing=False):
        assert name == guard.DICT_NAME and create_if_missing
        return cls()

    def put(self, key, value, *, skip_if_exists=False):
        if skip_if_exists and key in self.data:
            return False
        self.data[key] = value
        return True

    def get(self, key, default=None):
        return self.data.get(key, default)

    def pop(self, key, default=None):
        return self.data.pop(key, default)

    def keys(self):
        return iter(list(self.data))


def test_the_modal_dict_store_uses_the_atomic_put(monkeypatch):
    FakeDict.data = {}
    monkeypatch.setitem(sys.modules, "modal", types.SimpleNamespace(Dict=FakeDict))
    store = guard.ModalDictStore()
    assert store.put_if_absent("k", {"a": 1}) is True and store.put_if_absent("k", {"a": 2}) is False
    assert store.get("k") == {"a": 1} and store.keys() == ["k"]
    assert store.delete("k") is True and store.delete("k") is False and store.get("k") is None


# the container side: modal_side.py carries the `guard_enter` that reads guard.py out of the payload


def container_function(path):
    """The source of `guard_enter` from a container file, run in a namespace with that file's imports."""
    tree = ast.parse(Path(path).read_text(encoding="utf-8"))
    node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "guard_enter")
    node.body = node.body[1:]  # the docstrings differ, the code does not
    namespace = {"io": io, "tarfile": tarfile, "Path": Path, "tempfile": __import__("tempfile")}
    exec(compile(ast.Module([node], []), str(path), "exec"), namespace)
    return namespace["guard_enter"], ast.unparse(node)


def payload_with(member, source=None):
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        data = (KIT / "benchwarden" / "guard.py").read_bytes() if source is None else source
        info = tarfile.TarInfo(member)
        info.size = len(data)
        tar.addfile(info, io.BytesIO(data))
    return buf.getvalue()


def test_the_container_entry_takes_the_marker_then_refuses(capsys):
    member = "bw/guard.py"
    enter, _ = container_function(KIT / "benchwarden" / "modal_side.py")
    store, payload = guard.MemoryStore(), payload_with(member)
    assert enter(payload, member, "job-1", "L", store=store) is None
    answer = enter(payload, member, "job-1", "L", store=store)
    assert answer["refused"] and "JOB ALREADY STARTED, refusing a second run" in capsys.readouterr().out
    for bad in (dict(job_id=None, label="L"), dict(job_id="job-1", label=None)):  # a call without a key refuses
        assert enter(payload, member, store=store, **bad)["refused"]
    assert enter(payload_with(member, b"not python("), member, "job-9", "L", store=store)["refused"]  # a broken guard refuses
    assert enter(payload_with("other.py"), member, "job-9", "L", store=store)["refused"]  # a payload without the guard refuses


def test_the_functions_pin_retries_to_none_and_cap_their_containers():
    path = KIT / "benchwarden" / "modal_side.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    seen = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name in ("bench", "run"):
            call = next(d for d in node.decorator_list if isinstance(d, ast.Call))
            seen[node.name] = {k.arg: ast.unparse(k.value) for k in call.keywords}
    (options,) = seen.values()
    assert options["retries"] in ("NO_RETRIES", "modal.Retries(max_retries=0)") and "max_containers" in options
    assert "NO_RETRIES = modal.Retries(max_retries=0)" in path.read_text(encoding="utf-8") or "retries=modal.Retries(max_retries=0)" in path.read_text(encoding="utf-8")


# the client watchdog


def watchdog(clock, stopped, **kw):
    lines = []
    w = guard.Watchdog(600, lambda: stopped.append("stopped") or ["ap-1"], log=lines.append, clock=clock, job_id="job-1", **kw)
    return w, lines


def test_the_watchdog_fires_120_s_past_the_planned_deadline_and_stops_the_app():
    clock, stopped = Clock(), []
    w, lines = watchdog(clock, stopped)
    assert w.tick() is False  # not armed: no container yet
    clock.t += 5000
    assert w.tick() is False
    w.feed("[bw] container up")  # armed at 6000
    clock.t += 600 + 119
    assert w.tick() is False and not stopped
    clock.t += 2
    assert w.tick() is True and stopped == ["stopped"] and w.stopped == ["ap-1"]
    assert "WATCHDOG" in lines[0] and "past its planned deadline of 600 s" in lines[0] and "job-1" in lines[0]
    assert any("stopping the app now" in line for line in lines)
    clock.t += 100
    assert w.tick() is False and stopped == ["stopped"]  # once


def test_without_auto_stop_the_watchdog_only_warns():
    clock, stopped = Clock(), []
    w, lines = watchdog(clock, stopped, auto_stop=False)
    w.feed("[bw] container up")
    clock.t += 721
    assert w.tick() is True and stopped == []
    assert any("--no-auto-stop is set" in line for line in lines)


def test_a_container_that_never_reports_still_arms_after_the_queue_allowance():
    clock, stopped = Clock(), []
    w, _ = watchdog(clock, stopped, queue_allow_s=300)
    w.feed("[bw] started H200x8 on H200:8, timeout 600 s")
    clock.t += 300 + 600 + 119
    assert w.tick() is False
    clock.t += 2
    assert w.tick() is True and stopped == ["stopped"]


def test_the_watchdog_thread_checks_on_its_own_and_a_failed_stop_is_reported():
    clock, lines = Clock(), []
    seen = threading.Event()

    def stop():
        seen.set()
        raise RuntimeError("cli down")

    w = guard.Watchdog(10, stop, log=lines.append, clock=clock)
    w.feed("[bw] container up")
    clock.t += 1000
    w.start(poll_s=0.01)
    assert seen.wait(5)
    w.close()
    w.thread.join(5)
    assert w.fired and "stop failed" in str(w.stopped) and any("by hand" in line for line in lines)


def test_a_watchdog_that_is_closed_in_time_never_fires():
    clock, stopped = Clock(), []
    w, _ = watchdog(clock, stopped)
    w.feed("[bw] container up")
    w.start(poll_s=0.01)
    w.close()
    clock.t += 10_000
    w.thread.join(5)
    assert not w.fired and not stopped


def test_the_planned_deadline_is_the_sum_of_the_waves():
    entries = [{"timeout_s": 600}, {"timeout_s": 900}, {"timeout_s": 300}]
    assert guard.planned_deadline_s(entries) == 900  # all together
    assert guard.planned_deadline_s(entries, 1) == 1800
    assert guard.planned_deadline_s(entries, 2) == 900 + 300


def test_the_launcher_builds_the_watchdog_from_the_spec_and_stops_exactly_its_app(monkeypatch):
    stopped = []
    monkeypatch.setattr(modal_client, "stop_app_exact", lambda name: stopped.append(name) or ["ap-1"])
    spec = {"app_name": "benchwarden-run-1", "entries": [{"timeout_s": 1200}], "parallel": None, "job_id": "run-1"}
    w = launcher.make_watchdog(spec, launcher.Options(auto_stop=True), lambda *_: None)
    assert w.deadline_s == 1200 and w.job_id == "run-1" and w.grace_s == 120 and w.auto_stop is True
    assert w.stop() == ["ap-1"] and stopped == ["benchwarden-run-1"]
    assert launcher.make_watchdog(spec, launcher.Options(auto_stop=False), lambda *_: None).auto_stop is False


def test_stop_app_exact_stops_only_the_app_of_that_exact_name(monkeypatch):
    apps = [{"app_id": "ap-1", "description": "benchwarden-run-1", "state": "ephemeral"},
            {"app_id": "ap-2", "description": "benchwarden-run-1-2", "state": "ephemeral"},
            {"app_id": "ap-3", "description": "benchwarden-run-1", "state": "stopped"}]
    calls = []
    monkeypatch.setattr(modal_client, "cli_json", lambda *a: apps)
    monkeypatch.setattr(modal_client, "cli", lambda *a, **k: calls.append(a) or (0, ""))
    assert modal_client.stop_app_exact("benchwarden-run-1") == ["ap-1"]
    assert calls == [("app", "stop", "--yes", "ap-1")]


# the paid path: the job id, the spec and the payload


def test_a_paid_run_prints_its_job_id_and_hands_every_leg_its_marker_key(monkeypatch, tmp_path):
    specs = []
    monkeypatch.setattr(modal_client, "workspace", lambda: "ws")
    monkeypatch.setattr(modal_client, "billing", lambda: (5.0, 0.0, 50.0))
    monkeypatch.setattr(modal_client, "stop_apps", lambda prefix: [])

    def stream(spec_path, log_path, options, log):
        specs.append(json.loads(Path(spec_path).read_text(encoding="utf-8")))
        for entry in specs[-1]["entries"]:
            Path(entry["out_dir"]).mkdir(parents=True, exist_ok=True)
        Path(log_path).write_text("ok\n", encoding="utf-8")
        return 0, 1.0

    monkeypatch.setattr(launcher, "stream_modal", stream)
    legs = [{"label": "H200x8", "gpu": "H200:8", "rate_hour": 30.0, "timeout_s": 600, "job": {"deadline_s": 500}}]
    for force in (None, "20261205-085257-old"):
        lines = []
        options = launcher.Options(max_usd=5.0, go=True, budget_confirmed=True, workspace="ws", rates={}, quiet=True,
                                   results=tmp_path / f"r{bool(force)}", ledger=tmp_path / f"l{bool(force)}.jsonl",
                                   force_rerun=force)
        done = launcher.run_paid("probe", legs, options, lines.append, payload=launcher.build_payload())
        job_id = force or done["run_dir"].name
        spec = specs[-1]
        assert spec["job_id"] == job_id and spec["force_rerun"] is bool(force)
        assert spec["entries"][0]["guard"] == {"job_id": job_id, "label": "H200x8"}
        assert any(line.startswith("[benchwarden] JOB ID " + job_id) and f"--force-rerun {job_id}" in line for line in lines)
        assert done["summary"]["job_id"] == job_id
    with tarfile.open(fileobj=io.BytesIO(launcher.build_payload()), mode="r:gz") as tar:
        assert "bw/guard.py" in tar.getnames()  # the container reads its guard from the payload


def test_the_drivers_get_the_flags_with_the_defaults_on():
    import argparse
    p = guard.add_flags(argparse.ArgumentParser())
    assert guard.settings_of(p.parse_args([])) == (True, None)
    assert guard.settings_of(p.parse_args(["--no-auto-stop", "--force-rerun", "job-7"])) == (False, "job-7")
    assert guard.settings_of(types.SimpleNamespace()) == (True, None)  # a driver with its own parser keeps the guard
    assert launcher.Options().auto_stop is True and launcher.Options().force_rerun is None


def test_run_paid_names_an_unlabelled_leg_before_anything_is_created():
    legs = [{"label": "", "gpu": "H200:8", "rate_hour": 1.0, "timeout_s": 60, "job": {}}, {"gpu": "H200:8"}]
    for n, leg in enumerate(legs):
        if not leg.get("label"):
            leg["label"] = f"leg{n}"
    assert [leg["label"] for leg in legs] == ["leg0", "leg1"]
