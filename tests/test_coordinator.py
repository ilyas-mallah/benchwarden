import json
import random
import subprocess
import sys
from pathlib import Path

import pytest

from benchwarden import abtest, bakeoff, coordinator, launcher, report

FIXTURE = Path(__file__).parent / "fixtures" / "sums"


def local_options(tmp_path):
    return launcher.Options(local=True, results=tmp_path / "results", ledger=tmp_path / "ledger.jsonl")


def test_order_alternates_for_two_arms_and_shuffles_for_more():
    rng = random.Random(0)
    assert coordinator.order_for(0, ["a", "b"], rng) == ["a", "b"]
    assert coordinator.order_for(1, ["a", "b"], rng) == ["b", "a"]
    orders = {tuple(coordinator.order_for(i, ["a", "b", "c"], rng)) for i in range(30)}
    assert len(orders) > 2


def test_bakeoff_checks_times_and_ranks(tmp_path):
    done = bakeoff.run(FIXTURE / "bench.py", local_options(tmp_path), rounds=10, iters=3, log=lambda *_: None)
    result = done["entries"][0]["result"]
    assert result["arm_errors"].keys() == {"broken"}
    case = result["cases"][0]
    assert case["check"]["wrong"]["pass"] is False
    assert case["check"]["builtin"]["pass"] is True
    assert len(case["rounds"]) == 10
    assert set(case["rounds"][0]) == {"loop", "builtin", "double", "loop~aa"}
    analysis = done["analyses"]["local"]
    first = analysis["cases"][1]  # 3000 elements, timing well above timer noise
    assert first["arms"]["builtin"]["vs_base"]["verdict"] == "faster"
    assert first["arms"]["double"]["vs_base"]["verdict"] == "slower"
    assert "wrong" not in first["arms"]
    assert first["lead"]["winner"] == "builtin" and first["lead"]["over"] == "loop"
    assert first["lead"]["verdict"] == "faster"
    text = done["report"]
    assert "| wrong | FAIL" in text and "broken" in text
    assert (done["run_dir"] / "report.md").exists()


def test_bakeoff_impl_override_and_bad_baseline(tmp_path):
    payload, job = bakeoff.build(FIXTURE / "bench.py", impls={"loop": "loop", "b": "impls.py:builtin_sum"})
    assert [a["name"] for a in job["arms"]] == ["loop", "b"] and job["baseline"] == "loop"
    with pytest.raises(launcher.Refusal):
        bakeoff.build(FIXTURE / "bench.py", baseline="nope")


def test_bench_file_without_reference_is_refused(tmp_path):
    bad = tmp_path / "bench.py"
    bad.write_text("SHAPES = [1]\nIMPLS = {'a': 'x.py:f'}\ndef make_inputs(*a): pass\n", encoding="utf-8")
    with pytest.raises(launcher.Refusal, match="reference"):
        bakeoff.read_bench(bad)


def git(repo, *args):
    subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True)


def make_repo(tmp_path, base_ms, head_ms):
    repo = tmp_path / "repo"
    repo.mkdir()
    git(repo, "init", "-q")
    git(repo, "config", "user.email", "t@example.com")
    git(repo, "config", "user.name", "t")
    git(repo, "config", "commit.gpgsign", "false")
    git(repo, "config", "tag.gpgsign", "false")  # a global tag.gpgsign would make `git tag` need a key
    script = repo / "step.py"
    script.write_text(f"import json\nprint('warming up')\nprint(json.dumps({{'step_ms': {base_ms}}}))\n", encoding="utf-8")
    git(repo, "add", ".")
    git(repo, "commit", "-q", "-m", "base")
    git(repo, "tag", "base")
    script.write_text(f"import json\nprint(json.dumps({{'step_ms': {head_ms}}}))\n", encoding="utf-8")
    git(repo, "commit", "-q", "-am", "head")
    return repo


def test_ab_refs_reads_a_metric_and_calls_a_real_change(tmp_path):
    repo = make_repo(tmp_path, 10.0, 8.0)
    done = abtest.run_refs(local_options(tmp_path), repo, "base", "HEAD", f"{sys.executable} step.py",
                           "json:step_ms", rounds=8, log=lambda *_: None)
    analysis = done["analyses"]["local"]
    head = analysis["cases"][0]["arms"]["head"]["vs_base"]
    assert head["verdict"] == "faster" and abs(head["speedup"] - 1.25) < 1e-9
    assert analysis["cases"][0]["aa"]["speedup"] == 1.0
    assert "head 1.250x" in abtest.verdict_line(done)


def test_ab_refs_with_equal_trees_is_within_noise(tmp_path):
    repo = make_repo(tmp_path, 10.0, 10.0)
    done = abtest.run_refs(local_options(tmp_path), repo, "base", "HEAD", f"{sys.executable} step.py",
                           "json:step_ms", floor=0.01, rounds=8, log=lambda *_: None)
    assert done["analyses"]["local"]["cases"][0]["arms"]["head"]["vs_base"]["verdict"] == "within noise"


def test_ab_bench_form(tmp_path):
    done = abtest.run_bench(local_options(tmp_path), FIXTURE / "bench.py", "impls.py:loop_sum", "impls.py:double_sum",
                            rounds=8, iters=3, log=lambda *_: None)
    case = done["analyses"]["local"]["cases"][1]
    assert case["arms"]["head"]["vs_base"]["verdict"] == "slower"


def test_failing_command_is_recorded_not_fatal(tmp_path):
    repo = make_repo(tmp_path, 10.0, 8.0)
    done = abtest.run_refs(local_options(tmp_path), repo, "base", "HEAD", f"{sys.executable} missing.py", "wall",
                           rounds=8, aa=False, log=lambda *_: None)
    case = done["entries"][0]["result"]["cases"][0]
    assert all(r["exit"] != 0 for r in case["runs"]["head"])
    assert "too few" in done["analyses"]["local"]["cases"][0]["arms"].get("head", {}).get("vs_base", {"verdict": "too few"})["verdict"]


def test_metric_parsers():
    assert coordinator.read_metric("json:a.b", 'x\n{"a": {"b": 3}}\n', 1.0) == 3.0
    assert coordinator.read_metric(r"step (\d+\.\d+) ms", "step 4.5 ms\nstep 5.5 ms", 1.0) == 5.5
    assert coordinator.read_metric("wall", "", 7.0) == 7.0
    with pytest.raises(ValueError):
        coordinator.read_metric("json:x", "no json", 1.0)


def test_deadline_stops_early_and_keeps_finished_cases(tmp_path):
    payload, job = bakeoff.build(FIXTURE / "bench.py", rounds=10, iters=2)
    job["case_min_s"] = 0
    out = tmp_path / "out"
    result = launcher.run_local(payload, job, out, deadline_s=3)
    assert result["stopped_early"]
    assert json.loads((out / "result.json").read_text())["stopped_early"]


def test_report_renders_without_timed_rounds():
    result = {"baseline": "a", "cases": [{"shape": 1, "dtype": "float32", "check": {"a": {"pass": False, "rel": 1.0}},
                                          "rounds": [], "error": "the baseline failed its check, nothing timed"}]}
    text = report.render(report.analyze(result))
    assert "Not timed" in text
