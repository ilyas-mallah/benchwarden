"""steps.py, the in container step runner, run on this machine with a real git tree."""
import json
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

from benchwarden import halo, launcher



def git(repo, *args):
    subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", "-C", str(repo), *args], check=True,
                   capture_output=True)


@pytest.fixture()
def tree(tmp_path):
    r = tmp_path / "repo"
    r.mkdir()
    git(r, "init", "-q")
    (r / "a.txt").write_text("one\n")
    git(r, "add", "-A")
    git(r, "commit", "-qm", "one")
    return r


def run_job(tmp_path, tree, steps, also=None, **more):
    files = halo.tree_files(tree, "head", launcher.resolve(tree, "HEAD"), None, tmp_path / "pkg")
    if also:
        files.update(halo.tree_files(tree, "also", also, None, tmp_path / "pkg"))
    root = tmp_path / "root"
    for name, data in files.items():
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_bytes(data)
    job = {"steps": steps, "deadline_s": 60, "workspace": str(tmp_path / "ws"), "log_dir": str(tmp_path / "logs"),
           "stage": "t", **more}
    (root / "job.json").write_text(json.dumps(job))
    code = subprocess.run([sys.executable, str(Path(launcher.__file__).parent / "steps.py"), str(root / "job.json"),
                           str(tmp_path / "out" / "result.json")], capture_output=True, text=True, check=False)
    (tmp_path / "out").mkdir(exist_ok=True)
    return code, json.loads((tmp_path / "out" / "result.json").read_text())


def test_steps_run_in_the_installed_tree_and_expected_failures_count_as_ok(tmp_path, tree):
    (tmp_path / "out").mkdir()
    steps = [{"name": "env", "cmd": "cat a.txt && git log -1 --format=%s"},
             {"name": "guard", "cmd": "exit 3", "expect_fail": True},
             {"name": "bad", "cmd": "exit 1"}]
    code, result = run_job(tmp_path, tree, steps)
    assert code.returncode == 0 and "one" in code.stdout
    assert [(s["name"], s["ok"]) for s in result["steps"]] == [("env", True), ("guard", True), ("bad", False)]
    assert (tmp_path / "logs" / "env.log").read_text().startswith("one")
    assert result["stage"] == "t" and result["runtime_s"] >= 0
    # A step's own seconds, which is the number one judged `measure` spends out of a fixed rerun budget.
    assert all(isinstance(s["seconds"], float) and s["seconds"] >= 0 for s in result["steps"])


def test_pythonpath_is_the_step_workspace_so_the_installed_tree_beats_the_images_copy(tmp_path, tree):
    """A Halo image that sets PYTHONPATH=/workspace for its own checkout would otherwise be imported instead of the tree
    the step installed, wherever that tree is."""
    (tmp_path / "out").mkdir()
    code, result = run_job(tmp_path, tree, [{"name": "env", "cmd": "python -c 'import os;print(os.environ[\"PYTHONPATH\"])'"}])
    assert code.returncode == 0 and result["steps"][0]["ok"]
    assert (tmp_path / "logs" / "env.log").read_text().strip() == str(tmp_path / "ws")


def test_a_failed_env_step_stops_the_run(tmp_path, tree):
    (tmp_path / "out").mkdir()
    _, result = run_job(tmp_path, tree, [{"name": "env", "cmd": "exit 2"}, {"name": "later", "cmd": "true"}])
    assert [s["name"] for s in result["steps"]] == ["env"]


def test_a_step_past_its_limit_is_interrupted(tmp_path, tree):
    (tmp_path / "out").mkdir()
    start = time.time()
    _, result = run_job(tmp_path, tree, [{"name": "env", "cmd": "true"},
                                         {"name": "slow", "cmd": "sleep 60", "timeout": 2}], deadline_s=120)
    assert time.time() - start < 40
    slow = result["steps"][1]
    assert slow["ok"] is False and slow["note"] == "stopped at the limit"


def test_a_step_is_interrupted_even_when_the_parent_ignores_sigint(tmp_path, tree):
    """A runner started in the background by a shell inherits SIGINT ignored; the step must still stop at its limit."""
    (tmp_path / "out").mkdir()
    before = signal.signal(signal.SIGINT, signal.SIG_IGN)
    try:
        start = time.time()
        _, result = run_job(tmp_path, tree, [{"name": "env", "cmd": "true"},
                                             {"name": "slow", "cmd": "sleep 60", "timeout": 2}], deadline_s=120)
    finally:
        signal.signal(signal.SIGINT, before)
    assert time.time() - start < 30
    assert result["steps"][1]["note"] == "stopped at the limit"


def test_the_second_tree_replaces_the_first(tmp_path, tree):
    (tmp_path / "out").mkdir()
    first = launcher.resolve(tree, "HEAD")
    (tree / "a.txt").write_text("two" + chr(10))
    git(tree, "commit", "-qam", "two")
    steps = [{"name": "env", "cmd": "cat a.txt"}, {"name": "old", "cmd": "cat a.txt", "tree": "also"},
             {"name": "new", "cmd": "cat a.txt", "tree": "head"}]
    _, result = run_job(tmp_path, tree, steps, also=first)
    assert all(s["ok"] for s in result["steps"])
    logs = [(tmp_path / "logs" / f"{n}.log").read_text().strip() for n in ("env", "old", "new")]
    assert logs == ["two", "one", "two"]
