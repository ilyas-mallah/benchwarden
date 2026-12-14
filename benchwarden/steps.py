"""Runs a list of shell steps in order under one deadline: python steps.py job.json result.json

Standard library only, so it runs in a Modal container, on a laptop or in a test, like coordinator.py. A job names
`steps` (name, cmd, optional tree, timeout, expect_fail), `trees` (git trees unpacked from the payload as trees/<name>/
tree.tar and git.tar), `env` and `mkdirs`. Each step runs in /workspace after that step's tree is installed there. A step
that outlives its limit gets SIGINT, and SIGKILL 60 s later. The result file holds one entry per step.
"""
import datetime
import json
import os
import shutil
import signal
import subprocess
import sys
import tarfile
import threading
import time
from pathlib import Path

GIT_ENV = {"GIT_CONFIG_COUNT": "1", "GIT_CONFIG_KEY_0": "safe.directory", "GIT_CONFIG_VALUE_0": "*"}


def say(*parts):
    """One line of this runner's own, stamped: a container killed at its cap leaves its log behind, and the only
    timeline in it is what these lines and their seconds say."""
    print(f"[bw] {datetime.datetime.now(datetime.timezone.utc):%H:%M:%S}", *parts, flush=True)


def install_tree(workspace, root, name, current):
    """Make `workspace` the tree `name`: its files, then its shallow .git, then a clean index."""
    if current == name:
        return name
    if workspace.exists():
        for child in workspace.iterdir():
            shutil.rmtree(child) if child.is_dir() and not child.is_symlink() else child.unlink()
    workspace.mkdir(parents=True, exist_ok=True)
    for key in ("tree", "git"):
        with tarfile.open(root / "trees" / name / f"{key}.tar", mode="r:") as tar:
            tar.extractall(workspace, filter="fully_trusted")  # our own git archive
    env = {**os.environ, **GIT_ENV}
    subprocess.run(["git", "reset", "-q", "--mixed", "HEAD"], cwd=workspace, env=env, check=False)
    state = subprocess.run(["git", "status", "--porcelain"], cwd=workspace, env=env, capture_output=True, text=True)
    say(f"tree {name} installed, dirty files: {len(state.stdout.splitlines())}")
    return name


def _default_sigint():
    """In the child before exec: a parent started in the background by a shell (`cmd &`) ignores SIGINT, the child
    would inherit that, and the stopper's SIGINT would do nothing until the SIGKILL 60 s later."""
    signal.signal(signal.SIGINT, signal.SIG_DFL)


class Stopper(threading.Thread):
    """SIGINT to the step's process group at the limit, SIGKILL 60 s later."""

    def __init__(self, proc, at):
        super().__init__(daemon=True)
        self.proc, self.at, self.done, self.fired = proc, at, False, False

    def run(self):
        while not self.done:
            if time.time() >= self.at:
                self.fired = True
                for sig, wait in ((signal.SIGINT, 60), (signal.SIGKILL, 0)):
                    try:
                        os.killpg(self.proc.pid, sig)
                    except ProcessLookupError:
                        return
                    end = time.time() + wait
                    while time.time() < end and self.proc.poll() is None:
                        time.sleep(1)
                return
            time.sleep(1)


def run_step(step, deadline, log_path, env, workspace):
    """Run one shell step, teeing its output. Returns (exit code, note, seconds). The seconds are the step's own wall
    time, which is the number a judged rerun has to fit: one `measure` at one point, cold, twice a side. `PYTHONPATH`
    is the step's own workspace, so the tree installed here wins over a `PYTHONPATH` the image sets for its checkout."""
    remaining = deadline - time.time()
    if remaining <= 5:
        return None, "skipped, the deadline came first", 0.0
    limit = min(step.get("timeout", 3600), remaining)
    say(f"step {step['name']}: {step['cmd']}  (limit {int(limit)} s)")
    start = time.time()
    with open(log_path, "w", encoding="utf-8", errors="replace") as log:
        proc = subprocess.Popen(["bash", "-c", step["cmd"]], cwd=workspace,
                                env={**os.environ, **env, **GIT_ENV, "PYTHONPATH": str(workspace)},
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace",
                                start_new_session=True, preexec_fn=_default_sigint)
        stopper = Stopper(proc, start + limit)
        stopper.start()
        for line in proc.stdout:
            log.write(line)
            print(line, end="", flush=True)
        proc.wait()
        stopper.done = True
    note = "stopped at the limit" if stopper.fired else ""
    seconds = round(time.time() - start, 1)
    say(f"step {step['name']} exit {proc.returncode} after {int(seconds)} s {note}")
    return proc.returncode, note, seconds


def run(job, root, out, workspace=Path("/workspace")):
    start = time.time()
    deadline = start + job["deadline_s"]
    for top in job.get("mkdirs", []):
        Path(top).mkdir(parents=True, exist_ok=True)
    log_dir = Path(job.get("log_dir") or out / "logs")
    log_dir.mkdir(parents=True, exist_ok=True)
    results, current = [], None
    for step in job["steps"]:
        try:
            current = install_tree(workspace, root, step.get("tree", "head"), current)
            code, note, seconds = run_step(step, deadline, log_dir / f"{step['name']}.log", job.get("env", {}),
                                           workspace)
        except Exception as error:  # a step that cannot start is a failed step, not a stopped job
            code, note, seconds = None, f"driver error {error!r}", 0.0
            say(note)
        expected = step.get("expect_fail", False)
        ok = (code is not None) and ((code != 0) if expected else (code == 0))
        results.append({"name": step["name"], "code": code, "ok": ok, "note": note, "expect_fail": expected,
                        "seconds": seconds})
        if not ok and not expected and step["name"] == "env":
            say("stopping after the failed step", step["name"])
            break
    return {"steps": results, "runtime_s": time.time() - start, "stage": job.get("stage")}


def main(argv):
    job = json.loads(Path(argv[1]).read_text(encoding="utf-8"))
    result = run(job, Path(argv[1]).parent, Path(argv[2]).parent, Path(job.get("workspace", "/workspace")))
    Path(argv[2]).write_text(json.dumps(result, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
