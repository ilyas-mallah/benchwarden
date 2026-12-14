"""Runs one benchmark job: python coordinator.py job.json result.json

Standalone, standard library only, so it runs the same in a Modal container, on a laptop or in a test. Each arm is
its own process. Rounds visit the arms in an order that changes every round (ABBA for two arms, a seeded shuffle for
more), one arm at a time, so every arm sees the same GPU state over the run. The result file is rewritten after every
case, so a container killed at its cap still leaves the finished cases.

Job kinds:
  callable  arms are implementations of one function from a bench file, checked against its float64 reference
  command   arms are commands run in their own source trees, one run per arm per round, a metric read from each run
"""
import json
import os
import queue
import random
import re
import shlex
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
AA_SUFFIX = "~aa"


class ArmDied(Exception):
    pass


class Worker:
    """A worker.py process for one arm, with a timeout on every request."""

    def __init__(self, name, root, python, log_dir, paths=()):
        self.name = name
        env = dict(os.environ)
        env["PYTHONPATH"] = os.pathsep.join(str(p) for p in (*paths, root, env.get("PYTHONPATH")) if p)
        env["PYTHONUNBUFFERED"] = "1"
        self.log = open(Path(log_dir) / f"arm-{safe(name)}.log", "w", encoding="utf-8")
        self.proc = subprocess.Popen([python, str(HERE / "worker.py")], cwd=str(root), env=env, text=True,
                                     encoding="utf-8", stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.log)
        self.lines = queue.Queue()
        threading.Thread(target=self._read, daemon=True).start()

    def _read(self):
        for line in self.proc.stdout:
            self.lines.put(line)
        self.lines.put(None)

    def ask(self, timeout, **req):
        self.send(**req)
        return self.receive(timeout, req["op"])

    def send(self, **req):
        try:
            self.proc.stdin.write(json.dumps(req) + "\n")
            self.proc.stdin.flush()
        except OSError as error:
            raise ArmDied(f"{self.name}: worker gone ({error})")

    def receive(self, timeout, op):
        try:
            line = self.lines.get(timeout=max(1.0, timeout))
        except queue.Empty:
            self.close()
            raise ArmDied(f"{self.name}: no answer to {op} within {timeout:.0f} s")
        if line is None:
            raise ArmDied(f"{self.name}: worker exited with {self.proc.wait()}")
        answer = json.loads(line)
        if not answer.get("ok"):
            raise ArmDied(f"{self.name}: {op} failed: {answer.get('error')}")
        return answer

    def close(self):
        try:
            if self.proc.poll() is None:
                self.proc.stdin.write('{"op": "quit"}\n')
                self.proc.stdin.flush()
                self.proc.wait(timeout=10)
        except (OSError, subprocess.TimeoutExpired):
            pass
        if self.proc.poll() is None:
            self.proc.kill()
        self.log.close()


def safe(name):
    return re.sub(r"[^A-Za-z0-9_.~-]", "_", name)


def order_for(round_index, names, rng):
    """ABBA for two arms, a fresh shuffle per round for more."""
    if len(names) == 2:
        return list(names) if round_index % 2 == 0 else list(reversed(names))
    order = list(names)
    rng.shuffle(order)
    return order


def middle(values):
    xs = sorted(values)
    n = len(xs)
    return xs[n // 2] if n % 2 else (xs[n // 2 - 1] + xs[n // 2]) / 2


class Job:
    def __init__(self, job, root, result_path):
        self.job = job
        self.root = Path(root)
        self.result_path = Path(result_path)
        self.start = time.time()
        self.deadline = self.start + float(job.get("deadline_s", 3600))
        self.rng = random.Random(job.get("seed", 0))
        self.python = job.get("python") or sys.executable
        self.log_dir = self.result_path.parent / "logs"
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.result = {"kind": job["kind"], "baseline": job["baseline"], "rounds_wanted": job.get("rounds", 20),
                       "env": {}, "cases": [], "arm_errors": {}, "stopped_early": None, "label": job.get("label")}

    def left(self):
        return self.deadline - time.time()

    def save(self):
        self.result["elapsed_s"] = round(time.time() - self.start, 1)
        tmp = self.result_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.result, indent=1), encoding="utf-8")
        os.replace(tmp, self.result_path)

    def say(self, *parts):
        print(f"[bench {time.time() - self.start:7.1f}s]", *parts, flush=True)

    def arm_names(self):
        names = [a["name"] for a in self.job["arms"]]
        if self.job.get("aa"):
            names.append(self.job["baseline"] + AA_SUFFIX)
        return names

    def arm_spec(self, name):
        base = name[:-len(AA_SUFFIX)] if name.endswith(AA_SUFFIX) else name
        return next(a for a in self.job["arms"] if a["name"] == base)

    def run(self):
        try:
            if self.job["kind"] == "callable":
                self.run_callable()
            else:
                self.run_command()
        finally:
            self.save()
        return 0

    # callable jobs

    def run_callable(self):
        bench = self.root / self.job["bench"]
        workers = {}
        ref = None
        try:
            ref = Worker("reference", bench.parent, self.python, self.log_dir)
            answer = ref.ask(self.left(), op="load", bench=str(bench), impl="@reference")
            self.result["env"] = answer["env"]
            started = {}
            for name in self.arm_names():  # start every process first, so their imports overlap
                spec = self.arm_spec(name)
                root = self.root / spec.get("root", ".")
                started[name] = (Worker(name, root, self.python, self.log_dir,
                                        [self.root / p for p in spec.get("paths", [])]), root / spec["impl"])
                started[name][0].send(op="load", bench=str(bench), impl=str(started[name][1]))
            for name, (w, _) in started.items():
                try:
                    w.receive(self.left(), "load")
                    workers[name] = w
                except ArmDied as error:
                    w.close()
                    self.result["arm_errors"][name] = str(error)
                    self.say("arm failed to load:", error)
            self.save()
            tmp = Path(tempfile.mkdtemp(prefix="bench-ref-"))
            for dtype in self.job.get("dtypes") or ["float32"]:
                for shape in self.job["shapes"]:
                    if not self.callable_case(ref, workers, shape, dtype, tmp):
                        return
        finally:
            for w in [ref, *workers.values()]:
                if w:
                    w.close()

    def callable_case(self, ref, workers, shape, dtype, tmp):
        seed = self.job.get("seed", 0)
        case = {"shape": shape, "dtype": dtype, "check": {}, "rounds": [], "orders": [], "peak_mib": {}}
        if self.left() < self.job.get("case_min_s", 30):
            self.result["stopped_early"] = f"deadline before shape {shape} {dtype}"
            return False
        ref_path = tmp / "reference.bin"
        try:
            ref.ask(self.left(), op="prepare", shape=shape, dtype=dtype, seed=seed)
            ref.ask(self.left(), op="reference", path=str(ref_path))
        except ArmDied as error:
            case["error"] = f"reference failed: {error}"
            self.result["cases"].append(case)
            self.save()
            return True
        live = []
        for name, w in list(workers.items()):
            try:
                w.ask(self.left(), op="prepare", shape=shape, dtype=dtype, seed=seed)
                check = w.ask(self.left(), op="check", path=str(ref_path))
                case["check"][name] = {k: check[k] for k in ("pass", "max_abs", "rel", "tol")}
                if check["pass"]:
                    live.append(name)
            except ArmDied as error:
                case["check"][name] = {"pass": False, "error": str(error)}
        self.say(f"shape {shape} {dtype}: correct {live}")
        if self.job["baseline"] not in live:
            case["error"] = "the baseline failed its check, nothing timed"
            self.result["cases"].append(case)
            self.save()
            return True
        iters = self.job.get("iters", 10)
        round_s = 0.0
        for r in range(self.job.get("warmup_rounds", 2) + self.job.get("rounds", 20)):
            if r > 0 and self.left() < round_s * 2 + 5:
                self.result["stopped_early"] = f"deadline in shape {shape} {dtype} after {len(case['rounds'])} rounds"
                break
            t0 = time.time()
            order = order_for(r, live, self.rng)
            row = {}
            for name in order:
                try:
                    answer = workers[name].ask(self.left(), op="time", iters=iters)
                    row[name] = middle(answer["ms"])
                    if answer.get("peak_mib") is not None:
                        case["peak_mib"][name] = answer["peak_mib"]
                except ArmDied as error:
                    case["check"].setdefault(name, {})["error"] = str(error)
                    live.remove(name)
            round_s = max(round_s, time.time() - t0)
            if r >= self.job.get("warmup_rounds", 2):
                case["rounds"].append(row)
                case["orders"].append(order)
        self.result["cases"].append(case)
        self.save()
        return self.result["stopped_early"] is None

    # command jobs

    def run_command(self):
        names = self.arm_names()
        case = {"shape": None, "dtype": None, "check": {}, "rounds": [], "orders": [], "runs": {n: [] for n in names}}
        self.result["cases"].append(case)
        alive = list(names)
        total = self.job.get("warmup_rounds", 1) + self.job.get("rounds", 10)
        round_s = 0.0
        for r in range(total):
            if r > 0 and self.left() < round_s * 1.5 + 5:
                self.result["stopped_early"] = f"deadline after {len(case['rounds'])} rounds"
                break
            t0 = time.time()
            order = order_for(r, alive, self.rng)
            row = {}
            for name in order:
                value, info = self.run_once(name, r)
                case["runs"][name].append(info)
                if value is not None:
                    row[name] = value
            round_s = max(round_s, time.time() - t0)
            if r >= self.job.get("warmup_rounds", 1):
                case["rounds"].append(row)
                case["orders"].append(order)
            self.save()

    def run_once(self, name, round_index):
        spec = self.arm_spec(name)
        cmd = spec["cmd"]
        argv = shlex.split(cmd) if isinstance(cmd, str) else list(cmd)
        log = self.log_dir / f"arm-{safe(name)}-r{round_index:03d}.log"
        t0 = time.perf_counter()
        try:
            proc = subprocess.run(argv, cwd=str(self.root / spec.get("root", ".")), capture_output=True, text=True,
                                  encoding="utf-8", errors="replace", timeout=max(5.0, self.left()), check=False)
        except subprocess.TimeoutExpired:
            return None, {"exit": None, "error": "timeout"}
        except OSError as error:
            return None, {"exit": None, "error": str(error)}
        wall_ms = (time.perf_counter() - t0) * 1000
        log.write_text(proc.stdout + "\n--- stderr ---\n" + proc.stderr, encoding="utf-8")
        info = {"exit": proc.returncode, "wall_ms": round(wall_ms, 3)}
        if proc.returncode != 0:
            info["error"] = proc.stderr[-500:]
            return None, info
        try:
            value = read_metric(spec.get("metric", "wall"), proc.stdout, wall_ms)
        except ValueError as error:
            info["error"] = str(error)
            return None, info
        info["value"] = value
        return value, info


def read_metric(metric, stdout, wall_ms):
    """'wall' is the run's own wall time in ms. 'json:key' reads the last JSON object line. Anything else is a regex
    with one group."""
    if metric == "wall":
        return wall_ms
    if metric.startswith("json:"):
        key = metric[5:]
        for line in reversed(stdout.splitlines()):
            line = line.strip()
            if line.startswith("{"):
                try:
                    data = json.loads(line)
                except ValueError:
                    continue
                for part in key.split("."):
                    data = data[part]
                return float(data)
        raise ValueError(f"no JSON line with {key}")
    found = re.findall(metric, stdout)
    if not found:
        raise ValueError(f"metric pattern {metric!r} not found")
    return float(found[-1])


def main(argv):
    job_path, result_path = Path(argv[1]), Path(argv[2])
    job = json.loads(job_path.read_text(encoding="utf-8"))
    return Job(job, job_path.parent, result_path).run()


if __name__ == "__main__":
    sys.exit(main(sys.argv))
