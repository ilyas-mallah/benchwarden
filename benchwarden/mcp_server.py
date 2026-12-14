"""MCP server over the same functions as the CLI, for one caller with fixed spend limits.

Start one server per caller (`benchwarden mcp --caller NAME --per-caller-usd 6 --workspace W --budget-confirmed`), so
the name booked in the shared ledger is set by whoever starts the server, never by a request. Paid tools return a job
id at once; the job runs in a thread of this server, and its Modal app stops when the server exits.
"""
import functools
import threading
import time
import uuid
from pathlib import Path

from . import abtest, bakeoff, launcher, ledger


class Service:
    def __init__(self, caller, limits, max_job_usd, workspace, budget_confirmed, results, ledger_path=None,
                 image=None, runner=None):
        self.caller = caller
        self.limits = limits
        self.max_job_usd = max_job_usd
        self.workspace = workspace
        self.budget_confirmed = budget_confirmed
        self.results = Path(results)
        self.ledger = Path(ledger_path) if ledger_path else self.results / "ledger.jsonl"
        self.image = {"registry": image} if image else {"pip": ["torch", "numpy"]}
        self.jobs = {}
        self.lock = threading.Lock()
        self.runner = runner or self._run  # tests swap the runner

    def options(self, gpu, max_usd, go):
        if go and (max_usd is None or max_usd <= 0):
            raise launcher.Refusal("max_usd is required")
        if go and max_usd > self.max_job_usd:
            raise launcher.Refusal(f"max_usd ${max_usd:.2f} is above this server's per job limit ${self.max_job_usd:.2f}")
        return launcher.Options(gpus=[g.strip() for g in gpu.split(",") if g.strip()], max_usd=max_usd, go=go,
                                budget_confirmed=self.budget_confirmed, workspace=self.workspace, caller=self.caller,
                                ledger=self.ledger, limits=self.limits, image=self.image, results=self.results,
                                quiet=True)

    # tools that spend nothing

    def plan_job(self, gpu="H100", max_usd=1.0):
        o = self.options(gpu, max_usd, go=False)
        rows = launcher.plan(o)
        return {"plan": launcher.render_plan(rows, o), "budget": self.budget_status()}

    def budget_status(self):
        t = ledger.totals(ledger.read(self.ledger), self.caller, ledger.today())
        left = {}
        for key, used in (("per_caller", t["caller"]), ("per_day", t["day"]), ("total", t["total"])):
            limit = self.limits.get(key)
            left[key] = None if limit is None else round(limit - used, 4)
        return {"caller": self.caller, "committed": {"caller": t["caller"], "day": t["day"], "total": t["total"]},
                "left": left, "open_jobs": t["open"], "max_job_usd": self.max_job_usd}

    def job_status(self, job_id):
        job = self.jobs.get(job_id)
        if not job:
            return {"error": f"no job {job_id}"}
        return {k: job[k] for k in ("id", "kind", "state", "started", "finished", "spent", "error", "run_dir")} | {
            "elapsed_s": round((job["finished"] or time.time()) - job["started"], 1), "log_tail": job["log"][-20:]}

    def job_result(self, job_id, max_chars=6000):
        job = self.jobs.get(job_id)
        if not job:
            return {"error": f"no job {job_id}"}
        if job["state"] == "running":
            return {"state": "running"}
        out = {"state": job["state"], "error": job["error"], "report": (job.get("report") or "")[:max_chars],
               "run_dir": job["run_dir"], "spent": job["spent"]}
        if job["kind"] == "gpu_job" and job["run_dir"]:
            logs = sorted(Path(job["run_dir"]).rglob("arm-job-*.log"))
            if logs:
                out["output_tail"] = logs[-1].read_text(encoding="utf-8", errors="replace")[-max_chars:]
        return out

    # tools that spend, each capped

    def run_gpu_job(self, src_dir, command, gpu="H100", max_usd=1.0):
        o = self.options(gpu, max_usd, go=True)
        payload = launcher.build_payload(dirs={"src": src_dir})
        job = {"kind": "command", "arms": [{"name": "job", "root": "src", "cmd": command, "metric": "wall"}],
               "baseline": "job", "aa": False, "rounds": 1, "warmup_rounds": 0, "seed": 0}
        return self.start("gpu_job", lambda log: self._finish(launcher.execute("job", payload, job, o, log)))

    def run_bakeoff(self, bench, gpu="H100", max_usd=1.0, src_dir=None, rounds=20):
        o = self.options(gpu, max_usd, go=True)
        bakeoff.read_bench(bench)  # refuse a bad bench file before booking anything
        return self.start("bakeoff", lambda log: bakeoff.run(bench, o, src=src_dir, log=log, rounds=rounds))

    def run_ab(self, repo, base, head, command, metric="wall", gpu="H100", max_usd=1.0, rounds=10):
        o = self.options(gpu, max_usd, go=True)
        launcher.resolve(repo, base)
        launcher.resolve(repo, head)
        return self.start("ab", lambda log: abtest.run_refs(o, repo, base, head, command, metric, log=log,
                                                            rounds=rounds))

    def _finish(self, done):
        return bakeoff.finish(done)

    def start(self, kind, work):
        job_id = f"{kind}-{uuid.uuid4().hex[:8]}"
        job = {"id": job_id, "kind": kind, "state": "running", "started": time.time(), "finished": None,
               "spent": None, "error": None, "run_dir": None, "log": [], "report": None}
        with self.lock:
            self.jobs[job_id] = job
        threading.Thread(target=self.runner, args=(job, work), daemon=True).start()
        return {"job_id": job_id, "state": "running"}

    def _run(self, job, work):
        try:
            done = work(job["log"].append)
            job.update(state="done", spent=round(done.get("spent", 0.0), 4), report=done.get("report"),
                       run_dir=str(done["run_dir"]) if done.get("run_dir") else None)
        except (launcher.Refusal, ledger.OverBudget) as error:
            job.update(state="refused", error=str(error))
        except Exception as error:
            job.update(state="failed", error=f"{type(error).__name__}: {error}"[:1000])
        finally:
            job["finished"] = time.time()


TOOLS = ("plan_job", "budget_status", "run_gpu_job", "run_bakeoff", "run_ab", "job_status", "job_result")


def guarded(fn):
    """A refusal becomes an answer the caller can read, not a protocol error."""
    @functools.wraps(fn)
    def call(*args, **kwargs):
        try:
            return fn(*args, **kwargs)
        except (launcher.Refusal, ledger.OverBudget) as error:
            return {"refused": str(error)}
    return call


def build_server(service):
    from mcp.server import MCPServer

    server = MCPServer("benchwarden")
    docs = {
        "plan_job": "Container rate and what a dollar cap buys on the given GPU types. Spends nothing.",
        "budget_status": "Dollars committed and left for this caller, today and in total.",
        "run_gpu_job": "Run a shell command in src_dir on one Modal GPU, stopped at max_usd. Returns a job id.",
        "run_bakeoff": "Bake-off of a bench file's implementations on the GPU types, capped. Returns a job id.",
        "run_ab": "Interleaved A/B of two git refs with a noise aware verdict, capped. Returns a job id.",
        "job_status": "State, elapsed time and log tail of a job.",
        "job_result": "The report or the command output of a finished job.",
    }
    for name in TOOLS:
        fn = guarded(getattr(service, name))
        server.add_tool(fn, name=name, description=docs[name])
    return server


def serve(a):
    limits = {"per_caller": a.per_caller_usd, "per_day": a.per_day_usd, "total": a.total_usd}
    service = Service(a.caller, limits, a.max_job_usd, a.workspace, a.budget_confirmed, a.results, a.ledger, a.image)
    build_server(service).run()
    return 0
