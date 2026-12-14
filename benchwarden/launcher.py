"""Packs a job, then runs it on this machine or in one Modal container per GPU type, under a dollar cap.

Every paid path ends in `run_paid`: it refuses without a confirmed budget and the right workspace, books the caps in
the ledger, runs, tears down, and settles the ledger. `execute` is the bake-off and A/B entry (a plan over GPU types
that share one cap); the Halo stages build their own legs and call `run_paid` directly.
"""
import datetime
import io
import json
import shutil
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

from . import cardguard, guard, ledger, modal_client, pricing

HERE = Path(__file__).resolve().parent
APP_PREFIX = "benchwarden-"
SKIP_DIRS = {".git", "__pycache__", ".venv", "venv", "node_modules", ".pytest_cache", "benchwarden-results"}
MAX_PAYLOAD = 224 * 2**20  # was 200: three source trees of 68 MiB are 203 MiB
MIN_SECONDS = 120


class Refusal(Exception):
    pass


@dataclass
class Options:
    gpus: list = field(default_factory=lambda: ["H100"])
    max_usd: float = None
    go: bool = False
    local: bool = False
    budget_confirmed: bool = False
    workspace: str = None
    caller: str = "cli"
    ledger: Path = Path("benchwarden-results/ledger.jsonl")
    limits: dict = field(default_factory=lambda: {"per_caller": None, "per_day": None, "total": None})
    image: dict = field(default_factory=lambda: {"pip": ["torch", "numpy"]})
    cpu: float = 4
    memory_gib: int = 32
    results: Path = Path("benchwarden-results")
    rates: dict = None  # given in tests; otherwise read live for a paid run
    quiet: bool = False
    verbose: bool = False  # show every line of the container's output, not only the [bw] and [bench] ones
    allow_upgrade: bool = False
    free: bool = False  # a run on the free monthly credit: no workspace or budget statement, a credit check instead
    free_credit_usd: float = 30.0
    pool: str = None  # the credit that pays the run; the ledger's total limit counts this pool only
    parallel: int = None  # containers started at once (all of them when None)
    disk_gib: int = None  # ephemeral disk of each container, Modal's default when None
    sched_wait_s: int = 0  # give up when no GPU container started within this many seconds (0: wait for ever)
    secrets: list = field(default_factory=list)  # names of existing Modal secrets mounted as environment variables
    auto_stop: bool = True  # stop the app when it is still running 120 s past its planned deadline (else only warn)
    force_rerun: str = None  # a job id whose markers are cleared before the start, and which this run then uses


# Modal may run an "H100" request on an H200; "H100!" pins it (Modal GPU guide, "Automatic upgrades to H200s").
PINNED = {"H100": "H100!"}


def modal_gpu(gpu, allow_upgrade=False):
    """The GPU string sent to Modal: pinned to the named type unless upgrades are allowed."""
    name, _, count = gpu.partition(":")
    if not allow_upgrade:
        name = PINNED.get(name, name)
    return name + (f":{count}" if count else "")


def gpu_seen(answer):
    """The GPU name the container reported, from nvidia-smi or the worker's torch."""
    answer = answer or {}
    smi = (answer.get("nvidia_smi") or "").splitlines()
    if smi and smi[0].strip():
        return smi[0].split(",")[0].strip()
    return ((answer.get("result") or {}).get("env") or {}).get("gpu")


def gpu_matches(requested, seen):
    """True when the reported name is the requested type (H100 against 'NVIDIA H100 80GB HBM3')."""
    if not seen:
        return None
    name = pricing.split_gpu(requested)[0].upper()
    return name.split("-")[0] in seen.upper().replace(" ", "")


# payload


def files_of_dir(path):
    """Files of a source folder: what git tracks or would track when it is a repo, else a walk without caches."""
    path = Path(path).resolve()
    out = subprocess.run(["git", "-C", str(path), "ls-files", "-co", "--exclude-standard", "-z"], capture_output=True,
                         check=False)
    if out.returncode == 0:
        names = [n for n in out.stdout.decode("utf-8").split("\0") if n]
        return [path / n for n in names if (path / n).is_file()]
    found = []
    for item in sorted(path.rglob("*")):
        if item.is_file() and not (set(item.relative_to(path).parts) & SKIP_DIRS):
            found.append(item)
    return found


def git_archive(repo, ref):
    """The tree of a git ref as tar bytes."""
    out = subprocess.run(["git", "-C", str(repo), "archive", "--format=tar", ref], capture_output=True, check=False)
    if out.returncode:
        raise Refusal(f"git archive {ref} in {repo} failed: {out.stderr.decode(errors='replace')[:300]}")
    return out.stdout


def resolve(repo, ref):
    out = subprocess.run(["git", "-C", str(repo), "rev-parse", "--verify", ref + "^{commit}"], capture_output=True,
                         text=True, check=False)
    if out.returncode:
        raise Refusal(f"unknown git ref {ref} in {repo}")
    return out.stdout.strip()


def build_payload(dirs=None, git_trees=None, files=None):
    """tar.gz bytes: bw/ (the in container code), then dirs {prefix: folder}, git_trees {prefix: (repo, ref)} and
    files {name: bytes}."""
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        for name in ("coordinator.py", "worker.py", "steps.py", "guard.py"):
            tar.add(HERE / name, arcname=f"bw/{name}")
        for prefix, folder in (dirs or {}).items():
            folder = Path(folder).resolve()
            for item in files_of_dir(folder):
                tar.add(item, arcname=f"{prefix}/{item.relative_to(folder).as_posix()}")
        for prefix, (repo, ref) in (git_trees or {}).items():
            with tarfile.open(fileobj=io.BytesIO(git_archive(repo, ref)), mode="r:") as src:
                for member in src.getmembers():
                    data = src.extractfile(member) if member.isfile() else None
                    member.name = f"{prefix}/{member.name}"
                    tar.addfile(member, data)
        for name, data in (files or {}).items():
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    blob = buf.getvalue()
    if len(blob) > MAX_PAYLOAD:
        raise Refusal(f"the payload is {len(blob) / 2**20:.0f} MiB, over {MAX_PAYLOAD / 2**20:.0f} MiB")
    return blob


# runs


def run_dir(options, label):
    stamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%d-%H%M%S")
    for n in range(1, 100):
        path = Path(options.results).resolve() / (f"{stamp}-{label}" + (f"-{n}" if n > 1 else ""))
        try:
            path.mkdir(parents=True, exist_ok=False)
            return path
        except FileExistsError:
            continue
    raise Refusal("no free results folder name")


def run_local(payload, job, out_dir, deadline_s=3600):
    """The same coordinator on this machine. Returns the result dict."""
    work = Path(tempfile.mkdtemp(prefix="bw-local-"))
    try:
        with tarfile.open(fileobj=io.BytesIO(payload), mode="r:gz") as tar:
            tar.extractall(work, filter="data")
        job = {**job, "deadline_s": deadline_s}
        (work / "job.json").write_text(json.dumps(job), encoding="utf-8")
        out = Path(out_dir).resolve()
        out.mkdir(parents=True, exist_ok=True)
        with open(out / "coordinator.log", "w", encoding="utf-8") as log:
            subprocess.run([job.get("python") or sys.executable, str(work / "bw" / job.get("program", "coordinator.py")),
                            str(work / "job.json"), str(out / "result.json")], cwd=str(work), stdout=log,
                           stderr=subprocess.STDOUT, check=False, timeout=deadline_s + 60)
        if not (out / "result.json").exists():
            tail = (out / "coordinator.log").read_text(encoding="utf-8", errors="replace")[-1500:]
            raise Refusal("the coordinator wrote no result; the end of its log: " + tail)
        return json.loads((out / "result.json").read_text(encoding="utf-8"))
    finally:
        shutil.rmtree(work, ignore_errors=True)


def plan(options):
    """Per GPU type: container rate, seconds and dollars under the shared cap."""
    rates = options.rates or pricing.live() or pricing.FALLBACK
    rows = []
    for gpu in options.gpus:
        try:
            rate = pricing.container_rate(rates, gpu, options.cpu, options.memory_gib)
        except KeyError as error:
            raise Refusal(f"{error}; `modal billing rates` must list it")
        rows.append({"gpu": gpu, "rate_hour": rate})
    if options.max_usd:
        seconds, dollars = pricing.split_cap(options.max_usd, [r["rate_hour"] for r in rows])
        for r, d in zip(rows, dollars):
            r.update(timeout_s=seconds, cap=d)
    return rows


def render_plan(rows, options):
    lines = [f"Containers: {len(rows)}, {options.cpu:g} cores and {options.memory_gib} GiB each, started together."]
    for r in rows:
        line = f"  {r['gpu']:<10} ${r['rate_hour']:.2f} an hour"
        if "timeout_s" in r:
            line += f", stopped by Modal after {r['timeout_s'] / 60:.1f} min, at most ${r['cap']:.2f}"
        lines.append(line)
    if options.max_usd:
        lines.append(f"Hard cap for the whole job: ${options.max_usd:.2f}. Modal ends each container at its timeout.")
    return "\n".join(lines)


def card_check(options, cap, log=print, exclude=()):
    """The card guard's verdict before a paid start: one live `modal billing summary`, the recorded baseline, and the
    caps of other callers' runs still open in the shared ledger. Raises Refusal naming the rule that stopped it, and
    returns (the billing reading, the verdict)."""
    billing = modal_client.billing()
    others = ledger.open_caps(options.ledger, exclude=exclude)
    try:
        baseline = cardguard.baseline()
        verdict = cardguard.check(billing, cap, baseline, cardguard.credit(), others)
    except cardguard.CardRisk as error:
        raise Refusal(str(error)) from None
    log(f"card guard: billed ${verdict['billed']:.2f} against the ${baseline:.2f} baseline; metered "
        f"${verdict['metered']:.2f} used, ${verdict['others']:.2f} of other open runs and this run's "
        f"${verdict['cap']:.2f} cap against ${verdict['left']:.2f} of credit left")
    return billing, verdict


def preflight(options, log=print):
    """Every refusal a paid run must pass before anything starts. Returns the billing reading before the run."""
    if not options.max_usd or options.max_usd <= 0:
        raise Refusal("--go needs --max-usd")
    if not options.free:
        if not options.budget_confirmed:
            raise Refusal("--go needs --budget-confirmed: the workspace budget in Modal's dashboard is set at or below "
                          "the credit you mean to spend")
        if not options.workspace:
            raise Refusal("--go needs --workspace NAME, the workspace you mean to bill")
    active = modal_client.workspace()
    log(f"active Modal workspace: {active}")
    if options.workspace and active != options.workspace:
        raise Refusal(f"the active Modal profile is {active!r}, not {options.workspace!r}")
    before, _ = card_check(options, options.max_usd, log)
    if options.free and options.free_credit_usd - before[2] < options.max_usd * 3:
        raise Refusal(f"free credit left ${options.free_credit_usd - before[2]:.2f} is under three times the cap")
    return before


def margin_s(timeout_s):
    """Seconds before Modal's timeout at which the program inside stops and sends its results."""
    return min(180, max(45, 0.2 * timeout_s))


def execute(label, payload, job, options, log=print):
    """Run one payload on every GPU type of the options under one shared cap. Dry run unless options.go. Returns
    {'run_dir', 'entries': [{'gpu', 'result', 'answer'}], 'spent'}."""
    if options.local:
        out = run_dir(options, label + "-local")
        result = run_local(payload, job, out / "local", job.get("deadline_s", 3600))
        return {"run_dir": out, "entries": [{"gpu": "local", "result": result, "answer": None}], "spent": 0.0}
    rows = plan(options)
    log(render_plan(rows, options))
    if not options.go:
        log("Dry run: nothing started, nothing spent. Add --go to run it.")
        return {"run_dir": None, "entries": [], "spent": 0.0, "plan": rows}
    if not options.max_usd or options.max_usd <= 0:
        raise Refusal("--go needs --max-usd")
    if options.rates is None:
        live = pricing.live()
        if live is None:
            raise Refusal("`modal billing rates` did not answer; a paid run needs live rates")
        options.rates = live
        rows = plan(options)
    if rows[0]["timeout_s"] < MIN_SECONDS:
        raise Refusal(f"${options.max_usd:.2f} buys {rows[0]['timeout_s']} s, under {MIN_SECONDS} s; raise --max-usd")
    legs = [{"label": r["gpu"].replace(":", "x"), "gpu": r["gpu"], "rate_hour": r["rate_hour"],
             "timeout_s": r["timeout_s"], "job": {**job, "deadline_s": r["timeout_s"] - margin_s(r["timeout_s"])}}
            for r in rows]
    books = [{"cap": options.max_usd, "legs": list(range(len(legs)))}]
    done = run_paid(label, legs, options, log, payload=payload, books=books)
    done["summary"]["plan"] = rows
    return done


def run_paid(label, legs, options, log, payload=None, books=None, prefetch=None, meta=None):
    """The one paid path. `legs` are containers: {label, gpu, rate_hour, timeout_s, job, payload}. `books` group them
    into ledger bookings {cap, legs (indexes), label, meta}; a booking's spend is its legs' time at their rates plus the
    volume fill. `prefetch` is the spec of a model download into a volume that runs before the jobs. Returns
    {'run_dir', 'entries', 'spent', 'summary', 'books'}."""
    # a leg with no label (older drivers pass "") would be refused at container entry after the app had started and been
    # billed: name it here, before anything is reserved or created
    for n, leg in enumerate(legs):
        if not leg.get("label"):
            leg["label"] = f"leg{n}"
    before = preflight(options, log)
    books = books or [{"cap": options.max_usd, "legs": list(range(len(legs)))}]
    ids = ledger.reserve_all(options.ledger, options.caller, [(b["cap"], b.get("label") or label) for b in books],
                             options.limits, options.pool)
    held = sum(b["cap"] for b in books)
    if ledger.open_caps(options.ledger, exclude=ids) > 0:  # another caller booked a run while this one reserved
        try:
            card_check(options, max(options.max_usd or 0.0, held), log, exclude=ids)
        except Refusal as error:
            for job in ids:
                ledger.settle(options.ledger, job, 0.0, None, f"refused by the card guard, nothing started: {error}")
            raise
    out = run_dir(options, label)
    app_name = APP_PREFIX + out.name
    job_id = options.force_rerun or out.name
    log(f"[benchwarden] JOB ID {job_id}: each leg may start once ({', '.join(guard.key(job_id, leg['label']) for leg in legs)}); "
        f"a second execution of it is refused. App {app_name}, watchdog {'stops' if options.auto_stop else 'only warns'} "
        f"{guard.GRACE_S} s past the planned deadline. Clear it with --force-rerun {job_id}.")
    spent = {i: b["cap"] for i, b in zip(ids, books)}  # until the run ends, a booking counts at its cap
    idle = {}  # booking index -> the legs of it that never got a container, so nothing was billed for them
    note, left, delta, after, fetch = "not started", [], None, None, None
    work = Path(tempfile.mkdtemp(prefix="bw-spec-"))
    try:
        entries = []
        for n, leg in enumerate(legs):
            entry_payload = leg.get("payload")
            if entry_payload is not None:
                (work / f"payload-{n}.tar.gz").write_bytes(entry_payload)
            entries.append({"label": leg["label"], "gpu": modal_gpu(leg["gpu"], options.allow_upgrade),
                            "requested": leg["gpu"], "timeout_s": leg["timeout_s"],
                            "out_dir": modal_client.host_path(out / leg["label"]), "job": leg["job"],
                            "guard": {"job_id": job_id, "label": leg["label"]},
                            **({"payload": modal_client.host_path(work / f"payload-{n}.tar.gz")}
                               if entry_payload is not None else {})})
        if payload is not None:
            (work / "payload.tar.gz").write_bytes(payload)
        spec = {"app_name": app_name, "image": options.image, "base_gpu": entries[0]["gpu"], "cpu": options.cpu,
                "memory_mib": options.memory_gib * 1024, "timeout_s": max(leg["timeout_s"] for leg in legs),
                "payload": modal_client.host_path(work / "payload.tar.gz"), "entries": entries,
                "out_root": modal_client.host_path(out), "disk_mib": options.disk_gib * 1024 if options.disk_gib else None,
                "secrets": options.secrets, "parallel": options.parallel, "sched_wait_s": options.sched_wait_s,
                "job_id": job_id, "force_rerun": bool(options.force_rerun)}
        if prefetch:
            spec["volume"] = {"name": prefetch["name"], "mount": prefetch["mount"]}
            spec["prefetch"] = {k: prefetch[k] for k in ("model_id", "model_revision", "mount", "env", "cpu", "memory_mib",
                                                         "timeout_s")}
        (work / "spec.json").write_text(json.dumps(spec), encoding="utf-8")
        code, seconds = stream_modal(work / "spec.json", out / "modal.log", options, log)
        note = f"modal_side exit {code}, {seconds:.0f} s"
        answers = []
        for e in entries:
            path = out / e["label"] / "answer.json"
            answers.append(json.loads(path.read_text(encoding="utf-8")) if path.exists() else None)
        fetch = json.loads((out / "prefetch.json").read_text(encoding="utf-8")) if (out / "prefetch.json").exists() \
            else None
        for i, b in zip(ids, books):
            total = 0.0
            idle[i] = [n for n in b["legs"] if (answers[n] or {}).get("container_started") is False]
            for n in b["legs"]:
                if n in idle[i]:  # Modal had no capacity: no container, no GPU time, no dollars
                    continue
                answer = answers[n] or {}
                wall = answer.get("runtime_s") or answer.get("client_wall_s") or seconds
                total += min(wall, legs[n]["timeout_s"]) / 3600 * legs[n]["rate_hour"]
            if fetch and prefetch:
                total += (fetch.get("wall_s") or 0.0) / 3600 * prefetch["rate_hour"]
            spent[i] = total
    finally:
        left = modal_client.stop_apps(app_name)
        shutil.rmtree(work, ignore_errors=True)
        after = modal_client.billing()
        delta = round(after[0] - before[0], 4) if after else None
        for i, b in zip(ids, books):
            nothing = len(idle.get(i) or []) == len(b["legs"])
            ledger.settle(options.ledger, i, min(spent[i], b["cap"]), delta,
                          f"no container started, {note}" if nothing else note, **settled_fields(
                options, b, legs, out, app_name, before, after, left, fetch, {**(meta or {}), **b.get("meta", {})}))
    entries_out = []
    for e, answer in zip(entries, answers):
        seen = gpu_seen(answer)
        match = gpu_matches(e["requested"], seen)
        if match is False:
            log(f"WARNING asked for {e['requested']}, the container reported {seen}")
        entries_out.append({"gpu": e["requested"], "label": e["label"], "seen": seen, "gpu_matches": match,
                            "result": (answer or {}).get("result"), "answer": answer})
    total_spent = sum(min(spent[i], b["cap"]) for i, b in zip(ids, books))
    summary = {"job": ids[0], "job_id": job_id, "app": app_name, "spent_estimate": round(total_spent, 4), "metered_delta": delta,
               "gpus": [{k: e[k] for k in ("gpu", "seen", "gpu_matches")} for e in entries_out],
               "billed_before": before[1], "billed_after": after[1] if after else None, "left_behind": left,
               "prefetch": fetch}
    (out / "run.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    if left:
        log("WARNING still on Modal: " + "; ".join(left))
    if after and after[1] > before[1]:
        log("WARNING the billed cost rose during the run")
    return {"run_dir": out, "entries": entries_out, "spent": total_spent, "summary": summary, "ids": ids,
            "books": books, "spent_by_book": [min(spent[i], b["cap"]) for i, b in zip(ids, books)]}


def settled_fields(options, book, legs, out, app_name, before, after, left, fetch, meta):
    """What the settle row of one booking records, enough for the cost report without any other file."""
    mine = [legs[n] for n in book["legs"]]
    answers = []
    for leg in mine:
        path = out / leg["label"] / "answer.json"
        answers.append(json.loads(path.read_text(encoding="utf-8")) if path.exists() else {})
    seen = [gpu_seen(a) for a in answers if a]
    sub = book.get("sub")  # one lead of a matrix: its own folder and run name, the run's name as its group
    fields = {"run": f"{out.name}-{sub}" if sub else out.name, "dir": f"{out.name}/{sub}" if sub else out.name,
              "group": out.name if sub else None, "app": app_name,
              "stage": meta.get("stage") or book.get("label"), "gpu": meta.get("gpu") or ",".join(pricing.split_gpu(leg["gpu"])[0] for leg in mine),
              "n": meta.get("n") or pricing.split_gpu(mine[0]["gpu"])[1],
              "pool": options.pool, "paid_from": options.pool, "cap": book["cap"],
              "gpu_seen": seen[0] if seen else None,
              "runtime_s": round(max((a.get("runtime_s") or 0.0 for a in answers), default=0.0), 1),
              "billed_before": before[1], "billed_after": after[1] if after else None, "left_behind": left}
    if fetch and meta.get("volume"):
        fields["fetch_s"] = round(fetch.get("wall_s") or 0.0, 1)
    return {**fields, **{k: v for k, v in meta.items() if k not in ("stage", "gpu", "n")}}


def make_watchdog(spec, options, log, job_id=None):
    """The client's watchdog for one app: its planned deadline is the sum, over the waves of `parallel` entries, of each
    wave's longest timeout."""
    deadline = guard.planned_deadline_s(spec["entries"], spec.get("parallel"))
    return guard.Watchdog(deadline, lambda: modal_client.stop_app_exact(spec["app_name"]), log=log,
                          auto_stop=options.auto_stop, job_id=job_id or spec.get("job_id"),
                          queue_allow_s=spec.get("sched_wait_s") or guard.QUEUE_ALLOW_S)


def stream_modal(spec_path, log_path, options, log):
    """Run modal_side.py in the Modal Python, the whole stream to `log_path`. Only the [bw] and [bench] lines are shown
    unless options.verbose, and none with options.quiet. A watchdog counts from the app's first container and, 120 s past
    the planned deadline, warns and (options.auto_stop) stops the app, then ends the client if it still lives."""
    builder = options.image.get("builder_version")
    inner = (f"{'MODAL_IMAGE_BUILDER_VERSION=' + builder + ' ' if builder else ''}PYTHONUNBUFFERED=1 "
             f"{modal_client.MODAL_PYTHON} {modal_client.host_path(HERE / 'modal_side.py')} "
             f"{modal_client.host_path(spec_path)}")
    started = time.time()
    watchdog = make_watchdog(json.loads(Path(spec_path).read_text(encoding="utf-8")), options, log)
    with open(log_path, "w", encoding="utf-8") as handle:
        proc = subprocess.Popen(modal_client.shell(inner), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                encoding="utf-8", errors="replace")
        stop_app = watchdog.stop

        def stop_and_end():  # the app first, then the client that still waits for it
            stopped = stop_app()
            timer = threading.Timer(60, lambda: proc.poll() is None and proc.kill())
            timer.daemon = True
            timer.start()
            return stopped
        watchdog.stop = stop_and_end
        watchdog.start()
        try:
            for line in proc.stdout:
                handle.write(line)
                handle.flush()
                watchdog.feed(line)
                if not options.quiet and (options.verbose or "[bw]" in line or "[bench" in line or "[benchwarden]" in line):
                    log(line.rstrip())
            proc.wait()
        except KeyboardInterrupt:
            log("interrupted, tearing down")
        finally:
            watchdog.close()
            if watchdog.fired:
                handle.write(f"[benchwarden] watchdog fired, stop: {watchdog.stopped}\n")
            if proc.poll() is None:
                proc.kill()
    return proc.returncode, time.time() - started
