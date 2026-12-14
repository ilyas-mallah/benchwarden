"""The Modal side, run only by launcher.py in the Python that has the modal package:

    python modal_side.py <spec.json>

One ephemeral app: it lives as long as this process. Each entry of the spec runs a payload on its own GPU type in its
own container under its own timeout, started together (`parallel` at a time when set). The program inside, coordinator.py
or steps.py, stops before the timeout and sends back what it has. With `prefetch` in the spec, a CPU container first
fills a persistent Volume with a model, and the jobs mount that Volume.
"""
import _thread
import io
import json
import os
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
from pathlib import Path

import modal

SPEC_PATH = os.environ.get("BENCHWARDEN_SPEC") or (sys.argv[1] if len(sys.argv) > 1 else None)
# In the container the spec file is absent and the decoration needs only placeholders.
SPEC = json.loads(Path(SPEC_PATH).read_text(encoding="utf-8")) if SPEC_PATH and Path(SPEC_PATH).is_file() else {
    "app_name": "benchwarden-container", "image": {"registry": "python:3.12-slim"}, "base_gpu": "T4", "cpu": 1,
    "memory_mib": 1024, "timeout_s": 600}
# The container rebuilds this module without the spec and must see the same Modal objects (volume, secrets), so the
# image carries them in an environment variable that the local side sets and the container reads back.
DEPS = json.loads(os.environ.get("BENCHWARDEN_DEPS") or "null") or {"volume": SPEC.get("volume"),
                                                                    "secrets": SPEC.get("secrets", [])}
MAX_FILE = 5 * 2**20  # a result file above this stays in the container, a log keeps its last 5 MiB
MAX_TAR = 250 * 2**20
DIAGNOSTIC_SUFFIXES = {".log", ".json", ".yaml", ".yml", ".txt"}
SKIP_SUFFIXES = {".arrow", ".safetensors", ".ckpt", ".pt", ".pth"}


def make_image(cfg, deps):
    if cfg.get("registry"):
        image = modal.Image.from_registry(cfg["registry"]).entrypoint([])
    else:
        image = modal.Image.debian_slim(python_version=cfg.get("python", "3.12"))
    if cfg.get("pip"):
        image = image.pip_install(*cfg["pip"])
    if deps["volume"] or deps["secrets"]:
        image = image.env({"BENCHWARDEN_DEPS": json.dumps(deps)})
    return image


app = modal.App(SPEC["app_name"])
image = make_image(SPEC["image"], DEPS)
# Lazy: the Volume is created on Modal only when a function mounts it, which the spec decides.
VOLUME = DEPS["volume"]
volume = modal.Volume.from_name((VOLUME or {}).get("name", "benchwarden-data"), create_if_missing=True, version=2)
MOUNTS = {VOLUME["mount"]: volume} if VOLUME else {}


def collect_paths(spec):
    for top in spec["dirs"]:
        for root, dirs, names in os.walk(top):
            dirs[:] = [name for name in dirs if name.lower() not in {"datasets-cache", "checkpoint", "checkpoints"}
                       and not name.lower().startswith(("checkpoint-", "checkpoint_"))]
            for name in names:
                path = Path(root) / name
                if (path.suffix.lower() not in SKIP_SUFFIXES
                        and path.stem.lower() != "checkpoint"
                        and not path.stem.lower().startswith(("checkpoint-", "checkpoint_"))
                        and not any(part in path.as_posix() for part in spec.get("skip", []))
                        and path.is_file()):
                    yield path


def result_files(spec):
    """Keep diagnostics first, with the per-file limit. Spend the remaining archive budget on other files."""
    paths = sorted(collect_paths(spec), key=lambda path: (path.suffix.lower() not in DIAGNOSTIC_SUFFIXES, path))
    total = 0
    cap_reached = False
    for path in paths:
        suffix = path.suffix.lower()
        size, data = path.stat().st_size, None
        if size > MAX_FILE:
            if suffix not in (".log", ".txt"):
                continue
            with path.open("rb") as handle:
                handle.seek(size - MAX_FILE)
                data = handle.read()
            size = len(data)
        if suffix not in DIAGNOSTIC_SUFFIXES and total + size > MAX_TAR:
            if not cap_reached:
                print("[bw] collect: size cap reached at", path, flush=True)
                cap_reached = True
            continue
        total += size
        yield path, data


def collect(spec):
    """A tar.gz of the result and log files named by `spec` {dirs, base, prefix, skip}."""
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        for path, data in result_files(spec):
            info = tarfile.TarInfo(spec.get("prefix", "") + path.relative_to(spec["base"]).as_posix())
            info.mtime = int(path.stat().st_mtime)
            if data is not None:
                info.size = len(data)
                tar.addfile(info, io.BytesIO(data))
            else:
                info.size = path.stat().st_size
                with open(path, "rb") as handle:
                    tar.addfile(info, handle)
    return buf.getvalue()


def guard_enter(payload, member, job_id, label, store=None):
    """The marker, first thing in the function. The container has this file alone, so guard.py is read out of the job's
    payload. Returns None to go on, or the refusal answer to return at once (no job id, no guard in the payload, no store
    or a marker already taken all refuse)."""
    try:
        import importlib.util
        with tarfile.open(fileobj=io.BytesIO(payload), mode="r:*") as tar:
            source = tar.extractfile(member).read()
        path = Path(tempfile.mkdtemp(prefix="bw-guard-")) / "guard.py"
        path.write_bytes(source)
        spec = importlib.util.spec_from_file_location("bw_guard", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        if not job_id or not label:
            raise ValueError("this call carries no job id")
        return module.enter(store or module.ModalDictStore(), job_id, label)
    except Exception as error:
        print(f"[benchwarden] JOB ALREADY STARTED, refusing a second run: the guard could not run ({error!r})", flush=True)
        return {"result": None, "exit": None, "refused": True, "runtime_s": 0.0, "nvidia_smi": "", "files": b"",
                "error": f"guard failed, nothing ran: {error!r}"[:300]}


# Modal re-submits an input on its own when a host is preempted or an input is lost (up to 8 times, whatever `retries` says),
# and a job was seen to start again from its first step after the container's deadline. `retries` is pinned to none here,
# and the real guard is the marker taken first thing in `bench` (guard.py): a second entry of the same job returns at once.
NO_RETRIES = modal.Retries(max_retries=0)


@app.function(image=image, gpu=SPEC["base_gpu"], cpu=SPEC["cpu"], memory=SPEC["memory_mib"],
              ephemeral_disk=SPEC.get("disk_mib"), timeout=int(SPEC["timeout_s"]), single_use_containers=True,
              retries=NO_RETRIES, max_containers=max(1, len(SPEC.get("entries", [1]))),
              volumes=MOUNTS, secrets=[modal.Secret.from_name(n) for n in DEPS["secrets"]])
def bench(payload, job, guard=None):
    start = time.time()
    refused = guard_enter(payload, "bw/guard.py", (guard or {}).get("job_id"), (guard or {}).get("label"))
    if refused:
        return refused
    root = Path(tempfile.mkdtemp(prefix="bw-"))
    with tarfile.open(fileobj=io.BytesIO(payload), mode="r:gz") as tar:
        tar.extractall(root, filter="data")
    job["deadline_s"] = job["deadline_s"] - (time.time() - start)
    (root / "job.json").write_text(json.dumps(job), encoding="utf-8")
    out = root / "out"
    out.mkdir()
    gpu = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,driver_version,clocks.max.sm",
                          "--format=csv,noheader"], capture_output=True, text=True, check=False).stdout.strip()
    try:
        proc = subprocess.run([sys.executable, str(root / "bw" / job.get("program", "coordinator.py")),
                               str(root / "job.json"), str(out / "result.json")], cwd=str(root),
                              timeout=job["deadline_s"] + 60, check=False)
        code = proc.returncode
    except subprocess.TimeoutExpired:
        code = None
    result = json.loads((out / "result.json").read_text(encoding="utf-8")) if (out / "result.json").exists() else None
    if VOLUME:
        volume.commit()
    spec = job.get("collect") or {"dirs": [str(out / "logs")], "base": str(out)}
    return {"result": result, "exit": code, "runtime_s": time.time() - start, "nvidia_smi": gpu, "files": collect(spec)}


def guard_module():
    """guard.py: the package's own copy where this file is imported from the package, the sibling file where it runs as a
    script. In a container it is read from the job's payload instead (`bench`), so this is only the client's copy."""
    try:
        from . import guard
    except ImportError:
        import guard
    return guard


def tree_bytes(path):
    if not Path(path).exists():
        return 0
    return sum(f.lstat().st_size for f in Path(path).rglob("*") if f.is_file() and not f.is_symlink())


@app.function(image=image, cpu=SPEC.get("prefetch", {}).get("cpu", 1), memory=SPEC.get("prefetch", {}).get("memory_mib", 1024),
              volumes=MOUNTS, timeout=int(SPEC.get("prefetch", {}).get("timeout_s", 600)), single_use_containers=True,
              retries=NO_RETRIES, max_containers=1)
def prefetch(cfg):
    """Download the model into the Volume's Hugging Face cache and commit. A warm cache makes it a check of seconds."""
    cache = Path(cfg["env"]["HF_HOME"]) / "hub"
    cache.mkdir(parents=True, exist_ok=True)
    before = tree_bytes(cache)
    code = ("import sys; from huggingface_hub import snapshot_download as d; "
            "print(d(sys.argv[1], revision=sys.argv[2], max_workers=16))")
    start = time.time()
    print(f"[bw] prefetch {cfg['model_id']}@{cfg['model_revision'][:12]} into {cfg['mount']}, cached before: "
          f"{before} bytes", flush=True)
    proc = subprocess.run([sys.executable, "-c", code, cfg["model_id"], cfg["model_revision"]],
                          env={**os.environ, **cfg["env"], "HF_XET_HIGH_PERFORMANCE": "1"}, check=False)
    download_s = time.time() - start
    commit_start = time.time()
    volume.commit()
    info = {"exit": proc.returncode, "download_s": round(download_s, 1), "commit_s": round(time.time() - commit_start, 1),
            "cached_before_bytes": before, "bytes": tree_bytes(cache), "model": cfg["model_id"],
            "revision": cfg["model_revision"]}
    print("[bw] prefetch", json.dumps(info), flush=True)
    return info


def watch_parent():
    """Stop the app when the process that started this one goes away."""
    parent = os.getppid()
    while True:
        time.sleep(2)
        if os.getppid() != parent:
            print("[bw] parent gone, stopping", flush=True)
            _thread.interrupt_main()
            return


def fetch_model(root):
    """Fill the Volume before any job starts. Returns False, with the reason on disk, when the fill failed."""
    began = time.time()
    try:
        info = prefetch.remote(SPEC["prefetch"])
    except Exception as error:
        info = {"exit": None, "error": repr(error)[:500]}
    info["wall_s"] = round(time.time() - began, 1)
    (root / "prefetch.json").write_text(json.dumps(info, indent=1), encoding="utf-8")
    if info.get("exit") != 0:
        print("[bw] prefetch failed, no job was started:", json.dumps(info), flush=True)
    return info.get("exit") == 0


def container_started():
    """True once the app has a container of its own (the job's start, after any wait for GPUs)."""
    code = ("import json,subprocess,sys;o=subprocess.run([sys.executable,'-m','modal','container','list','--app-id',"
            "sys.argv[1],'--json'],capture_output=True,text=True);print(len(json.loads(o.stdout or '[]')))")
    out = subprocess.run([sys.executable, "-c", code, app.app_id], capture_output=True, text=True, check=False)
    return out.stdout.strip() not in ("", "0")


class NoCapacity(RuntimeError):
    """No container of this app ever started, so no GPU time was billed."""


def wait_for_job(call, limit_s):
    """call.get(), but give up when no container started within `limit_s` seconds (0: wait for ever)."""
    waited = time.time()
    started = False
    while True:
        try:
            return call.get(timeout=20)
        except Exception as error:
            if "imeout" not in type(error).__name__:
                raise
        if not started and container_started():
            started = True
            print("[bw] container up", flush=True)
        if limit_s and not started and time.time() - waited > limit_s:
            call.cancel()
            raise NoCapacity(f"no container started within {limit_s} s: Modal had no capacity for {call.object_id}")


def run_entry(entry, call, began):
    out = Path(entry["out_dir"])
    out.mkdir(parents=True, exist_ok=True)
    started = None  # unknown: a call that fails for another reason may have had a container
    try:
        answer = wait_for_job(call, int(SPEC.get("sched_wait_s") or 0))
        started = True
    except NoCapacity as error:
        answer = {"result": None, "exit": None, "error": repr(error)[:1000], "files": b""}
        started = False
    except Exception as error:
        answer = {"result": None, "exit": None, "error": repr(error)[:1000], "files": b""}
    answer["container_started"] = started
    if answer.get("refused"):
        print(f"[benchwarden] {entry['label'] or 'job'}: the container REFUSED, Modal started this job a second time and the "
              f"marker held: {answer.get('error')}. The first execution's output, if it lived, is not in this answer; check "
              f"`modal app logs` and the ledger before any --force-rerun {SPEC.get('job_id')}", flush=True)
    answer["client_wall_s"] = time.time() - began
    files = answer.pop("files", b"")
    if files:
        with tarfile.open(fileobj=io.BytesIO(files), mode="r:gz") as tar:
            tar.extractall(out, filter="data")
    (out / "answer.json").write_text(json.dumps(answer, indent=1), encoding="utf-8")
    print(f"[bw] {entry['label'] or 'job'}: exit {answer.get('exit')}, {answer['client_wall_s']:.0f} s", flush=True)
    return answer.get("result") is not None


def clear_markers_if_forced():
    """`--force-rerun JOBID`: the markers of this run's legs go before anything starts."""
    if not SPEC.get("force_rerun"):
        return
    guard = guard_module()
    removed = guard.clear(guard.ModalDictStore(), SPEC["job_id"], [e["label"] for e in SPEC["entries"]])
    print(f"[benchwarden] --force-rerun {SPEC['job_id']}: cleared {len(removed)} marker(s): {', '.join(removed) or 'none existed'}",
          flush=True)


def main():
    threading.Thread(target=watch_parent, daemon=True).start()
    entries = SPEC["entries"]
    width = SPEC.get("parallel") or len(entries)
    payloads = {}
    ok = True
    with modal.enable_output():
        with app.run():
            clear_markers_if_forced()
            if SPEC.get("prefetch") and not fetch_model(Path(SPEC["out_root"])):
                return 1
            for i in range(0, len(entries), width):
                calls = []
                for entry in entries[i:i + width]:
                    path = entry.get("payload") or SPEC["payload"]
                    payload = payloads.setdefault(path, Path(path).read_bytes())
                    fn = bench.with_options(gpu=entry["gpu"], timeout=int(entry["timeout_s"]))
                    calls.append((entry, time.time(), fn.spawn(payload, entry["job"], entry.get("guard"))))
                    print(f"[bw] started {entry['label'] or 'job'} on {entry['gpu']}, timeout {entry['timeout_s']} s",
                          flush=True)
                for entry, began, call in calls:
                    ok = run_entry(entry, call, began) and ok
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
