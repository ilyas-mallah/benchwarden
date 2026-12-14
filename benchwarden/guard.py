"""A paid job runs once: the marker at function entry, the client watchdog, and the clear of a marker.

Why. Modal can run the same input a second time without the client asking: on a lost input or a preempted host the client
re-submits it (up to 8 times, and `retries=0` does not stop that path), and a job whose container ended at its deadline was
seen to start again from its first step, which doubled the metered cost. Two layers hold the line.

1. The marker. The first thing a container function does is `enter(store, job_id, label)`: an atomic "put if absent" of
   `<job id>/<label>` with a start time into a `modal.Dict`. The first entry proceeds. Any later entry of the same key prints
   `[benchwarden] JOB ALREADY STARTED, refusing a second run` and returns at once, running nothing. Only the client's
   explicit `--force-rerun JOBID` clears the markers of a job. A guard that cannot reach its store refuses too (a refused
   start costs seconds, a second run costs the cap).
2. The watchdog. The client knows the planned deadline of its app. `Watchdog` runs beside the stream of the app's output;
   once the app is still alive `grace_s` past that deadline it prints a loud warning and, with `auto_stop`, runs the
   equivalent of `modal app stop` for that app.

This file is standard library only (the Modal Dict is imported lazily), so it ships inside the job's payload and is also
imported by the client and by the offline tests.

    python -m benchwarden.guard --force-rerun JOBID       # clear the markers of a job (runs in the Modal Python)
    python -m benchwarden.guard --show JOBID              # print them
"""
import json
import os
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

DICT_NAME = "benchwarden-job-markers"
ALREADY = "[benchwarden] JOB ALREADY STARTED, refusing a second run"
GRACE_S = 120  # the client stops an app this long after its planned deadline
QUEUE_ALLOW_S = 900  # without --sched-wait-min, the longest the clock waits for a container before it arms anyway


def key(job_id, label):
    return f"{job_id}/{label}"


def utc(ts):
    return datetime.fromtimestamp(ts, timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


# stores: put_if_absent(key, value) -> True when this call created it, get, delete, keys


class MemoryStore:
    """A store in a dict, for tests and for the local runs."""

    def __init__(self):
        self.data = {}
        self.lock = threading.Lock()

    def put_if_absent(self, name, value):
        with self.lock:
            if name in self.data:
                return False
            self.data[name] = value
            return True

    def get(self, name):
        return self.data.get(name)

    def delete(self, name):
        with self.lock:
            return self.data.pop(name, None) is not None

    def keys(self):
        return list(self.data)


class ModalDictStore:
    """The markers in one `modal.Dict`. Its `put(skip_if_exists=True)` is atomic on Modal's side, so two entries that start
    together cannot both win."""

    def __init__(self, name=DICT_NAME, create=True):
        import modal  # only in the Modal Python
        self.dict = modal.Dict.from_name(name, create_if_missing=create)

    def put_if_absent(self, name, value):
        return bool(self.dict.put(name, value, skip_if_exists=True))

    def get(self, name):
        return self.dict.get(name, None)

    def delete(self, name):
        return self.dict.pop(name, None) is not None

    def keys(self):
        return list(self.dict.keys())


# container side


def refusal(name, reason, prior=None):
    """The answer of a refused entry, shaped like the function's own so the client records it without special cases."""
    return {"result": None, "exit": None, "refused": True, "runtime_s": 0.0, "nvidia_smi": "", "files": b"",
            "error": f"{ALREADY} ({name}: {reason})", "first_marker": prior}


def enter(store, job_id, label, now=time.time, log=print, env=None):
    """Take the marker of `job_id/label`. Returns None when this entry is the first and may run, else the refusal answer."""
    env = os.environ if env is None else env
    name = key(job_id, label)
    started = now()
    marker = {"started": started, "started_utc": utc(started), "task_id": env.get("MODAL_TASK_ID"),
              "host": env.get("HOSTNAME")}
    try:
        first = store.put_if_absent(name, marker)
        prior = None if first else store.get(name)
    except Exception as error:  # fail closed: a second run costs the cap, a refused start costs seconds
        log(f"{ALREADY}: the marker store did not answer ({error!r}), running nothing")
        return refusal(name, f"marker store unreachable: {error!r}"[:300])
    if first:
        log(f"[benchwarden] job {name}: marker set at {marker['started_utc']}, this is the first run")
        return None
    when = (prior or {}).get("started_utc", "an unknown time")
    log(f"{ALREADY}")
    log(f"[benchwarden] job {name} was first started at {when} on task {(prior or {}).get('task_id')}; Modal re-ran the "
        f"input (a preempted host or a timed out container). Nothing runs here. `--force-rerun {job_id}` on the client "
        f"clears the marker.")
    return refusal(name, f"first started {when}", prior)


# client side


def clear(store, job_id, labels=()):
    """Remove the markers of a job: the given labels, and every key that starts with `<job id>/`. Returns the names removed."""
    names = {key(job_id, label) for label in labels} | {n for n in store.keys() if n.startswith(job_id + "/")} | {job_id}
    return sorted(n for n in names if store.delete(n))


def planned_deadline_s(entries, width=None):
    """Seconds the app is planned to live once its first container is up: its entries run `width` at a time, each wave
    lasts as long as its longest timeout."""
    timeouts = [int(e["timeout_s"]) for e in entries]
    width = width or len(timeouts) or 1
    return sum(max(timeouts[i:i + width]) for i in range(0, len(timeouts), width))


class Watchdog:
    """Counts from the app's first container and, `grace_s` past the planned deadline, warns loudly and stops the app.

    `feed(line)` reads the app's output: `[bw] started` notes the start of the jobs and `[bw] container up` arms the clock.
    A clock that never saw the container still arms at the start of the jobs plus `queue_allow_s`. `tick()` is one check
    (the thread calls it every `poll_s`), so a test drives it with its own clock. Fires once."""

    def __init__(self, deadline_s, stop, log=print, auto_stop=True, grace_s=GRACE_S, queue_allow_s=QUEUE_ALLOW_S,
                 job_id=None, clock=time.time):
        self.deadline_s, self.stop, self.log, self.auto_stop = deadline_s, stop, log, auto_stop
        self.grace_s, self.queue_allow_s, self.job_id, self.clock = grace_s, queue_allow_s, job_id, clock
        self.started_at = None
        self.up_at = None
        self.fired = False
        self.stopped = None  # what `stop` returned
        self.done = threading.Event()
        self.thread = None

    def feed(self, line):
        if self.up_at is None and "[bw] container up" in line:
            self.up_at = self.clock()
        elif self.started_at is None and "[bw] started" in line:
            self.started_at = self.clock()

    def armed_at(self):
        if self.up_at is not None:
            return self.up_at
        return None if self.started_at is None else self.started_at + self.queue_allow_s

    def limit_at(self):
        armed = self.armed_at()
        return None if armed is None else armed + self.deadline_s + self.grace_s

    def tick(self):
        """True when this check fired the watchdog."""
        limit = self.limit_at()
        if self.fired or limit is None or self.clock() < limit:
            return False
        self.fired = True
        late = self.clock() - (limit - self.grace_s)
        self.log(f"[benchwarden] WARNING WATCHDOG: the app is still running {late:.0f} s past its planned deadline of "
                 f"{self.deadline_s:.0f} s (job {self.job_id}). Modal may have started the job again.")
        if self.auto_stop:
            self.log("[benchwarden] WATCHDOG: stopping the app now (--no-auto-stop turns this off)")
            try:
                self.stopped = self.stop()
            except Exception as error:
                self.stopped = f"stop failed: {error!r}"
                self.log(f"[benchwarden] WATCHDOG: the stop failed ({error!r}); run `modal app stop` for the app by hand")
        else:
            self.log("[benchwarden] WATCHDOG: --no-auto-stop is set, so nothing is stopped; run `modal app stop` for the app")
        return True

    def run(self, poll_s=5):
        while not self.done.wait(poll_s):
            if self.tick():
                return

    def start(self, poll_s=5):
        self.thread = threading.Thread(target=self.run, args=(poll_s,), daemon=True)
        self.thread.start()
        return self

    def close(self):
        self.done.set()


def add_flags(parser):
    """The flags every paid driver takes: `--auto-stop/--no-auto-stop` and `--force-rerun JOBID`."""
    parser.add_argument("--auto-stop", dest="auto_stop", action=_boolean(), default=True,
                        help="stop the app (`modal app stop`) when it is still running 120 s past its planned deadline "
                             "(default on; --no-auto-stop only warns)")
    parser.add_argument("--force-rerun", metavar="JOBID",
                        help="run again under this job id: its markers are cleared first. Without it a job id that Modal "
                             "already started once refuses to run a second time")
    return parser


def _boolean():
    import argparse
    return getattr(argparse, "BooleanOptionalAction")


def settings_of(a):
    """(auto_stop, force_rerun) from a driver's parsed arguments, with the defaults when the driver has no such flags."""
    return bool(getattr(a, "auto_stop", True)), getattr(a, "force_rerun", None) or None


# standalone commands, run in the Modal Python


def main(argv=None):
    import argparse
    p = argparse.ArgumentParser(prog="python -m benchwarden.guard", description=__doc__.split("\n\n")[0])
    p.add_argument("--force-rerun", metavar="JOBID", help="clear the markers of this job")
    p.add_argument("--show", metavar="JOBID", help="print the markers of this job")
    a = p.parse_args(argv)
    if not (a.force_rerun or a.show):
        p.error("give --force-rerun JOBID or --show JOBID")
    import importlib.util
    if importlib.util.find_spec("modal") is None:  # this Python has no Modal: run the same command in the one that has it
        import shlex
        import subprocess
        sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
        from benchwarden import modal_client
        line = f"{modal_client.MODAL_PYTHON} {shlex.quote(modal_client.host_path(__file__))} " + " ".join(
            shlex.quote(x) for x in (argv if argv is not None else sys.argv[1:]))
        return subprocess.run(modal_client.shell(line), check=False).returncode
    store = ModalDictStore()
    if a.show:
        found = {n: store.get(n) for n in store.keys() if n == a.show or n.startswith(a.show + "/")}
        print(json.dumps(found, indent=1) if found else f"no marker for {a.show}")
    if a.force_rerun:
        removed = clear(store, a.force_rerun)
        print(f"cleared {len(removed)} marker(s) of {a.force_rerun}: {', '.join(removed) or 'none existed'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
