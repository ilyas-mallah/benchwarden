"""A spend ledger that many callers can share: reserve the cap before a run, settle after it.

JSON lines, appended under a lock file. An open reservation counts at its full cap, so two callers starting at the same
moment cannot both pass a limit. A `pool` names the credit a job is paid from, and the `total` limit counts only jobs of
the same pool. Rows without a `kind` (an older ledger) count as settled runs of caller `legacy`.
"""
import datetime
import json
import os
import time
import uuid
from contextlib import contextmanager
from pathlib import Path

STALE_LOCK_S = 60


class OverBudget(Exception):
    pass


def today():
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d")


@contextmanager
def locked(path, timeout=30.0):
    """An exclusive lock file next to the ledger, portable across Windows and Linux."""
    lock = Path(str(path) + ".lock")
    lock.parent.mkdir(parents=True, exist_ok=True)
    end = time.time() + timeout
    while True:
        try:
            fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            os.write(fd, str(os.getpid()).encode())
            os.close(fd)
            break
        except FileExistsError:
            try:
                if time.time() - lock.stat().st_mtime > STALE_LOCK_S:
                    lock.unlink()
                    continue
            except FileNotFoundError:
                continue
            if time.time() > end:
                raise TimeoutError(f"ledger lock {lock} held for over {timeout:.0f} s")
            time.sleep(0.02)
    try:
        yield
    finally:
        try:
            lock.unlink()
        except FileNotFoundError:
            pass


def read(path):
    p = Path(path)
    if not p.exists():
        return []
    rows = []
    for line in p.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def jobs(rows):
    """One entry per job: caller, day, cap, pool, spent (None while open), plus every field the settle row carried."""
    out = {}
    for row in rows:
        kind = row.get("kind")
        if kind is None:  # older runner rows: one settled run each
            run = row.get("run", "?")
            day = f"{run[0:4]}-{run[4:6]}-{run[6:8]}" if run[:8].isdigit() else "unknown"
            out[run] = {**row, "caller": row.get("caller", "legacy"), "day": day, "cap": row.get("cap") or 0.0,
                        "spent": row.get("spent") or 0.0, "label": row.get("stage"), "pool": row.get("pool")}
        elif kind == "reserve":
            out[row["job"]] = {**{k: v for k, v in row.items() if k not in ("kind", "at")}, "spent": None,
                               "pool": row.get("pool")}
        elif kind == "settle" and row["job"] in out:
            out[row["job"]].update({k: v for k, v in row.items() if k not in ("kind", "job", "at")})
    return out


def runs(rows):
    """The jobs as flat run records in start order, the input of the cost report."""
    return [{"job": job, **entry, "run": entry.get("run", job)} for job, entry in jobs(rows).items()]


def committed(entry):
    return entry["cap"] if entry["spent"] is None else entry["spent"]


def totals(rows, caller=None, day=None, pool=None):
    """Dollars committed (spent, or the cap while a job is open) for a caller, a day and in total. With a pool the
    total counts that pool's jobs only."""
    by_job = jobs(rows)
    total = sum(committed(e) for e in by_job.values() if pool is None or e["pool"] == pool)
    mine = sum(committed(e) for e in by_job.values() if e["caller"] == caller) if caller else None
    on_day = sum(committed(e) for e in by_job.values() if e["day"] == day) if day else None
    return {"total": total, "caller": mine, "day": on_day,
            "open": sum(1 for e in by_job.values() if e["spent"] is None)}


def open_caps(path, exclude=()):
    """Dollars of the jobs still open (each counts at its cap), minus `exclude` (job ids): what other callers booked
    and have not settled, so a run starting now can count it against the same credit."""
    skip = set(exclude)
    return sum(entry["cap"] or 0.0 for job, entry in jobs(read(path)).items()
               if entry["spent"] is None and job not in skip)


def reserve_all(path, caller, items, limits, pool=None):
    """Book several jobs in one step, or none: `items` is a list of (cap, label). `limits` has per_caller, per_day and
    total (None = no limit). Returns the job ids."""
    day = today()
    need = sum(cap for cap, _ in items)
    with locked(path):
        t = totals(read(path), caller, day, pool)
        checks = (("per_caller", t["caller"], f"caller {caller}"), ("per_day", t["day"], f"day {day}"),
                  ("total", t["total"], f"the ledger{f' ({pool} credit)' if pool else ''}"))
        for key, used, what in checks:
            limit = limits.get(key)
            if limit is not None and used + need > limit + 1e-9:
                raise OverBudget(f"{what} has ${used:.2f} committed, a cap of ${need:.2f} would pass its limit "
                                 f"${limit:.2f}")
        ids = []
        for cap, label in items:
            ids.append(f"{day.replace('-', '')}-{uuid.uuid4().hex[:8]}")
            append(path, {"kind": "reserve", "job": ids[-1], "caller": caller, "day": day, "cap": round(cap, 4),
                          "label": label, "pool": pool, "at": time.time()})
    return ids


def reserve(path, caller, cap, limits, label=None, pool=None):
    """Book `cap` dollars for a new job, or raise OverBudget. Returns the job id."""
    return reserve_all(path, caller, [(cap, label)], limits, pool)[0]


def settle(path, job, spent, metered_delta=None, note=None, **fields):
    """Close a job with what it spent. `fields` (run, stage, gpu, head and so on) are kept on the row."""
    with locked(path):
        append(path, {"kind": "settle", "job": job, "spent": round(spent, 4), "metered_delta": metered_delta,
                      "note": note, "at": time.time(), **fields})


def append(path, row):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as handle:
        handle.write(json.dumps(row) + "\n")


def table(rows, by="caller"):
    """Markdown: committed dollars and job count per caller or per day."""
    groups = {}
    for entry in jobs(rows).values():
        key = entry[by]
        g = groups.setdefault(key, {"jobs": 0, "spent": 0.0, "open": 0})
        g["jobs"] += 1
        g["spent"] += committed(entry)
        g["open"] += entry["spent"] is None
    lines = [f"| {by.capitalize()} | Jobs | Open | Dollars |", "|---|---:|---:|---:|"]
    for key in sorted(groups):
        g = groups[key]
        lines.append(f"| {key} | {g['jobs']} | {g['open']} | {g['spent']:.2f} |")
    total = sum(g["spent"] for g in groups.values())
    lines.append(f"| total | {sum(g['jobs'] for g in groups.values())} | {sum(g['open'] for g in groups.values())} "
                 f"| {total:.2f} |")
    return "\n".join(lines)
