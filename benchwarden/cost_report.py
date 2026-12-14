"""Cost table and "Platforms used" text of the Modal runs, built from the ledger and each run's summary.json.

Pure functions over files, no Modal call. `benchwarden halo report` prints the result. Facts it settles:

- The credit pool that paid a run. The ledger's old `pool: competition` rows were paid from the Starter credit, so a
  run is Starter unless `<results>/pool.json` names the moment the competition credit landed.
- Concurrent runs share one month meter, so their `metered_delta` rows overlap. A group of overlapping runs counts once.
- A container listed in the whole workspace belongs to other runs. Only the run's own app and volumes count as left behind.
"""
import datetime
import json
from pathlib import Path

APP_PREFIX = "benchwarden-"
LEGACY_APP_PREFIX = "halo-runner-"  # the apps of rows written before the runner joined the engine
POOL_FILE = "pool.json"
GROUP_SLACK_S = 30  # the billing read comes before a run starts, the next one after its teardown
RUN_AFTER_S = 90
UNKNOWN_WALL_S = 180
IMAGES = {"hopper": "public.ecr.aws/whitecircle/halo:hopper-1.3.0",
          "blackwell": "public.ecr.aws/whitecircle/halo:blackwell-1.3.0"}
WHY = {
    "smoke": "checking the whole chain on the cheapest GPU before any larger spend",
    "layer": "Hopper correctness and timing of kernels and layers that a local GPU of another generation cannot run",
    "matrix": "comparing leads side by side, one single GPU container per lead in parallel",
    "fit": "finding which points of the 8 GPU row fit and how long a launch takes",
    "measure": "the judges' measure command, repeated",
    "ab": "base against head, three repeats on the same hardware (the Halo kit) or interleaved in one container",
    "full": "the full 12 point row, once",
    "bakeoff": "timing several implementations of one function against a float64 reference",
}


# Pool

def run_start(run_id):
    """UTC start of a run from its id `YYYYMMDD-HHMMSS-...`."""
    return datetime.datetime.strptime(run_id[:15], "%Y%m%d-%H%M%S").replace(tzinfo=datetime.timezone.utc)


def pool_since(results):
    """The moment the competition credit landed, from `<results>/pool.json` {"competition_credit_since": ISO time}."""
    path = Path(results) / POOL_FILE
    if not path.exists():
        return None
    text = json.loads(path.read_text(encoding="utf-8")).get("competition_credit_since")
    if not text:
        return None
    since = datetime.datetime.fromisoformat(text)
    return since if since.tzinfo else since.replace(tzinfo=datetime.timezone.utc)


def paid_from(run_id, results):
    """`starter` or `competition`: the credit that paid the run. Smoke is always Starter."""
    since = pool_since(results)
    if "-smoke-" in run_id or since is None:
        return "starter"
    return "competition" if run_start(run_id) >= since else "starter"


# Rows

def gpu_count(entry):
    return entry.get("n") or (1 if entry["stage"] in ("smoke", "layer", "matrix") else 8)


def own_leftovers(entry):
    """What the run itself left on Modal: its own app, containers of that app, volumes. Containers listed
    workspace wide (the old `containers still listed: N`) belong to concurrent runs and are dropped."""
    app = entry.get("app") or LEGACY_APP_PREFIX + entry["run"]
    own = []
    for item in entry.get("left_behind", []):
        if item.startswith("containers still listed"):
            continue
        if item.startswith(("containers of ", "app ")):  # `containers of <app>: N`, `app <app> lists N containers`
            if item.startswith((f"containers of {app}:", f"app {app} ")):
                own.append(item)
            continue
        if item.startswith("volume "):
            own.append(item)
            continue
        try:
            described = json.loads(item).get("description")
        except ValueError:
            described = None
        if described == app:
            own.append(f"app {app} still {json.loads(item).get('state')}")
    return own


def summary_of(entry, results):
    path = Path(results) / entry.get("dir", entry["run"]) / "summary.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def build_rows(ledger, results):
    """One dict per ledger entry in start order, with the group of runs whose billing windows overlap."""
    rows = []
    for e in (x for x in ledger if x.get("spent") is not None):  # a job still open has nothing to report yet
        summary = summary_of(e, results)
        prefetch = (summary or {}).get("prefetch") or {"wall_s": e.get("fetch_s")}
        runtime = e["runtime_s"] if e.get("runtime_s") is not None else (summary or {}).get("runtime_s")
        wall = runtime + (prefetch.get("wall_s") or 0) if runtime is not None else None
        start = run_start(e["run"])
        end = start + datetime.timedelta(seconds=(wall if wall is not None else UNKNOWN_WALL_S) + RUN_AFTER_S + (prefetch.get("wall_s") or 0))
        rows.append({"run": e["run"], "stage": e["stage"], "gpu": e["gpu"], "n": gpu_count(e), "head": (e.get("head") or "")[:8],
                     "wall_min": wall / 60 if wall is not None else None, "est": e.get("spent", 0.0),
                     "metered": e.get("metered_delta"), "pool": e.get("paid_from") or paid_from(e["run"], results),
                     "left": own_leftovers(e), "unattributed": any(x.startswith("containers still listed")
                                                                   for x in e.get("left_behind", [])),
                     "start": start - datetime.timedelta(seconds=GROUP_SLACK_S), "end": end, "group": e.get("group"),
                     "volume": bool(e.get("volume")), "fetch_s": e.get("fetch_s") or 0.0})
    mark_groups(rows)
    return rows


def mark_groups(rows):
    """Number the groups of runs that share a billing window. Runs of one ledger `group` (a matrix) are one group."""
    gid, end = 0, None
    for row in sorted(rows, key=lambda r: r["start"]):
        if end is None or row["start"] > end:
            gid, end = gid + 1, row["end"]
        else:
            end = max(end, row["end"])
        row["gid"] = gid
    merged = {}
    for row in rows:
        if row["group"]:
            target = merged.setdefault(row["group"], row["gid"])
            old = row["gid"]
            for other in rows:
                if other["gid"] == old:
                    other["gid"] = target
    sizes = {}
    for row in rows:
        sizes[row["gid"]] = sizes.get(row["gid"], 0) + 1
    for row in rows:
        row["shared"] = sizes[row["gid"]] > 1


def metered_total(rows):
    """Modal's meter over the table: each group of overlapping runs counts once, at its largest delta."""
    best = {}
    for row in rows:
        if row["metered"] is not None:
            best[row["gid"]] = max(best.get(row["gid"], 0.0), row["metered"])
    return sum(best.values())


# Text

def dollars(value):
    return "n/a" if value is None else f"${value:.2f}"


def cost_table(rows, live_metered=None, pool_known=False):
    lines = ["| Run | Stage | GPU | Head | Wall min | Our estimate | Modal metered | Billed from | Left behind (own app) |",
             "|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        wall = "n/a" if r["wall_min"] is None else f"{r['wall_min']:.1f}"
        metered = dollars(r["metered"]) + ("*" if r["shared"] and r["metered"] is not None else "")
        pool = "Starter credit" if r["pool"] == "starter" else "Competition credit"
        lines.append(f"| {r['run']} | {r['stage']} | {r['n']}x {r['gpu']} | {r['head']} | {wall} | {dollars(r['est'])} | "
                     f"{metered} | {pool} | {', '.join(r['left']) or 'none'} |")
    walls = [r["wall_min"] for r in rows if r["wall_min"] is not None]
    lines.append(f"| Total ({len(rows)} runs) | | | | {sum(walls):.1f} | {dollars(sum(r['est'] for r in rows))} | "
                 f"{dollars(metered_total(rows))} | | |")
    by_pool = {}
    for r in rows:
        by_pool[r["pool"]] = by_pool.get(r["pool"], 0.0) + r["est"]
    lines += ["", "Our estimate is the container's runtime times its all in rate (GPUs, cores, memory). "
              "By credit: " + ", ".join(f"{'Starter' if k == 'starter' else 'competition'} {dollars(v)}"
                                         for k, v in sorted(by_pool.items())) + "."]
    if live_metered is not None:
        lines.append(f"Modal's meter for the whole month, read live from `modal billing summary`: {dollars(live_metered)} "
                     "(the table's total is the sum over its runs).")
    if any(r["shared"] for r in rows):
        lines.append("`*` The meter delta covers a time window that other runs shared. Overlapping runs count once in the "
                     "total, at the largest delta.")
    dropped = sum(1 for r in rows if r["unattributed"])
    if dropped:
        lines.append(f"{dropped} rows of the old ledger listed a container of the workspace. Those belong to other "
                     "concurrent runs and are not left behind by the run.")
    if not pool_known:
        lines.append("Every run is Starter credit: `pool.json` in the results folder is absent, so the competition credit "
                     "has not been marked as landed.")
    return "\n".join(lines)


def images_of(rows):
    names = []
    for key, image in IMAGES.items():
        if any(r["gpu"] in (("B200", "B300") if key == "blackwell" else ("T4", "H100", "H200")) for r in rows):
            names.append(image)
    return names


def platforms_used(rows):
    """One paragraph for the writeup's Platforms used section: what ran where, how much and why, plain facts."""
    if not rows:
        return "Modal: no run recorded."
    groups = {}
    for r in rows:
        key = (r["stage"], r["gpu"], r["n"])
        g = groups.setdefault(key, {"runs": 0, "min": 0.0, "est": 0.0})
        g["runs"] += 1
        g["min"] += r["wall_min"] or 0.0
        g["est"] += r["est"]
    parts = []
    for (stage, gpu, n), g in groups.items():
        parts.append(f"{g['runs']} {stage} run{'s' if g['runs'] != 1 else ''} on {n}x {gpu} "
                     f"({g['min']:.1f} container minutes, about ${g['est']:.2f} by our estimate), used for "
                     f"{WHY.get(stage, 'running the benchmark kit')}")
    by_pool = {}
    for r in rows:
        by_pool[r["pool"]] = by_pool.get(r["pool"], 0.0) + r["est"]
    credit = " and ".join(f"${v:.2f} of the {'Starter' if k == 'starter' else 'competition'} credit"
                          for k, v in sorted(by_pool.items()))
    features = [("ephemeral apps, a hard function timeout derived from a dollar cap per run, single use containers, "
                 f"the Halo image imported from its registry ({', '.join(images_of(rows))})")]
    if any(r["volume"] for r in rows):
        features.append("a persistent Volume v2 named halo-runs that keeps the model weights between stages")
    if any(r["stage"] == "matrix" for r in rows):
        features.append("fan out with starmap, one container per lead")
    return ("Modal. A script packages a git ref of the Halo fork, runs the reference benchmark kit or the layer "
            "tests inside Halo's own image on Modal GPUs, and brings the logs and result files back. What ran where: "
            + "; ".join(parts) + f". In total {len(rows)} runs, {sum(r['wall_min'] or 0 for r in rows):.1f} container "
            f"minutes, about ${sum(r['est'] for r in rows):.2f} by our estimate and {dollars(metered_total(rows))} "
            f"as Modal's meter showed it, paid with {credit}. Why Modal: the benchmark row trains on 8 Hopper or Blackwell GPUs, "
            "which a local machine does not have. "
            "Modal features used: " + "; ".join(features) + ". "
            "Not used: Sandboxes, clustered multi node runs, memory snapshots.")
