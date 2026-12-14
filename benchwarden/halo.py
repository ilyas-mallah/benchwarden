"""The Halo stages on the engine: run Halo's reference benchmark kit or a layer test inside the Halo image on Modal GPUs.

    benchwarden halo plan                       # cost of every stage on H100, H200, B200, B300
    benchwarden halo layer --gpu H100 ...        # print the plan, spend nothing
    benchwarden halo layer --gpu H100 ... --go   # run it
    benchwarden halo report                      # cost table and "Platforms used" text from the ledger

Stages: smoke, layer, matrix, fit, measure, ab, full (README.md). This module plans a stage and packages a git ref; the
cap, the ledger, the GPU pin, the Modal app and the teardown are the engine's (launcher.run_paid).
"""
import argparse
import datetime
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

from . import cost_report, guard, launcher, ledger, modal_client, paths, pricing

Refusal = launcher.Refusal
DEFAULT_REPO = os.environ.get("HALO_REPO") or "."
DEFAULT_RESULTS = os.environ.get("HALO_MODAL_RESULTS") or "benchwarden-results"
LAYER_TESTS = tuple((os.environ.get("HALO_LAYER_TESTS") or "tests/gpu/kernels/test_nemotron_mamba_mixer.py").split(","))
TOTAL_CAP_USD = float(os.environ.get("HALO_MODAL_TOTAL_CAP") or 200.0)  # the dollars to stay inside, per pool
DEFAULT_ROW = "nemotron-3.5-lightning-sft-ep8"
KIT_DIR = "scripts/benchmarks/reference"
KIT = f"{KIT_DIR}/compare.py"
# The helpers outside the kit's directory that build the base tree, and the kit files a base commit must hold: since the
# competition tip db5cca3f2 the head's kit refuses a base that lacks any of them (`provenance.REQUIRED_KIT_FILES`), and
# `host.py` is the one the old base 2ffbfc15 lacks, so a run planned against it never starts a launch.
KIT_HELPERS = ("tests/common/equivalence/revisions.py", "tests/common/ports.py", "tests/common/repo.py")
HOPPER_IMAGE = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
BLACKWELL_IMAGE = "public.ecr.aws/whitecircle/halo:blackwell-1.3.0"
BUILDER_VERSION = "2025.06"

# https://modal.com/pricing 2026-12-01, per second times 3600. The plan table shows them beside the account's rates.
LIST_RATES = {"gpu": {"T4": 0.59, "H100": 4.29, "H200": 4.99, "B200": 7.49, "B300": 8.99},
              "cpu_core": 0.0473, "mem_gib": 0.008}
GPUS = ("H100", "H200", "B200", "B300")
IMAGES = {"T4": HOPPER_IMAGE, "H100": HOPPER_IMAGE, "H200": HOPPER_IMAGE, "B200": BLACKWELL_IMAGE,
          "B300": BLACKWELL_IMAGE}
# Minutes of one measured launch on this GPU type: guesses (8 + 110 launches = 4 h on H100 and 3.2 h on B300).
# Replace them with the numbers of your first real `fit` stage.
# What a launch costs, until one real `fit` reports its own numbers. The kit's own measurement of this row on 8 x B300 is
# 68 s per launch at 4,096 tokens, 25 steps each, so a launch is a model load plus its steps, and the first launch of a
# fresh container adds 35 to 90 s of kernel compiles. The model and the data sit on the Volume, so nothing of the download
# is billed here: FIXED_MIN used to charge 8 minutes for a download that a CPU container now does. Every figure is a guess
# until a `fit` prints `time_to_first_step_s`.
LOAD_MIN = {"T4": 1.6, "H100": 1.2, "H200": 2.6, "B200": 1.1, "B300": 1.0}  # one launch's load, page cache warm
COLD_MIN = 3.0  # the kernel compiles the first launch of a container pays; 3.0 and the H200 load of 2.6 are measured: a warm launch took 125 to 140 s to its first step, the first launch of a fresh container 239 s
TOKENS_PER_S_PER_GPU = 9700  # the kit's measured rate for this row at 4,096 tokens, batch 1
STEPS_PER_LAUNCH = 25  # rows.yaml `steps`: a step-time row's launches
MAX_BATCH_PROBE = 6  # rows.yaml `max_batch_probe`: launches the search for a `batch: max` point may spend
# The kit discards one launch of each side before a training row's first measured launch of every point (`warm_up:
# point`, ``launching.resolve_warm_up``), since each new length meets a first-use kernel compile, so a `run` over N
# points pays 2N launches before it measures anything.
WARM_UPS_PER_POINT = 2
PREAMBLE_MIN = 1.0  # container start, the tree install, env and portrange: 5 s measured, 1 min allowed
PREAMBLE_S = 15  # the same in seconds, for the per launch budget
KIT_STOP_GRACE_S = 60  # the kit stops a launch that runs long, writes what it has, and prints the end of its log
# Rows whose launches are priced from the row and from launches seen on 8 x B300, not from the generic guess above:
# `compare.py run` takes the row's own step count and the point's batch. ROW_LAUNCH_S maps (row, (tokens, batch)) to the
# wall seconds of one launch per side, {"base": s, "head": s}, as you measured them; none ship with the package, so every
# stage is priced from the generic guess above until you add yours.
ROW_STEPS = {"mistral-small-4-offline-grpo-ep8": 100}
ROW_LAUNCH_S = {}
ROW_MARGIN = 1.2  # the step limit and the container timeout cover every launch of the row at this factor
REPORT_S = 60  # the `report` step after `run`
PLATFORM_MIN = 5.0  # the platform stage: probes and one short fit launch inside one 8 GPU container
PLATFORM_DIR = "competition/notes/modal8"  # probe.py and sysinfo.sh, committed in the Halo tree under test
LAYER_MIN = 20.0  # two real layer runs took 5.7 and 6.5 minutes of container time
SMOKE_MIN = 12.0
SWEEP = [(s, b) for s in (1024, 2048, 4096, 8192, 16384, 32768) for b in (1, "max")]
MAX_BATCH_TOKENS = 49152
FIT_POINTS = "1024x1,8192x1,32768x1,16384x3,8192x6"
HEAVY = 1.5  # suggested cap over the estimate
FREE_CREDIT_USD = 30.0  # Modal Starter plan's monthly credit, applies to smoke only

# The persistent Volume (v2) that holds the Hugging Face cache, the pattern of Halo's own Modal guide (human-docs/modal.md).
VOLUME_NAME = "halo-runs"
VOLUME_MOUNT = "/mnt/halo"
VOLUME_STAGES = ("fit", "measure", "ab", "full", "platform")  # on by default, layer takes it with --volume
FETCH_CPU, FETCH_MEM_GIB = 8, 32  # the CPU container that fills the Volume, so no GPU is billed for the download
FETCH_CAP_USD = 0.6  # its hard cap, inside the run's cap
FETCH_MIN = 12.0  # a cold fill of 66 GB, a guess until measured
MATRIX_PARALLEL = 6
MATRIX_LEADS_MAX = 12


# Plan

def parse_points(text):
    """`<seq>x<batch>` points, where a batch is a number or the kit's own `max` (`rows.yaml`'s `batch: max`, whose key is
    `1024xmax`), so the sequence and the batch are split at the first x and not at every one."""
    points = []
    for part in text.split(","):
        seq, _, batch = part.strip().lower().partition("x")
        if not seq.isdigit() or not batch or (batch != "max" and not batch.isdigit()):
            raise Refusal(f"a point is <seq>x<batch>, with a batch that is a number or max, got {part.strip()!r}")
        points.append((int(seq), "max" if batch == "max" else int(batch)))
    return points


def check_points(stage, points):
    """`measure` launches one fixed batch (`compare.py measure --point`), so a `batch: max` point is refused here rather
    than by the kit inside a container that is already paid for: `run` is what finds the batch that fits."""
    if stage not in ("fit", "measure"):
        return
    named = [f"{seq}x{batch}" for seq, batch in points if batch == "max"]
    if named:
        raise Refusal(f"measure launches one fixed batch, so it cannot measure {', '.join(named)}: give the batch `run` "
                      "found to fit, not `max`")


def launches(stage, points, repeats):
    """Measured launches plus the warm-ups and probes of one stage, as the kit counts them: ``launch_count`` for the
    measured pairs and the largest-batch probes, and one discarded launch of each side per point for a training row's
    ``warm_up: point``."""
    if stage in ("fit", "measure"):
        return len(points) * repeats
    if stage in ("ab", "full"):
        probes = MAX_BATCH_PROBE * sum(1 for _, b in points if b == "max")
        return len(points) * 2 * repeats + probes + WARM_UPS_PER_POINT * len(points)
    return 0


def row_launch_seconds(row, stage, points, repeats):
    """Seconds of every launch `compare.py run` makes for a row with measured launches, in order: per point one warm-up
    of each side, then `repeats` launches of each side. None when the row or a point has no measured launch."""
    if stage not in ("ab", "full") or not points or any((row, tuple(p)) not in ROW_LAUNCH_S for p in points):
        return None
    out = []
    for p in points:
        seen = ROW_LAUNCH_S[(row, tuple(p))]
        out += [seen["base"], seen["head"]] * (1 + repeats)
    return out


def required_timeout_s(launch_s):
    """The container timeout at which `steps.py` still has every launch, with ROW_MARGIN, the preamble and the report
    inside its deadline (the timeout less its own margin of 15 percent, at most 300 s)."""
    need = math.ceil(sum(launch_s) * ROW_MARGIN) + PREAMBLE_S + REPORT_S
    timeout = need + 300
    return timeout if 0.15 * timeout >= 300 else math.ceil(need / 0.85)


def launch_minutes(gpu, point, steps=STEPS_PER_LAUNCH):
    """One measured launch: its model load plus `steps` optimizer steps. A `batch: max` point is probed at batch 1 and
    its probes are counted by :func:`launches`."""
    seq, batch = point
    per_step_tokens = seq * (1 if batch == "max" else batch)
    return LOAD_MIN[gpu] + steps * per_step_tokens / TOKENS_PER_S_PER_GPU / 60


def stage_minutes(stage, gpu, points, repeats):
    if stage == "smoke":
        return SMOKE_MIN
    if stage == "platform":
        return PLATFORM_MIN
    if stage in ("layer", "matrix"):
        return LAYER_MIN
    if not points:
        return PREAMBLE_MIN + COLD_MIN
    if stage in ("fit", "measure"):
        return PREAMBLE_MIN + COLD_MIN + sum(launch_minutes(gpu, p) for p in points) * repeats
    # `ab` and `full` run every point twice per repeat, plus the largest-batch probes and the warm-up launches, so the
    # launch count of `launches` is charged at the mean launch of this point list.
    mean = sum(launch_minutes(gpu, (p[0], 1)) for p in points) / len(points)
    return PREAMBLE_MIN + COLD_MIN + launches(stage, points, repeats) * mean


def first_launch_seconds(gpu, point):
    """What the first launch of a container needs: its load and steps, plus the kernel compiles only a fresh container
    pays."""
    return (launch_minutes(gpu, point) + COLD_MIN) * 60


def launch_needs(gpu, points, repeats):
    """Each launch's own estimate in seconds, in the order the stage runs them, and the first of a container carrying the
    kernel compiles only it pays."""
    needs = [launch_minutes(gpu, p) * 60 for p in points for _ in range(repeats)]
    if needs:
        needs[0] += COLD_MIN * 60
    return needs


def launch_windows(timeout_s, gpu, points, repeats):
    """Per launch, in order: `(the step's limit, the kit's own --timeout)`. Every launch keeps its own estimate plus
    KIT_STOP_GRACE_S before the step's limit, so a launch that runs its normal length is never stopped by the kit and a
    launch that runs long reports itself instead of being killed with nothing collected. What is left over is spread over
    the launches rather than handed to the first, so one slow load does not cost the launches behind it."""
    floors = [math.ceil(need) + KIT_STOP_GRACE_S for need in launch_needs(gpu, points, repeats)]
    if not floors:
        return []
    room = max(60, timeout_s - launcher.margin_s(timeout_s) - PREAMBLE_S)
    spare = max(0, int(room) - sum(floors)) // len(floors)
    windows, left = [], int(room)
    for floor in floors:
        share = max(60, min(floor + spare, int(left)))
        windows.append((share, max(30, share - KIT_STOP_GRACE_S)))
        left -= share
    return windows


def short_launches(gpu, points, repeats, windows):
    """The launches a cap starves: `(its number, the kit's seconds, the seconds that launch needs)`. A launch the kit is
    told to stop inside its own estimate is a launch whose load and steps are paid for and thrown away."""
    needs = launch_needs(gpu, points, repeats)
    return [(i + 1, window[1], need) for i, (window, need) in enumerate(zip(windows, needs)) if window[1] < need]


def cap_for_launches(stage, gpu, rates, points, repeats, fill_usd, cpu=None, mem_gib=None):
    """The smallest cap at which the kit's window covers every launch's own estimate, by bisection over the same
    arithmetic a paid run refuses on. 0 for a stage that has no launches."""
    if not launch_needs(gpu, points, repeats):
        return 0.0
    hour = costs(stage, gpu, rates, points, repeats, cpu, mem_gib)["rate_hour"]

    def covered(cap):
        timeout_s = pricing.timeout_for(cap - fill_usd, hour)
        return not short_launches(gpu, points, repeats, launch_windows(timeout_s, gpu, points, repeats))

    lo, hi = fill_usd, fill_usd + 1.0
    while not covered(hi):
        if hi > 10_000:
            return math.inf
        hi *= 2
    for _ in range(60):
        mid = (lo + hi) / 2
        lo, hi = (lo, mid) if covered(mid) else (mid, hi)
    return hi


def stage_gpus(stage):
    return 1 if stage in ("smoke", "layer", "matrix") else 8


def default_resources(stage):
    return {"smoke": (4, 32), "layer": (8, 64), "matrix": (8, 64)}.get(stage, (32, 256))


def costs(stage, gpu, rates, points, repeats, cpu=None, mem_gib=None, n=None, row=None):
    d_cpu, d_mem = default_resources(stage)
    cpu, mem_gib = cpu or d_cpu, mem_gib or d_mem
    n = n or stage_gpus(stage)
    hour = pricing.container_rate(rates, f"{gpu}:{n}", cpu, mem_gib)
    launch_s = row_launch_seconds(row, stage, points, repeats)
    minutes = stage_minutes(stage, gpu, points, repeats)
    extra = {}
    if launch_s:
        minutes = (PREAMBLE_S + sum(launch_s) + REPORT_S) / 60
        extra = {"launch_s": launch_s, "required_timeout_s": required_timeout_s(launch_s),
                 "steps": ROW_STEPS.get(row)}
    estimate = hour * minutes / 60
    suggested = math.ceil(estimate * HEAVY)
    if launch_s:
        suggested = math.ceil(extra["required_timeout_s"] / 3600 * hour)
    return {"stage": stage, "gpu": gpu, "n": n, "cpu": cpu, "mem_gib": mem_gib, "rate_hour": hour,
            "minutes": minutes, "estimate": estimate, "suggested_cap": suggested, **extra}


STAGE_DEFAULTS = {"fit": (FIT_POINTS, 1), "measure": ("8192x1", 2), "ab": ("4096x1,8192x1", 3),
                  "full": ("all", 3), "platform": ("1024x1", 1), "layer": ("", 1), "matrix": ("", 1), "smoke": ("", 1)}


def stage_points(stage, text):
    default, _ = STAGE_DEFAULTS[stage]
    text = text or default
    if text == "all":
        return list(SWEEP)
    return parse_points(text) if text else []


def plan_table(rates, title):
    lines = [title, "", "| Stage | " + " | ".join(f"{g}" for g in GPUS) + " |", "|---|" + "---:|" * len(GPUS)]
    for stage in ("layer", "fit", "measure", "ab", "full"):
        pts = stage_points(stage, None)
        reps = STAGE_DEFAULTS[stage][1]
        cells = []
        for gpu in GPUS:
            c = costs(stage, gpu, rates, pts, reps)
            cells.append(f"${c['estimate']:.0f} ({c['minutes'] / 60:.1f} h)")
        lines.append(f"| {stage} ({stage_gpus(stage)} GPU) | " + " | ".join(cells) + " |")
    return "\n".join(lines)


# Git packaging

def git(repo, *args, binary=False):
    cmd = ["git", "-c", "safe.directory=*", "-C", str(repo), *args]
    out = subprocess.run(cmd, capture_output=True, check=False)
    if out.returncode:
        raise Refusal(f"git {' '.join(args)} failed in {repo}: {out.stderr.decode(errors='replace').strip()}")
    return out.stdout if binary else out.stdout.decode().strip()


def manifest_base(repo, head):
    text = git(repo, "show", f"{head}:competition/submission.yaml")
    found = re.search(r'^base_commit:\s*"?([0-9a-f]{40})"?', text, re.M)
    if not found:
        raise Refusal("competition/submission.yaml has no base_commit; pass --base")
    return found.group(1)


def required_kit_files(repo, head):
    """Every kit file a base commit must hold for the head's kit to run: the files under the kit's directory in the
    head's tree, the helpers outside it, and the `__init__.py` of every package above them
    (`provenance.REQUIRED_KIT_FILES`, and `kit_files`, which also fingerprints the directory's every entry)."""
    listing = git(repo, "ls-tree", "-r", "--name-only", head, "--", KIT_DIR, *KIT_HELPERS)
    found = {path for path in listing.splitlines() if path and "__pycache__" not in path}
    parents = sorted({path.rsplit("/", 1)[0] for path in (KIT, *KIT_HELPERS)})
    packages = git(repo, "ls-tree", "-r", "--name-only", head, "--", *[f"{parent}/__init__.py" for parent in parents])
    return sorted(found | {path for path in packages.splitlines() if path})


def missing_kit_files(repo, head, base):
    """The kit files of `head` that `base` does not hold, by path. Since the competition tip db5cca3f2 the head's kit
    refuses such a base before its first launch, so a stage planned against it spends a container for nothing."""
    return [path for path in required_kit_files(repo, head)
            if subprocess.run(["git", "-c", "safe.directory=*", "-C", str(repo), "cat-file", "-e", f"{base}:{path}"],
                              capture_output=True, check=False).returncode]


def check_kit(repo, head, base=None):
    """The kit of `head` must be whole at `base` too, and at `head` itself: the base tree is what every launch's data
    and kit fingerprint is read from, and a missing file there is the kit's own refusal, paid for by a container."""
    if base is None:
        base = head
    missing = missing_kit_files(repo, head, base)
    if missing:
        more = f", and {len(missing) - 1} more" if len(missing) > 1 else ""
        raise Refusal(
            f"the base commit {base[:12]} lacks {missing[0]}{more}: the base commit must contain {KIT_DIR} with the "
            "head's kit files and the row's config, else the kit refuses every subcommand that reads a base and every "
            "change between the two commits counts as the head's")


def package(repo, head, base, dest):
    """A tarball of `head`'s tree plus one of a shallow .git holding head and base, real hashes kept."""
    tree = Path(dest) / "tree.tar"
    shallow = Path(dest) / "git.tar"
    with open(tree, "wb") as handle:
        handle.write(git(repo, "archive", "--format=tar", head, binary=True))
    work = Path(tempfile.mkdtemp(prefix="halo-shallow-", dir=dest))
    try:
        git(work, "init", "-q")
        url = repo.resolve().as_uri()
        for commit in dict.fromkeys([head, base] if base else [head]):
            git(work, "fetch", "-q", "--depth=1", url, commit)
        git(work, "update-ref", "HEAD", head)
        with tarfile.open(shallow, "w") as tar:
            tar.add(work / ".git", arcname=".git")
    finally:
        shutil.rmtree(work, ignore_errors=True)
    return tree, shallow


def tree_files(repo, name, head, base, dest):
    """The payload files of one tree, as steps.py reads them."""
    where = Path(dest) / name
    where.mkdir(parents=True)
    tree, shallow = package(repo, head, base, where)
    return {f"trees/{name}/tree.tar": tree.read_bytes(), f"trees/{name}/git.tar": shallow.read_bytes()}


# Steps run inside the container, in /workspace

# The Blackwell image sets `PYTHONPATH=/workspace` for its own Halo 1.3.0 checkout (human-docs/modal.md), and the
# measured tree is installed at the step's workspace. The import is printed first and a `halo` outside the worktree stops
# the job before a launch, so a run never measures the image's copy instead of the commit it names.
HALO_IMPORT_STEP = (
    "python -c 'import os,pathlib,sys; import halo; f = pathlib.Path(halo.__file__).resolve(); "
    "w = pathlib.Path(os.getcwd()).resolve(); print(\"[bw] halo \" + str(f)); print(\"[bw] worktree \" + str(w)); "
    "sys.exit(0 if w in f.parents else 1)'")
ENV_STEP = (HALO_IMPORT_STEP + "; nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv; "
            "python -c 'import torch;print(torch.__version__, torch.cuda.device_count())'; git log -1 --format=%H")
DATA = ("/data/out", "/data/ref", "/data/steps")
# The kit hands the launch's rendezvous a port from a pool that runs from 20000 up to the kernel's ephemeral floor, and
# refuses when that floor is at or below 20000. A Modal container's floor is 16000, so every launch stops before its first
# step. This is the write the kit's own troubleshooting page names, it needs no privilege here (the container is root in
# its own network namespace), and it moves no number: it changes which port the rendezvous takes, nothing that is measured.
PORT_RANGE = "32768 60999"
# The kernel writes the range with a tab between the two numbers, `sysctl` writes a space, so the floor is read by word
# splitting rather than up to a space: a container whose write is refused and whose range is already fine must pass.
PORT_RANGE_STEP = (
    "before=$(cat /proc/sys/net/ipv4/ip_local_port_range); "
    f'sysctl -q -w net.ipv4.ip_local_port_range="{PORT_RANGE}" 2>/dev/null '
    f'|| printf "%s\\n" "{PORT_RANGE}" > /proc/sys/net/ipv4/ip_local_port_range 2>/dev/null; '
    "after=$(cat /proc/sys/net/ipv4/ip_local_port_range); "
    'echo "ephemeral port range $before -> $after, the kit pool runs 20000 to the floor"; '
    'set -- $after; [ "$1" -gt 20000 ]'
)


def compare(args):
    return f"python {KIT} {args}"


def mirrored(cmd, run_dir):
    """`cmd` with its launch log streamed to this step's output. The step's own log is collected only when the step ends,
    so a container killed at its cap leaves nothing behind; this leaves the log in the app's stream instead."""
    return (f"mkdir -p {run_dir}; tail -n +1 -F {run_dir}/launch.log & follower=$!; "
            f"{cmd}; code=$?; kill $follower 2>/dev/null; exit $code")


# One line every 10 s: the GPUs' memory tells the load from the steps when nothing else in the launch log is timed. A one
# second tick, printing every tenth, so stopping it costs a second and not the ten a `sleep 10` at the end of a launch
# wastes.
GPU_WATCH = ("( i=0; while :; do sleep 1; i=$((i + 1)); [ $((i % 10)) -eq 0 ] || continue; "
             "printf '[bw] %s gpu used %s\\n' \"$(date -u +%H:%M:%S)\" "
             "\"$(nvidia-smi --query-gpu=memory.used --format=csv,noheader 2>/dev/null | head -1)\"; done ) & watch=$!; ")


def launch_step(cmd, run_dir, mirror=False):
    """One measured launch, with its `measure.json` echoed on stdout afterwards. A step's log is collected only when the
    step ends, so a container killed at its cap otherwise loses the launches that did finish. With `mirror`, the kit's
    launch log and a 10 s GPU memory line are followed beside the step, which is what a killed run leaves to read."""
    watch = GPU_WATCH if mirror else ""
    follower = f"mkdir -p {run_dir}; tail -n +1 -F {run_dir}/launch.log 2>/dev/null & follower=$!; " if mirror else ""
    kill = "kill $follower $watch 2>/dev/null; " if mirror else ""
    return (f"{follower}{watch}{cmd}; code=$?; {kill}"
            f'echo "[bw] results {run_dir}/measure.json"; cat {run_dir}/measure.json 2>/dev/null; exit $code')


def build_steps(stage, a):
    """The list of container steps for a stage. a: row, head, base, points, repeats, tests, also, gpus, data_root,
    mirror_log."""
    root, out = a.get("data_root") or "/data/ref", a.get("out") or "/data/out"
    steps = [{"name": "env", "cmd": ENV_STEP, "tree": "head", "timeout": 120},
             {"name": "portrange", "cmd": PORT_RANGE_STEP, "timeout": 60}]
    row = a["row"]
    if stage == "smoke":
        steps += [
            {"name": "list", "cmd": compare("list") + " | head -8", "timeout": 120},
            {"name": "show", "cmd": compare(f"show {row}"), "timeout": 120},
            {"name": "base-archive", "cmd": f"git archive {a['base']} -- {KIT} | wc -c", "timeout": 60},
            {"name": "data-1024", "cmd": compare(f"data {row} --seq 1024 --root {root}"), "timeout": 1500},
            {"name": "measure-guard", "cmd": compare(f"measure {row} --point 1024x1 --root {root} --out {out}/m"),
             "timeout": 300, "expect_fail": True},
            {"name": "run-guard", "cmd": compare(f"run {row} --base {a['base']} --points 1024x1 --root {root} "
                                                  f"--out {out}/r"), "timeout": 300, "expect_fail": True},
        ]
    elif stage == "layer":
        trees = ["head"] + (["also"] if a.get("also") else [])
        for tree in trees:
            for i, test in enumerate(a["tests"]):
                steps.append({"name": f"{tree}-{Path(test).stem}", "tree": tree, "timeout": 1500,
                              "cmd": f"MASTER_PORT={29511 + i} python -m torch.distributed.run --nproc_per_node=1 "
                                     f"--master_port={29511 + i} {test}"})
    elif stage == "platform":
        probe = f"{PLATFORM_DIR}/probe.py"
        n = a.get("gpus", 8)
        torchrun = f"python -m torch.distributed.run --nproc_per_node={n} --master_port=29600"
        steps += [
            {"name": "sysinfo", "cmd": f"tr -d '\\r' < {PLATFORM_DIR}/sysinfo.sh | bash", "timeout": 60},
            {"name": "nccl", "timeout": 100,
             "cmd": f"mkdir -p {out}/modal8 && NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=INIT,P2P,SHM,NET,ENV "
                    f"NCCL_DEBUG_FILE={out}/modal8/nccl-debug.%h.%p.log {torchrun} {probe} nccl {out}/modal8"},
            {"name": "deepep", "timeout": 90, "cmd": f"{torchrun} {probe} deepep {out}/modal8"},
        ]
        point = f"{a['points'][0][0]}x{a['points'][0][1]}"
        if n == 8:  # the row trains on 8 ranks, so a smaller container has no fit to run
            run_dir = f"{out}/measure-{point}-1"
            cmd = compare(f"measure {row} --point {point} --root {VOLUME_MOUNT}/ref "
                          f"--out {run_dir} --timeout 3000")
            steps.append({"name": f"measure-{point}-1", "timeout": 3600,
                          "cmd": launch_step(cmd, run_dir, a.get("mirror_log"))})
    elif stage in ("fit", "measure"):
        windows = a.get("windows") or [(2400, 1800)] * (len(a["points"]) * a["repeats"])
        for n, (seq_batch, r) in enumerate([(p, r) for p in a["points"] for r in range(a["repeats"])]):
            point = f"{seq_batch[0]}x{seq_batch[1]}"
            arms = a.get("arms") or []
            label = arms[r] if arms else str(r + 1)
            run_dir = f"{out}/measure-{point}-{label}"
            limit, kit_timeout = windows[n]
            cmd = compare(f"measure {row} --point {point} --root {root} "
                          f"--out {run_dir} --timeout {kit_timeout}")
            step = {"name": f"measure-{point}-{label}", "timeout": limit,
                    "cmd": launch_step(cmd, run_dir, a.get("mirror_log"))}
            if arms:
                step["tree"] = f"arm-{label}"
            steps.append(step)
    else:
        pts = "all" if a["all_points"] else ",".join(f"{s}x{b}" for s, b in a["points"])
        steps += [
            {"name": "run", "timeout": pricing.TIMEOUT_MAX_S,
             "cmd": compare(f"run {row} --base {a['base']} --points {pts} --repeats {a['repeats']} "
                            f"--root {root} --out {out}/run")},
            {"name": "report", "timeout": 300, "cmd": compare(f"report {out}/run") + f" > {out}/report.txt"},
        ]
    return steps


def step_job(stage, steps, timeout_s, volume, shared_caches=True, extra_env=None):
    """The job steps.py runs: the steps, the caches (on the Volume when one is mounted) and what to send back.
    `shared_caches` False keeps the kernel caches per container, which is how a judged rerun starts: a cold cache is the
    number a fixed rerun budget has to hold, so the run that measures that budget turns the sharing off."""
    mount = (volume or {}).get("mount")
    home = f"{mount}/hf" if mount else "/data/hf"
    cache = f"{mount}/cache" if mount else "/data/cache"
    env = {"HF_HOME": home, "HF_DATASETS_CACHE": f"{home}/datasets", "TMPDIR": "/data/tmp", "HALO_DATA_ROOT": "/data",
           "HF_HUB_DISABLE_TELEMETRY": "1"}
    if shared_caches:
        # Kernel compiles are per container unless their caches outlive it: Triton's and Inductor's recompile in every
        # fresh container, and the first launch pays 35 to 90 s for it. On the Volume the next container reads them.
        env |= {"TRITON_CACHE_DIR": f"{cache}/triton", "TORCHINDUCTOR_CACHE_DIR": f"{cache}/inductor",
                "TORCH_EXTENSIONS_DIR": f"{cache}/extensions", "CUDA_CACHE_PATH": f"{cache}/cuda"}
    env |= dict(extra_env or {})
    margin = int(min(300, timeout_s * 0.15))
    return {"program": "steps.py", "stage": stage, "steps": steps, "deadline_s": timeout_s - margin, "env": env,
            "mkdirs": [*DATA, "/data/tmp", home, cache] if shared_caches else [*DATA, "/data/tmp", home],
            "log_dir": "/data/steps",
            "collect": {"dirs": list(DATA), "base": "/", "prefix": "files/", "skip": ["/halo/"]}}


# Volume and model

def model_of(repo, head, row):
    """(model id, revision) of a row, from rows.yaml of the head tree."""
    text = git(repo, "show", f"{head}:scripts/benchmarks/reference/rows.yaml")
    block = re.search(rf"^\s*- id: {re.escape(row)}\s*$(.*?)(?=^\s*- id: |\Z)", text, re.M | re.S)
    found = block and re.search(r"model:\s*\{\s*id:\s*([^,\s}]+)\s*,\s*revision:\s*([0-9a-f]{7,40})", block.group(1))
    if not found:
        raise Refusal(f"rows.yaml of {head[:12]} names no model and revision for row {row}; pass --model-id and "
                      "--model-revision")
    return found.group(1), found.group(2)


def prefetch_spec(volume, job):
    """What launcher.run_paid needs to fill the Volume before the jobs start."""
    return {"name": volume["name"], "mount": volume["mount"], "model_id": volume["model_id"],
            "model_revision": volume["model_revision"], "env": job["env"], "cpu": FETCH_CPU,
            "memory_mib": FETCH_MEM_GIB * 1024, "timeout_s": pricing.timeout_for(FETCH_CAP_USD, volume["rate_hour"]),
            "rate_hour": volume["rate_hour"]}


# Matrix

def parse_lead(text, tests, cap):
    """`label=ref;tests=a.py,b.py;cap=2` (label and ref may be one word). Returns the lead's settings."""
    parts = [x.strip() for x in text.split(";") if x.strip()]
    if not parts:
        raise Refusal("an empty --lead")
    label, _, ref = parts[0].partition("=")
    lead = {"ref": ref or label, "tests": list(tests), "cap": cap,
            "label": re.sub(r"[^a-z0-9]+", "-", label.lower()).strip("-")[:30]}
    if not lead["label"]:
        raise Refusal(f"--lead {text!r} has no usable label")
    for part in parts[1:]:
        key, _, value = part.partition("=")
        if key == "tests" and value:
            lead["tests"] = [t for t in value.split(",") if t]
        elif key == "cap" and value:
            lead["cap"] = float(value)
        else:
            raise Refusal(f"--lead {text!r}: unknown option {part!r}, use tests=a,b or cap=N")
    return lead


def parse_leads(texts, tests, cap):
    leads = [parse_lead(t, tests, cap) for t in texts]
    if not 1 <= len(leads) <= MATRIX_LEADS_MAX:
        raise Refusal(f"matrix takes 1 to {MATRIX_LEADS_MAX} --lead entries, got {len(leads)}")
    labels = [x["label"] for x in leads]
    if len(set(labels)) != len(labels):
        raise Refusal("two leads share a label: " + ", ".join(sorted(x for x in labels if labels.count(x) > 1)))
    return leads


def matrix_table(rows):
    """One markdown table, a row per lead. rows: label, ref, sha, summary (dict or None), spent, cap, error."""
    lines = ["| Lead | Ref | Commit | Steps passed | Failed steps | Container min | Our estimate | Cap |",
             "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        summary = r["summary"] or {}
        steps = [s for s in summary.get("steps", []) if s["name"] != "env"]
        failed = [s["name"] for s in steps if not s["ok"]]
        passed = f"{len(steps) - len(failed)}/{len(steps)}" if steps else "none"
        note = ", ".join(failed) or ("container failed" if r["summary"] is None or summary.get("error") else "none")
        minutes = f"{summary['runtime_s'] / 60:.1f}" if summary.get("runtime_s") is not None else "n/a"
        lines.append(f"| {r['label']} | {r['ref']} | {r['sha'][:8]} | {passed} | {note} | {minutes} | "
                     f"${r['spent']:.2f} | ${r['cap']:.2f} |")
    lines.append(f"| Total ({len(rows)} leads) | | | | | | ${sum(r['spent'] for r in rows):.2f} | "
                 f"${sum(r['cap'] for r in rows):.2f} |")
    return "\n".join(lines)


def render_matrix_plan(leads, c, gpu):
    pin = launcher.modal_gpu(gpu)
    lines = [(f"matrix of {len(leads)} lead{'s' if len(leads) != 1 else ''}, one container each on 1x {pin}, at most "
              f"{min(len(leads), MATRIX_PARALLEL)} at once, image {IMAGES[gpu].split('/')[-1]}"),
             (f"container {c['cpu']} cores, {c['mem_gib']} GiB: ${c['rate_hour']:.2f} an hour all in, "
              f"estimate {c['minutes']:.0f} min = ${c['estimate']:.2f} per lead"),
             "", "| Lead | Ref | Tests | Estimate | Cap | Killed after |", "|---|---|---|---|---|---|"]
    for lead in leads:
        cap = lead["cap"] if lead["cap"] is not None else c["suggested_cap"]
        lines.append(f"| {lead['label']} | {lead['ref']} | {len(lead['tests'])} | ${c['estimate']:.2f} | ${cap:.2f} | "
                     f"{pricing.timeout_for(cap, c['rate_hour']) // 60} min |")
    caps = sum(lead["cap"] if lead["cap"] is not None else c["suggested_cap"] for lead in leads)
    lines.append(f"\nestimate for all {len(leads)}: ${c['estimate'] * len(leads):.2f}, caps add up to ${caps:.2f}")
    return "\n".join(lines)


def run_matrix(a):
    gpu = a.gpu
    if gpu == "T4":
        raise Refusal("T4 is for the smoke stage only")
    if a.volume:
        raise Refusal("matrix leads are layer style jobs and mount no volume")
    leads = parse_leads(a.lead or [], a.tests, a.max_usd)
    for lead in leads:
        lead["sha"] = launcher.resolve(a.repo, lead["ref"])
    rates = pricing.live() or pricing.FALLBACK
    c = costs("matrix", gpu, rates, [], 1, a.cpu, a.memory_gib)
    if a.layer_minutes:
        c["minutes"], c["estimate"] = a.layer_minutes, c["rate_hour"] * a.layer_minutes / 60
    print(render_matrix_plan(leads, c, gpu))
    if not a.go:
        print("\nDry run, nothing started, nothing spent. Add --go and --max-usd N (or cap=N on each --lead) to run it.")
        return 0
    for lead in leads:
        if lead["cap"] is None:
            raise Refusal(f"--go needs --max-usd or cap=N on lead {lead['label']}")
        lead["timeout_s"] = pricing.timeout_for(lead["cap"], c["rate_hour"])
        if c["estimate"] > lead["cap"]:
            raise Refusal(f"the estimate ${c['estimate']:.2f} exceeds the cap ${lead['cap']:.2f} of lead {lead['label']}; "
                          "raise its cap")
        if lead["timeout_s"] < launcher.MIN_SECONDS:
            raise Refusal(f"the cap of lead {lead['label']} buys under two minutes of this container")
    total_cap = sum(lead["cap"] for lead in leads)
    if a.max_total_usd is not None and total_cap > a.max_total_usd:
        raise Refusal(f"the caps add up to ${total_cap:.2f}, above --max-total-usd ${a.max_total_usd:.2f}")

    pool = cost_report.paid_from(f"{now_stamp()}-matrix-{gpu.lower()}", a.results_dir)
    options = options_of(a, c, gpu, pool, total_cap, parallel=min(len(leads), MATRIX_PARALLEL), rates=rates)
    work = Path(tempfile.mkdtemp(prefix="halo-modal-"))
    try:
        legs, books = [], []
        for n, lead in enumerate(leads):
            files = tree_files(a.repo, "head", lead["sha"], None, work / lead["label"])
            steps = build_steps("layer", {"row": a.row, "head": lead["sha"], "base": None, "points": [], "repeats": 1,
                                          "tests": lead["tests"], "also": None, "all_points": False})
            legs.append({"label": lead["label"], "gpu": gpu, "rate_hour": c["rate_hour"], "timeout_s": lead["timeout_s"],
                         "job": step_job("matrix", steps, lead["timeout_s"], None),
                         "payload": launcher.build_payload(files=files)})
            books.append({"cap": lead["cap"], "legs": [n], "label": "matrix", "sub": lead["label"],
                          "meta": {"stage": "matrix", "gpu": gpu, "n": 1, "head": lead["sha"], "base": None,
                                   "estimate": round(c["estimate"], 2)}})
        done = launcher.run_paid(f"matrix-{gpu.lower()}", legs, options, print, books=books)
    finally:
        shutil.rmtree(work, ignore_errors=True)
    out = done["run_dir"]
    rows = []
    for n, lead in enumerate(leads):
        summary = write_summary(out / lead["label"], done["entries"][n], "layer")
        rows.append({"label": lead["label"], "ref": lead["ref"], "sha": lead["sha"], "summary": summary,
                     "spent": min(done["spent_by_book"][n], lead["cap"]), "cap": lead["cap"]})
    table = matrix_table(rows)
    (out / "matrix.md").write_text(table + "\n", encoding="utf-8")
    print("\n" + table)
    return finish_code(done)


def finish_code(done):
    s = done["summary"]
    if s["billed_after"] is not None and s["billed_after"] > s["billed_before"]:
        print("WARNING billed cost rose, the card was charged")
        return 3
    return 0


# What a finished launch's measure.json is read for: the rate the run was made for, and the seconds it took to get
# there, so one run says both the step time and where the launch spent its time. The kit writes the reserved peak and the
# end of the measured window beside the allocated one since the competition tip db5cca3f2.
MEASURE_KEYS = ("point", "unit", "rate", "seconds", "time_to_first_step_s", "time_to_window_s", "step1_loss",
                "last_loss", "peak_mem_allocated_gib", "peak_mem_reserved_gib", "gpu_name")


def measure_rows(folder, sub="files/data/out"):
    """Each launch of a run that finished, from the `measure.json` it left under files/data/out/. A run killed at its cap
    has one row per launch that did finish, which is what a cap decision should be made from."""
    rows = []
    for path in sorted(Path(folder).glob(f"{sub}/*/measure.json")):
        try:
            found = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        rows.append({**{key: found[key] for key in MEASURE_KEYS if key in found}, "launch": path.parent.name})
    return rows


def measure_table(rows, steps=()):
    """One row per launch that finished. `wall` is the step's own seconds, which is what one `measure` costs a rerun that
    has a fixed budget; `launch` is the kit's own count of the launch, and the first step is the load plus its start."""
    if not rows:
        return "no launch finished, so nothing is in a measure.json: the mirrored log says how far it got"
    wall = {s.get("name"): s.get("seconds") or 0 for s in steps}
    lines = ["| Launch | Point | Step wall, s | Launch, s | First step, s | Rate | Step 1 loss | Last loss | Peak GiB |",
             "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for r in rows:
        lines.append(f"| {r['launch']} | {r.get('point')} | {wall.get(r['launch'], 0):.0f} | "
                     f"{r.get('seconds') or 0:.0f} | "
                     f"{r.get('time_to_first_step_s') or 0:.0f} | {r.get('rate') or 0:,.0f} {r.get('unit') or ''} | "
                     f"{r.get('step1_loss') or 0:.4f} | {r.get('last_loss') or 0:.4f} | "
                     f"{r.get('peak_mem_allocated_gib') or 0:.1f} |")
    return "\n".join(lines)


# What a `run`'s result.json is read for: the per point verdict the judges' rule turns on, and whether the run can give
# the result block the manifest carries. The kit prints that block from `compare.py report` only when every point of the
# row was measured, no check failed and the kit matches the base's copy (`judging.result_block_problems`).
def run_result(folder, sub="files/data/out/run/result.json"):
    """The `result.json` a `run` wrote, or None when the step did not finish."""
    try:
        return json.loads((Path(folder) / sub).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def result_block_problems(result):
    """Why a run gives no result block, [] when it gives one, by the kit's own rules: a failed check, a point that fits
    on one side only, a point list that is not the row's own, or a kit file that differs from the base's copy."""
    if result is None:
        return ["no result.json came back: the run step did not finish"]
    verdict = result.get("verdict") or {}
    problems = [f"a check failed: {failure}" for failure in verdict.get("failed", [])]
    if not verdict.get("points_measured"):
        problems.append("no point fits on both sides, so there is no gain")
    if missing := result.get("points_missing"):
        problems.append(f"--points left out {', '.join(missing)}; the result block reports every point of the row")
    if extra := result.get("points_outside_row"):
        problems.append(f"--points added {', '.join(extra)}, which the row does not have")
    if result.get("kit_modified"):
        problems.append("the kit differs from the base commit's copy")
    return problems


def result_table(result):
    """One row per point of a run: whether each side fits, the speedup and whether it clears the noise, and the checks.
    A point only the head fits stays out of the gain, and a point the base fits and the head does not fails the row."""
    if result is None:
        return "no result.json came back: the run step did not finish, so there is no point table and no block"
    lines = ["| Point | Base fits | Head fits | Speedup | Within noise | Checks | Peak base GiB | Peak head GiB |",
             "|---|---|---|---:|---|---|---:|---:|"]
    for p in result.get("points") or []:
        checks = ", ".join(f"{name} {'ok' if c.get('pass') else 'FAIL'}" for name, c in (p.get("checks") or {}).items())
        if p.get("fit_problems"):
            checks = "; ".join(p["fit_problems"])
        speed = "-" if p.get("speedup") is None else f"{p['speedup']:.3f}"
        lines.append(f"| {p.get('point') or p.get('key')} | {'yes' if p.get('base_fits') else 'no'} | "
                     f"{'yes' if p.get('head_fits') else 'no'} | {speed} | "
                     f"{'-' if p.get('within_noise') is None else ('yes' if p['within_noise'] else 'no')} | "
                     f"{checks or '-'} | {_number(p.get('base_peak_allocated_gib'))} | {_number(p.get('head_peak_allocated_gib'))} |")
    gain = (result.get("verdict") or {}).get("gain")
    lines.append(f"\ngain {_number(gain, '.3f')} over {len(result.get('points') or [])} points, "
                 f"{result.get('launches') or 0} launches, repeats {result.get('repeats')}")
    return "\n".join(lines)


def _number(value, spec=".1f"):
    return "-" if value is None else format(value, spec)


def result_summary(result):
    """The part of a run's result.json summary.json keeps, with the reasons the manifest's block is or is not available."""
    return {"present": result is not None,
            "base_commit": (result or {}).get("base_commit"), "head_commit": (result or {}).get("head_commit"),
            "points_complete": (result or {}).get("points_complete"),
            "points_missing": (result or {}).get("points_missing"),
            "points_outside_row": (result or {}).get("points_outside_row"),
            "kit_modified": (result or {}).get("kit_modified"),
            "verdict": (result or {}).get("verdict"),
            "block_problems": result_block_problems(result)}


def write_summary(folder, entry, stage, prefetch=None, result=None):
    """summary.json of a run: the steps' results, the container's GPU as it reported it, the volume fill, each finished
    launch's measure.json, and a `run`'s own result and why it has or has no result block."""
    answer = entry["answer"] or {}
    summary = {**(entry["result"] or {"steps": [], "runtime_s": answer.get("client_wall_s", 0), "stage": stage,
                                       "error": answer.get("error")}),
               "gpu_requested": entry["gpu"], "gpu_seen": entry["seen"], "gpu_matches": entry["gpu_matches"]}
    if prefetch:
        summary["prefetch"] = prefetch
    if result is not None or stage in ("ab", "full"):
        summary["result"] = result_summary(result)
    folder.mkdir(parents=True, exist_ok=True)
    summary["measures"] = measure_rows(folder)
    (folder / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    return summary


# Single stages

def now_stamp():
    return f"{datetime.datetime.now(datetime.timezone.utc):%Y%m%d-%H%M%S}"


def options_of(a, c, gpu, pool, total_cap, free=False, parallel=None, rates=None):
    """The engine's options for a Halo run: the Halo image, its caches, the ledger of the results folder."""
    return launcher.Options(
        max_usd=total_cap, go=True, budget_confirmed=a.budget_confirmed, workspace=a.workspace, caller=a.caller,
        ledger=a.results_dir / "ledger.jsonl",
        limits={"per_caller": a.per_caller_usd, "per_day": a.per_day_usd, "total": a.total_cap},
        image={"registry": IMAGES[gpu], "builder_version": BUILDER_VERSION}, cpu=c["cpu"], memory_gib=c["mem_gib"],
        results=a.results_dir, rates=rates, allow_upgrade=a.allow_upgrade, free=free, disk_gib=512,
        free_credit_usd=FREE_CREDIT_USD, pool=pool, verbose=True, parallel=parallel,
        secrets=[a.hf_secret] if a.hf_secret else [],
        sched_wait_s=int((a.sched_wait_min or 0) * 60),
        auto_stop=guard.settings_of(a)[0], force_rerun=guard.settings_of(a)[1])


def render_plan(c, a, cap, timeout_s, volume=None, allow_upgrade=False):
    n = c["n"]
    pin = launcher.modal_gpu(f"{c['gpu']}:{n}" if n > 1 else c["gpu"], allow_upgrade)
    lines = [f"stage {c['stage']} on {n}x {c['gpu']} (Modal request {pin}), image {IMAGES[c['gpu']].split('/')[-1]}",
             f"container {c['cpu']} cores, {c['mem_gib']} GiB: ${c['rate_hour']:.2f} an hour all in",
             f"estimate {c['minutes']:.0f} min = ${c['estimate']:.2f} (a guess, see LOAD_MIN and COLD_MIN)"]
    if a.get("points"):
        lines.append("points " + ",".join(f"{s}x{b}" for s, b in a["points"]) + f", repeats {a['repeats']}")
    if a.get("cold_cache"):
        lines.append("cold caches: the kernel compiles of every launch are paid here, as a fresh environment pays them")
    if c.get("launch_s"):
        launch_s = c["launch_s"]
        lines.append(f"{len(launch_s)} launches of {c['steps']} steps from measured seconds, sum {sum(launch_s)} s, "
                     f"with {round((ROW_MARGIN - 1) * 100)} percent margin {math.ceil(sum(launch_s) * ROW_MARGIN)} s; "
                     f"timeout needed {c['required_timeout_s']} s")
        if timeout_s is not None:
            deadline = timeout_s - int(min(300, timeout_s * 0.15))
            lines.append(f"step limit of run {deadline - PREAMBLE_S - REPORT_S} s, container timeout {timeout_s} s, "
                         f"{'covers' if timeout_s >= c['required_timeout_s'] else 'DOES NOT COVER'} the launches")
    if a.get("windows"):
        shares = [w[0] for w in a["windows"]]
        kits = [w[1] for w in a["windows"]]
        lines.append(f"{len(shares)} launches, each keeping its own estimate plus {KIT_STOP_GRACE_S} s before its step's "
                     f"limit: limit {min(shares)} to {max(shares)} s, kit --timeout {min(kits)} to {max(kits)} s")
    if volume:
        lines.append(f"volume {volume['name']} (v2, persistent) at {volume['mount']}: a CPU container ({FETCH_CPU} cores, "
                     f"{FETCH_MEM_GIB} GiB, ${volume['rate_hour']:.2f} an hour) fills {volume['model_id']} first, "
                     f"estimate {FETCH_MIN:.0f} min cold = ${volume['rate_hour'] * FETCH_MIN / 60:.2f} (included above), "
                     f"capped at ${FETCH_CAP_USD:.2f}; the volume stays after the run")
    lines.append(f"hard cap ${cap:.2f}: the container is killed after {timeout_s // 60} min "
                 f"(worst case spend ${timeout_s / 3600 * c['rate_hour'] + (FETCH_CAP_USD if volume else 0):.2f})")
    return "\n".join(lines)


def run_stage(a):
    stage = a.stage
    gpu = "T4" if stage == "smoke" else a.gpu
    if stage in ("layer", "fit", "measure", "ab", "full", "platform") and gpu == "T4":
        raise Refusal("T4 is for the smoke stage only")
    use_volume = a.volume if a.volume is not None else stage in VOLUME_STAGES
    if stage == "smoke" and a.volume:
        raise Refusal("smoke runs on the free credit and mounts no volume")
    use_volume = use_volume and stage != "smoke"
    repo = a.repo
    head = launcher.resolve(repo, a.head)
    if a.base:
        base = launcher.resolve(repo, a.base)
    else:
        base = None if stage in ("fit", "measure") else manifest_base(repo, head)
    check_kit(repo, head, base)
    points = stage_points(stage, a.points)
    check_points(stage, points)
    repeats = a.repeats or STAGE_DEFAULTS[stage][1]
    arms = [x.split("=", 1) for x in (a.arm or [])]
    if arms and stage not in ("fit", "measure"):
        raise Refusal("--arm is for fit and measure: one launch of each arm in the same container")
    if arms:
        repeats = len(arms)
    if stage in ("ab", "full") and repeats < 3:
        raise Refusal("compare.py run takes at least 3 repeats, and 5 when the gain is under 5%")
    rates = pricing.live() or pricing.FALLBACK
    c = costs(stage, gpu, rates, points, repeats, a.cpu, a.memory_gib, a.gpu_count if stage == "platform" else None,
              row=a.row)
    if a.layer_minutes and stage in ("layer", "platform"):
        c["minutes"], c["estimate"] = a.layer_minutes, c["rate_hour"] * a.layer_minutes / 60
    if a.estimate_min:  # a guess may raise the estimate; only fewer points or repeats may lower the stage
        c["minutes"] = max(c["minutes"], a.estimate_min)
        c["estimate"] = c["rate_hour"] * c["minutes"] / 60
    volume = None
    if use_volume:
        model_id, revision = (a.model_id, a.model_revision) if a.model_id and a.model_revision else model_of(
            repo, head, a.row)
        volume = {"name": a.volume_name, "mount": VOLUME_MOUNT, "model_id": model_id, "model_revision": revision,
                  "rate_hour": FETCH_CPU * rates["cpu_core"] + FETCH_MEM_GIB * rates["mem_gib"]}
        c["estimate"] += volume["rate_hour"] * FETCH_MIN / 60
    free = stage == "smoke"
    cap = a.max_usd if a.max_usd is not None else (0.5 if free else None)
    if free and cap > 0.5:
        raise Refusal("smoke is capped at $0.50")
    # A suggested cap has to be one the run would accept: 1.5x the estimate can still leave the last launch of a stage
    # inside its own load and steps, which is the waste this stage exists to avoid.
    if stage in ("fit", "measure"):
        c["suggested_cap"] = max(c["suggested_cap"], math.ceil(cap_for_launches(
            stage, gpu, rates, points, repeats, FETCH_CAP_USD if use_volume else 0.0, a.cpu, a.memory_gib)))
    if c.get("launch_s"):
        c["suggested_cap"] = max(c["suggested_cap"], math.ceil(
            c["required_timeout_s"] / 3600 * c["rate_hour"] + (FETCH_CAP_USD if use_volume else 0.0)))
    shown_cap = cap if cap is not None else c["suggested_cap"]
    job_cap = shown_cap - (FETCH_CAP_USD if volume else 0.0)
    if job_cap <= 0:
        raise Refusal(f"the cap ${shown_cap:.2f} does not cover the volume fill's ${FETCH_CAP_USD:.2f}")
    timeout_s = pricing.timeout_for(job_cap, c["rate_hour"])
    windows = launch_windows(timeout_s, gpu, points, repeats) if stage in ("fit", "measure") else []
    print(f"head {head[:12]}  base {base[:12] if base else 'none'}  row {a.row}")
    print(render_plan(c, {"points": points, "repeats": repeats, "windows": windows, "cold_cache": a.cold_cache},
                      shown_cap, timeout_s, volume, a.allow_upgrade))
    if not a.go:
        print(f"\nDry run, nothing started, nothing spent. Add --go{' --max-usd %d' % c['suggested_cap'] if cap is None else ''}"
              " to run it.")
        return 0

    if cap is None:
        raise Refusal("--go needs --max-usd")
    if c["estimate"] > cap:
        raise Refusal(f"the estimate ${c['estimate']:.2f} exceeds the cap ${cap:.2f}; raise --max-usd or run fewer points")
    if timeout_s < launcher.MIN_SECONDS:
        raise Refusal("the cap buys under two minutes of this container")
    if c.get("launch_s") and timeout_s < c["required_timeout_s"]:
        raise Refusal(f"the cap ${cap:.2f} gives a container timeout of {timeout_s} s, the {len(c['launch_s'])} launches "
                      f"need {c['required_timeout_s']} s with {round((ROW_MARGIN - 1) * 100)} percent margin: raise "
                      f"--max-usd to ${c['suggested_cap']}")
    starved = short_launches(gpu, points, repeats, windows)
    if starved:
        number, got, need = starved[0]
        covering = cap_for_launches(stage, gpu, rates, points, repeats, FETCH_CAP_USD if use_volume else 0.0,
                                    a.cpu, a.memory_gib)
        raise Refusal(f"the cap ${cap:.2f} starves {len(starved)} of its {len(windows)} launches: launch {number} gets a "
                      f"kit --timeout of {got} s for a launch estimated at {need:.0f} s, so the kit stops it before its "
                      f"load and steps finish; ${covering:.2f} covers every launch, and fewer --points or repeats need "
                      "less")

    pool = "starter" if free else cost_report.paid_from(f"{now_stamp()}-{stage}-{gpu.lower()}", a.results_dir)
    options = options_of(a, c, gpu, pool, cap, free=free, rates=rates)
    work = Path(tempfile.mkdtemp(prefix="halo-modal-"))
    try:
        files = tree_files(repo, "head", head, base, work)
        for label, ref in arms:
            files.update(tree_files(repo, f"arm-{label}", launcher.resolve(repo, ref), None, work))
        if stage == "layer" and a.also:
            files.update(tree_files(repo, "also", launcher.resolve(repo, a.also), None, work))
        steps = build_steps(stage, {"row": a.row, "head": head, "base": base, "points": points, "repeats": repeats,
                                    "tests": a.tests, "also": a.also, "gpus": a.gpu_count, "windows": windows,
                                    "arms": [label for label, _ in arms],
                                    "data_root": f"{VOLUME_MOUNT}/ref" if use_volume else None,
                                    "mirror_log": a.mirror_log,
                                    "all_points": a.points == "all" or (stage == "full" and not a.points)})
        job = step_job(stage, steps, timeout_s, volume, shared_caches=not a.cold_cache,
                       extra_env=dict(e.split("=", 1) for e in (a.env or [])))
        leg = {"label": "leg", "gpu": f"{gpu}:{c['n']}" if c["n"] > 1 else gpu, "rate_hour": c["rate_hour"],
               "timeout_s": timeout_s, "job": job}
        meta = {"stage": stage, "gpu": gpu, "n": c["n"], "head": head, "base": base, "estimate": round(c["estimate"], 2),
                "volume": volume["name"] if volume else None, "cold_cache": bool(a.cold_cache)}
        done = launcher.run_paid(f"{stage}-{gpu.lower()}", [leg], options, print,
                                 payload=launcher.build_payload(files=files),
                                 books=[{"cap": cap, "legs": [0], "label": stage, "meta": meta}],
                                 prefetch=prefetch_spec(volume, job) if volume else None)
    finally:
        shutil.rmtree(work, ignore_errors=True)
    result = run_result(done["run_dir"]) if stage in ("ab", "full") else None
    summary = write_summary(done["run_dir"], done["entries"][0], stage, done["summary"]["prefetch"], result=result)
    # Each step's own seconds, because the judged rerun's budget is spent on exactly one of them: one cold `measure`.
    steps_done = ", ".join(f"{s['name']}={'ok' if s['ok'] else 'FAILED'} {s.get('seconds') or 0:.0f} s"
                           for s in summary["steps"])
    print(f"steps: {steps_done or 'none ran'}\nresults in {done['run_dir']}")
    if stage in ("ab", "full"):
        print(result_table(result))
        problems = result_block_problems(result)
        if problems:
            print("\nNo result block:\n" + "\n".join(f"- {problem}" for problem in problems))
        else:
            print(f"\nthe result block the manifest carries is in {done['run_dir']}/files/data/out/run/report.txt")
        print()
    print(measure_table(summary["measures"], summary["steps"]))
    print(json.dumps({"run": done["run_dir"].name, "gpu_requested": summary["gpu_requested"],
                      "gpu_seen": summary["gpu_seen"], "spent": round(done["spent"], 2),
                      "metered_delta": done["summary"]["metered_delta"], "left_behind": done["summary"]["left_behind"]},
                     indent=1))
    return finish_code(done)


# Other commands

def report_stage(a):
    rows = cost_report.build_rows(ledger.runs(ledger.read(a.results_dir / "ledger.jsonl")), a.results_dir)
    live = modal_client.billing()
    pool_known = cost_report.pool_since(a.results_dir) is not None
    text = cost_report.cost_table(rows, live[0] if live else None, pool_known)
    text += "\n\n## Platforms used\n\n" + cost_report.platforms_used(rows)
    print(text)
    if a.out:
        a.out.write_text(text + "\n", encoding="utf-8")
    return 0


def status(a):
    print("workspace", modal_client.workspace(), "| billing (metered, billed, credits):", modal_client.billing())
    listed = modal_client.volume_listed(a.volume_name)
    print(f"persistent volume {a.volume_name}:", json.dumps(listed) if listed else "none")
    running = [json.dumps(i) for i in modal_client.apps(launcher.APP_PREFIX) if not modal_client.stopped(i)]
    print("apps running now (status stops nothing, `clean` does):", running or "none")
    return 0


def clean(a):
    target = getattr(a, "app", None)
    if not target and not getattr(a, "all_apps", False):
        print("clean needs --app NAME (the full app name of your run) or --all-apps to stop every caller's app (other tracks' runs too)")
        return 2
    left = modal_client.stop_apps(target or launcher.APP_PREFIX)
    if a.delete_volume:
        left.append(f"volume {a.volume_name} deleted" if modal_client.delete_volume(a.volume_name)
                    else f"volume {a.volume_name} NOT deleted")
    print("left behind:", left or "nothing")
    return 0


def parser():
    p = argparse.ArgumentParser(prog="benchwarden halo", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("stage", choices=["plan", "status", "clean", "report", "smoke", "layer", "matrix", "fit", "measure",
                                     "ab", "full", "platform"])
    p.add_argument("--gpu", default="H100", choices=GPUS + ("T4",))
    p.add_argument("--allow-upgrade", action="store_true",
                   help="let Modal run an H100 request on any H100 class GPU (an H200). Off by default: the request is "
                        "pinned to the named type with `H100!`, because an H200 changes the numbers")
    p.add_argument("--repo", type=paths.native, default=DEFAULT_REPO, help="your Halo checkout (env HALO_REPO)")
    p.add_argument("--head", default="HEAD", help="git ref of the tree to measure")
    p.add_argument("--base", help="git ref of the base (fit and measure default to no base; other stages use "
                                  "base_commit of competition/submission.yaml)")
    p.add_argument("--row", default=DEFAULT_ROW)
    p.add_argument("--points", help="list like 4096x1,8192x1 (full: all)")
    p.add_argument("--repeats", type=int)
    p.add_argument("--tests", nargs="+", default=list(LAYER_TESTS), help="layer, matrix: test scripts (env HALO_LAYER_TESTS)")
    p.add_argument("--arm", action="append", metavar="LABEL=REF",
                   help="fit, measure: one launch of each arm's tree per point, in the same container, so the weights "
                        "load once; --head still names the tree whose kit runs the env step")
    p.add_argument("--also", help="layer: a second ref run after the first in the same container")
    p.add_argument("--lead", action="append", help="matrix: label=ref[;tests=a.py,b.py][;cap=N], once per lead")
    p.add_argument("--max-usd", type=float, help="hard cap of this run (matrix: of each lead), required with --go")
    p.add_argument("--max-total-usd", type=float, help="matrix: refuse when the caps of all leads add up to more")
    p.add_argument("--go", action="store_true", help="really run, which spends credit")
    p.add_argument("--budget-confirmed", action="store_true",
                   help="paid stages: the Modal workspace spend limit is at or below the credit")
    p.add_argument("--workspace", default=os.environ.get("HALO_MODAL_WORKSPACE"),
                   help="paid stages: refuse unless the active Modal workspace is this one (env HALO_MODAL_WORKSPACE)")
    p.add_argument("--hf-secret", help="name of an existing Modal secret that holds HF_TOKEN (default: none)")
    p.add_argument("--volume", action=argparse.BooleanOptionalAction, default=None,
                   help=f"keep the model on the persistent Volume {VOLUME_NAME} (default on for fit, measure, ab, full)")
    p.add_argument("--volume-name", default=VOLUME_NAME)
    p.add_argument("--model-id", help="the model to fill the volume with (default: the row's, from rows.yaml)")
    p.add_argument("--model-revision")
    p.add_argument("--app", help="clean: the full app name of YOUR run, stops that run alone")
    p.add_argument("--all-apps", action="store_true", help="clean: stop EVERY benchwarden app of every caller")
    p.add_argument("--delete-volume", action="store_true", help=f"clean: also delete the persistent volume {VOLUME_NAME}")
    p.add_argument("--out", type=paths.native, help="report: also write the text to this file")
    p.add_argument("--layer-minutes", type=float, help="layer, matrix: your own guess of one job's minutes (default 20)")
    p.add_argument("--estimate-min", type=float,
                   help="any stage: raise the estimate of the container's minutes, which the cap refusal reads. It never "
                        "lowers it: fewer --points or --repeats is what makes a stage smaller")
    p.add_argument("--mirror-log", action="store_true",
                   help="fit, measure, platform: stream the kit's launch log to the step's output, so a container killed "
                        "at its cap still shows how far the launch got")
    p.add_argument("--env", action="append", metavar="KEY=VALUE",
                   help="fit, measure, ab, full: an environment variable the container steps get, such as a path on the Volume")
    p.add_argument("--cold-cache", action="store_true",
                   help="fit, measure: keep the kernel caches per container, like the fresh environment a judged rerun "
                        "starts in, so the recorded wall time is the one a fixed rerun budget has to hold")
    p.add_argument("--gpu-count", type=int, default=8, choices=(2, 4, 8), help="platform: GPUs of the container")
    p.add_argument("--sched-wait-min", type=float,
                   help="give up when no GPU container started within this many minutes (default: wait for ever)")
    guard.add_flags(p)
    p.add_argument("--cpu", type=int)
    p.add_argument("--memory-gib", type=int)
    p.add_argument("--results-dir", type=paths.native, default=DEFAULT_RESULTS, help="ledger and run folders (env HALO_MODAL_RESULTS)")
    p.add_argument("--total-cap", type=float, default=TOTAL_CAP_USD,
                   help="credit the ledger must stay inside, per credit pool (env HALO_MODAL_TOTAL_CAP)")
    p.add_argument("--caller", default=os.environ.get("HALO_MODAL_CALLER") or "halo", help="name booked in the ledger")
    p.add_argument("--per-caller-usd", type=float)
    p.add_argument("--per-day-usd", type=float)
    return p


def main(argv=None):
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    a = parser().parse_args(argv)
    if a.stage == "plan":
        live = pricing.live()
        print(plan_table(live or pricing.FALLBACK, "Account rates" + (" (live)" if live else " (2026-12-01 table)")))
        print()
        print(plan_table(LIST_RATES, "Pricing page rates"))
        print("\nEstimates are guesses: a launch is its model load (LOAD_MIN) plus 25 steps at 9,700 tokens a second, the "
              "first launch of a container adds COLD_MIN, 1 GPU for layer, 8 for the rest.")
        return 0
    if a.stage in ("status", "clean", "report"):
        return {"status": status, "clean": clean, "report": report_stage}[a.stage](a)
    return run_matrix(a) if a.stage == "matrix" else run_stage(a)


if __name__ == "__main__":
    sys.exit(main())
