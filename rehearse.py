#!/usr/bin/env python3
"""Rehearse a Halo stage without a GPU, a Modal account or a dollar: python rehearse.py [fit|measure|ab|full] [--points 1024x1]

What it runs is everything of a stage that does not need eight GPUs on Modal: the step list `halo.build_steps` makes, the
job `halo.step_job` makes, the real `steps.py` in a real git tree, the real command line every launch is given, the launch
log follower, the `measure.json` echo, the reading of it and the cap arithmetic. Only the kernel of the launch is stood in
for: a synthetic tree's `compare.py` answers like the kit's at the boundary (prints the same lines, writes a `launch.log`
and a `measure.json` in `build_measurement`'s shape), so a broken path, a flag nobody would accept, a step limit that
cannot finish its launch, a follower that never dies, or a result nobody reads shows up here for free.

It relocates the container's absolute paths (`/data/out`, `/mnt/halo/ref`, ...) to a temporary directory, because `/data`
is the container's, and it stubs `pricing.live` so no Modal call is made. Nothing else is substituted. What it cannot show
is printed at the end: the model load, the kernel compiles, the real step times and the eight rank launch, which only an 8
GPU `fit` can say.

    python rehearse.py                          # the fit stage's default five points in a $3 container
    python rehearse.py fit --points 1024x1 --timeout 388   # what a $4.10 cap buys
    python rehearse.py measure --points 1024x1
    python rehearse.py ab --gpu H200 --points 4096x1    # the base against the head, and the block it gives
    python rehearse.py full --gpu H200                  # every point of the row
    python rehearse.py fit --repo ../halo --base HEAD~1 --head HEAD   # the real trees' kit, not the stand in
    python rehearse.py --keep                   # leave the workspace to read
    python rehearse.py --what-is-left
"""
import argparse
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from benchwarden import halo as hm, pricing  # noqa: E402

ROW = "nemotron-3.5-lightning-sft-ep8"
AT_THREE_DOLLARS = 265  # the container a $3 cap buys, which killed two real `measure` runs
# What the kit's own `compare.py` prints at the boundary, and what `measure` and `run` write: enough of the shape for the
# pieces around the launch to be exercised, and nothing that pretends to be a measurement. `run` writes the result.json
# the manifest's block is built from, with the row's own point list so a subset of it is the kit's own "no block".
STUB_KIT = '''"A stand in for the kit's launch boundary, written by rehearse.py."
import json
import sys
from pathlib import Path

args = sys.argv[1:]
print("[compare] stub kit", " ".join(args), flush=True)
command = args[0]
if command == "measure":
    out = Path(args[args.index("--out") + 1])
    point = args[args.index("--point") + 1]
    timeout = int(args[args.index("--timeout") + 1])
    assert timeout > 0, "--timeout"
    out.mkdir(parents=True, exist_ok=True)
    print(f"[compare] launch log {out}/launch.log", flush=True)
    with open(out / "launch.log", "w") as log:
        log.write(f"[recording] stub launch, timeout {timeout} s\\n")
        log.flush()
    (out / "measure.json").write_text(json.dumps({
        "row": "stub", "point": point, "unit": "tokens per second per GPU", "rate": 9700.0, "seconds": 68.0,
        "time_to_first_step_s": 57.0, "time_to_window_s": 63.0, "step1_loss": 0.9123, "last_step": 25,
        "last_loss": 0.8111, "peak_mem_allocated_gib": 47.4, "peak_mem_reserved_gib": 60.0,
        "batch_digests_sha256": "0", "world_size": 8, "gpu_name": "stub"}))
    print("[compare] stub launch finished", flush=True)
elif command == "run":
    out = Path(args[args.index("--out") + 1])
    selection = args[args.index("--points") + 1]
    repeats = int(args[args.index("--repeats") + 1])
    row_points = ["1024x1", "1024xmax", "2048x1", "2048xmax", "4096x1", "4096xmax", "8192x1", "8192xmax",
                  "16384x1", "16384xmax", "32768x1", "32768xmax"]
    chosen = row_points if selection == "all" else [p for p in selection.split(",")]
    missing = [p for p in row_points if p not in chosen]
    outside = [p for p in chosen if p not in row_points]
    checks = {"batch_digests": {"pass": True}, "step1_loss": {"pass": True}, "loss_band": {"pass": True},
              "loss_mean": {"pass": True}}
    out.mkdir(parents=True, exist_ok=True)
    (out / "result.json").write_text(json.dumps({
        "row": "stub", "unit": "tokens", "repeats": repeats, "launches": len(chosen) * 2 * repeats,
        "base_commit": "0" * 40, "head_commit": "1" * 40, "kit_modified": False,
        "points_complete": not missing, "points_missing": missing, "points_outside_row": outside,
        "points": [{"point": p, "key": p, "base_fits": True, "head_fits": True, "speedup": 1.05,
                    "within_noise": False, "checks": checks, "base_peak_allocated_gib": 47.4,
                    "head_peak_allocated_gib": 47.3} for p in chosen],
        "verdict": {"pass": not missing, "failed": [], "points_measured": len(chosen), "gain": 1.05}}))
    print("[compare] stub run wrote " + str(out / "result.json"), flush=True)
elif command == "report":
    result = json.loads((Path(args[1]) / "result.json").read_text())
    print("[compare] stub report " + result["row"], flush=True)
    print("point  base  head  speedup  checks", flush=True)
    for p in result["points"]:
        print(p["point"], 1.0, 1.05, p["speedup"], "batch_digests ok", flush=True)
    if result["points_missing"]:
        print("No result block: --points left out " + ", ".join(result["points_missing"]), flush=True)
    else:
        print("result:", flush=True)
        print("  value: 1.05", flush=True)
else:
    print("[compare] stub kit does not answer " + command, flush=True)
    sys.exit(2)
'''


def git(repo, *args):
    return subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", "-C", str(repo), *args], check=True,
                          capture_output=True, text=True).stdout.strip()


def synthetic_repo(base):
    """A tiny git repo that answers like the kit where a stage touches it: the kit's path, rows.yaml with the row's
    model, and a launch boundary that writes what the driver reads back."""
    repo = base / "repo"
    kit = repo / hm.KIT
    kit.parent.mkdir(parents=True)
    kit.write_text(STUB_KIT)
    (repo / "competition").mkdir()
    (repo / "halo.py").write_text("x = 1\n")
    git(repo, "init", "-q")
    git(repo, "add", "-A")
    git(repo, "commit", "-qm", "base")
    base_commit = git(repo, "rev-parse", "HEAD")
    (repo / "competition/submission.yaml").write_text(f'base_commit: "{base_commit}"\n')
    (repo / "scripts/benchmarks/reference/rows.yaml").write_text(
        "rows:\n"
        f"  - id: {ROW}\n"
        "    category: step-time\n"
        "    model: {id: nvidia/Stub-30B, revision: a9904d24bcc1d289a1950fa9d2b978c47cf903b9}\n"
        "    dataset: *ultrachat\n")
    git(repo, "add", "-A")
    git(repo, "commit", "-qm", "head")
    return repo, base_commit


def stub_bin(base):
    """The container has `nvidia-smi` on PATH; this machine does not. The env step is a GPU check, and the rehearsal is
    not claiming a GPU, only that the check runs and prints."""
    path = base / "bin"
    path.mkdir()
    smi = path / "nvidia-smi"
    smi.write_text("#!/bin/sh\necho 'stub GPU, 81559 MiB, 000.00.00'\n")
    smi.chmod(0o755)
    return path


def relocate(text, pairs):
    for old, new in pairs:
        text = text.replace(old, new)
    return text


def check(name, ok, detail=""):
    print(("PASS  " if ok else "FAIL  ") + name + (f": {detail}" if detail else ""))
    return bool(ok)


def kit_timeouts(cmd):
    """The `--timeout` the kit is given by one launch step."""
    return [int(part.split()[0].rstrip(";")) for part in cmd.split("--timeout ")[1:]]


def kit_checkout(given):
    """A Halo checkout to read the kit's port pool from: the one named, which must be one, or the ones this machine usually
    holds. A named path that holds no kit is a refusal rather than a quiet fall back to another checkout."""
    if given:
        path = Path(given)
        return path if (path / "tests/common/ports.py").is_file() else None
    for path in [*sorted(Path.home().glob("dev/*")), *sorted(Path.home().glob("work/*")), Path.cwd()]:
        if (path / "tests/common/ports.py").is_file():
            return path
    return None


def rehearse_ports(kit):
    """The kit's own port pool, without a GPU or a launch: `free_port` hands out a port below the kernel's ephemeral floor
    that binds, which is the whole reason the stage moves the port range before it starts a launch. This is the piece the
    two real 8 GPU runs died on, so it is worth proving on the kernel the container runs under."""
    if kit is None:
        print("FAIL  no Halo checkout with tests/common/ports.py here: pass --kit PATH")
        return 1
    sys.path.insert(0, str(kit))
    try:
        from tests.common.ports import POOL_FLOOR, ephemeral_floor, free_port  # noqa: E402
    except Exception as error:  # the kit's own import may need more than this machine has
        print(f"FAIL  {kit}/tests/common/ports.py did not import: {error!r}")
        return 1
    floor = ephemeral_floor()
    print(f"kit {kit}")
    print(f"ephemeral floor {floor}, the kit's pool starts at {POOL_FLOOR}")
    ok = check("the pool has a window to hand ports from", floor > POOL_FLOOR, f"{POOL_FLOOR} to {floor}")
    ports = [free_port() for _ in range(20)]
    ok &= check("every port it hands out is inside the pool and below the floor",
                all(POOL_FLOOR <= p < floor for p in ports), f"{sorted(set(ports))[:6]} ...")
    ok &= check("no port repeats", len(set(ports)) == len(ports), f"{len(set(ports))} of {len(ports)}")
    import socket
    bound = []
    for port in ports:
        with socket.socket() as s:
            try:
                s.bind(("127.0.0.1", port))
                bound.append(port)
            except OSError:
                pass
    ok &= check("every port it hands out binds, the way the rendezvous takes it", len(bound) == len(ports),
                f"{len(bound)} of {len(ports)}")
    print()
    print(("the pool works on this kernel" if ok else "the pool does not work on this kernel") +
          ": a container whose floor is 16000 gets nothing until the stage moves the range")
    return 0 if ok else 1


def main(argv=None):
    parser = argparse.ArgumentParser(prog="rehearse.py", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("stage", nargs="?", default="fit", choices=("fit", "measure", "ab", "full"))
    parser.add_argument("--gpu", default="H100", choices=hm.GPUS, help="the stage is priced and timed on this GPU type")
    parser.add_argument("--points", help=f"default: the stage's ({hm.FIT_POINTS} for fit, all for full)")
    parser.add_argument("--repeats", type=int, default=None,
                        help="launches per point (default: the stage's, 1 for fit and measure, 3 for ab and full)")
    parser.add_argument("--timeout", type=int, default=None,
                        help="the container's seconds, as the cap buys them (default: what the cap buys)")
    parser.add_argument("--cap", type=float, default=None,
                        help="the cap those seconds came from (default: the stage's own suggested cap)")
    parser.add_argument("--cpu", type=int, default=None, help="cores the plan is priced at")
    parser.add_argument("--memory-gib", type=int, default=None)
    parser.add_argument("--repo", help="a Halo checkout: check the real head's kit is whole at the base")
    parser.add_argument("--head", default="HEAD", help="with --repo: the ref measured")
    parser.add_argument("--base", help="with --repo: the ref compared against (default: base_commit of submission.yaml)")
    parser.add_argument("--keep", action="store_true", help="leave the workspace")
    parser.add_argument("--what-is-left", action="store_true", help="print what only an 8 GPU run can show")
    parser.add_argument("--ports", action="store_true",
                        help="only the kit's port pool: does free_port hand out a bindable port under the kernel floor")
    parser.add_argument("--kit", help="a Halo checkout to read the port pool from")
    a = parser.parse_args(argv)
    if a.what_is_left:
        print(WHAT_IS_LEFT)
        return 0
    if a.ports:
        return rehearse_ports(kit_checkout(a.kit))
    pricing.live = lambda: None  # the plan is priced from the table: this script makes no Modal call

    if a.repo:
        base_ref = a.base or hm.manifest_base(a.repo, a.head)
        print(f"real trees: {a.repo}, head {git(a.repo, 'rev-parse', '--short', a.head)}, "
              f"base {git(a.repo, 'rev-parse', '--short', base_ref)}")
        try:
            hm.check_kit(a.repo, a.head, base_ref)
        except hm.Refusal as error:
            print(f"FAIL  the head's kit is whole at the base: {error}")
            return 1
        print(f"PASS  the head's kit is whole at the base: {len(hm.required_kit_files(a.repo, a.head))} kit files, "
              "none missing\n")

    points = hm.stage_points(a.stage, a.points)
    hm.check_points(a.stage, points)
    repeats = a.repeats or hm.STAGE_DEFAULTS[a.stage][1]
    if a.stage in ("ab", "full") and repeats < 3:
        raise SystemExit("compare.py run takes at least 3 repeats, and 5 when the gain is under 5%")
    fill = hm.FETCH_CAP_USD if a.stage in hm.VOLUME_STAGES else 0.0
    c = hm.costs(a.stage, a.gpu, pricing.FALLBACK, points, repeats, a.cpu, a.memory_gib)
    # The cap a dry run prints is the one the run accepts: 1.5x the estimate can still leave the last launch inside its
    # own load and steps, so the rehearsal's default is the raised suggestion `run_stage` makes, not the raw one.
    if a.stage in ("fit", "measure"):
        covering = hm.cap_for_launches(a.stage, a.gpu, pricing.FALLBACK, points, repeats, fill, a.cpu, a.memory_gib)
        c["suggested_cap"] = max(c["suggested_cap"], covering)
    cap = a.cap if a.cap is not None else max(3.0, math.ceil(c["suggested_cap"]))
    timeout = a.timeout if a.timeout is not None else pricing.timeout_for(cap - fill, c["rate_hour"])
    windows = hm.launch_windows(timeout, a.gpu, points, repeats) if a.stage in ("fit", "measure") else []
    work = Path(tempfile.mkdtemp(prefix="halo-rehearse-"))
    pairs = [(old, str(work / name)) for old, name in (("/data/out", "out"), ("/data/ref", "ref"),
                                                       ("/data/steps", "steps"), ("/data/tmp", "tmp"),
                                                       ("/data/cache", "cache"), ("/data/hf", "hf"),
                                                       ("/mnt/halo/ref", "ref"))]
    repo, base = synthetic_repo(work)
    head = git(repo, "rev-parse", "HEAD")
    counted = len(windows) if windows else hm.launches(a.stage, points, repeats)
    print(f"rehearsal of `{a.stage}` on {a.gpu}: row {ROW}, points {', '.join(f'{s}x{b}' for s, b in points)}, "
          f"{counted} launches")
    print(f"the container a ${cap:.2f} cap buys: {timeout} s at the ${c['rate_hour']:.2f} an hour this plan uses")
    print(f"estimate {c['minutes']:.1f} min = ${c['estimate']:.2f} "
          f"(one launch {hm.launch_minutes(a.gpu, points[0]):.1f} min, the first adds {hm.COLD_MIN:.1f} min)\n")

    steps = hm.build_steps(a.stage, {"row": ROW, "head": head, "base": base, "points": points, "repeats": repeats,
                                     "tests": list(hm.LAYER_TESTS), "also": None,
                                     "all_points": a.stage == "full" and a.points in (None, "all"),
                                     "windows": windows, "data_root": str(work / "ref"), "out": str(work / "out"),
                                     "mirror_log": True})
    job = hm.step_job(a.stage, steps, timeout, {"mount": str(work / "halo"), "name": "halo-runs"})
    job["steps"] = [{**step, "cmd": relocate(step["cmd"], pairs)} for step in job["steps"]]
    job["env"] = {**job["env"], "PATH": f"{stub_bin(work)}:{os.environ.get('PATH', '')}"}
    job["mkdirs"] = [relocate(path, pairs) for path in job["mkdirs"]]
    job["log_dir"] = str(work / "steps")
    job["workspace"] = str(work / "ws")
    for path in job["mkdirs"]:
        Path(path).mkdir(parents=True, exist_ok=True)
    root = work / "pkg"
    for name, data in hm.tree_files(repo, "head", head, base, root).items():
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_bytes(data)
    (root / "job.json").write_text(json.dumps(job), encoding="utf-8")

    print("the job's steps, with the container's paths relocated:")
    for step in job["steps"]:
        print(f"  {step['name']:<22} {str(step.get('timeout', '-')) + ' s':>7}  {step['cmd'][:150]}")
    print()
    run = subprocess.run([sys.executable, str(Path(hm.__file__).parent / "steps.py"), str(root / "job.json"),
                          str(work / "result.json")], text=True, capture_output=True, check=False)
    print(run.stdout, end="")
    if run.returncode:
        print(run.stderr, end="")
    result = json.loads((work / "result.json").read_text())
    names = [s["name"] for s in result["steps"]]
    launches = [s for s in job["steps"] if s["name"].startswith("measure")]
    ok = check("steps.py ran the whole job", len(names) == len(job["steps"]), f"{names}")
    ok &= check("every step of it passed", all(s["ok"] for s in result["steps"]),
                f"{[(s['name'], s['code']) for s in result['steps'] if not s['ok']]}")
    ok &= check("the port range step is second, before any launch", names[:2] == ["env", "portrange"], f"{names[:2]}")
    ok &= check("the env step resolves halo into the tree installed here, not the image's copy",
                "import halo" in job["steps"][0]["cmd"] and "worktree" in job["steps"][0]["cmd"],
                "it prints halo.__file__ first and fails when that is outside the worktree")
    ok &= check("the kernel caches outlive the container on the volume",
                all(job["env"][key].startswith(str(work / "halo"))
                    for key in ("TRITON_CACHE_DIR", "TORCHINDUCTOR_CACHE_DIR", "TORCH_EXTENSIONS_DIR", "CUDA_CACHE_PATH")))
    ok &= check("every step left a log", sorted(p.stem for p in (work / "steps").glob("*.log")) == sorted(names))
    stamps = [line for line in run.stdout.splitlines() if line.startswith("[bw] ") and line[5:13].count(":") == 2]
    # One stamped line per step is what the runner writes, plus the job's own start and end lines: a stage of seven steps
    # cannot produce two per step, and the check is that every step is named in one of them.
    named = [name for name in names if any(f"step {name}" in line for line in stamps)]
    ok &= check("the runner's own lines are stamped with the time and name every step",
                len(stamps) >= len(names) and len(named) == len(names),
                f"{len(stamps)} stamped lines for {len(names)} steps, e.g. {stamps[0] if stamps else 'none'}")
    if a.stage in ("fit", "measure"):
        ok &= check("each launch carries its own step limit", [s["timeout"] for s in job["steps"][2:]] ==
                    [w[0] for w in windows],
                    f"{[s['timeout'] for s in job['steps'][2:]]} against {[w[0] for w in windows]}")
        ok &= check("the kit's own --timeout stops it before its step is killed",
                    all(t < w[0] for t, w in zip([kit_timeouts(s["cmd"])[0] for s in launches], windows)),
                    f"kit {[kit_timeouts(s['cmd'])[0] for s in launches]} s, steps {[w[0] for w in windows]} s")
        ok &= check("each launch echoes its measure.json", all("measure.json" in s["cmd"] for s in launches))
        ok &= check("the launch log and a GPU memory line are followed",
                    all("tail -n +1 -F" in s["cmd"] and "nvidia-smi --query-gpu=memory.used" in s["cmd"]
                        for s in launches))
        rows = hm.measure_rows(work, sub="out")
        ok &= check("every finished launch left a row to read", len(rows) == len(launches),
                    f"{[(r['launch'], r.get('time_to_first_step_s')) for r in rows]}")
        ok &= check("a row carries the rate, the step time and the first step",
                    all(r.get("rate") and r.get("time_to_first_step_s") and r.get("seconds") for r in rows))
        print("\n" + hm.measure_table(rows, result["steps"]))
        print()
        # The cap arithmetic a paid stage refuses on, without a Modal call: the estimate against the cap, and every
        # launch's kit window against the seconds that launch's own estimate needs.
        needs = hm.launch_needs(a.gpu, points, repeats)
        starved = hm.short_launches(a.gpu, points, repeats, windows)
        ok &= check(f"every launch's kit window covers what it needs ({max(needs):.0f} s at the largest)", not starved,
                    f"launch {starved[0][0]} would be stopped after {starved[0][1]} s of the {starved[0][2]:.0f} s it "
                    "needs; a paid stage refuses this run instead of starting it" if starved else "")
        ok &= check(f"${cap:.2f} covers the stage's estimate ${c['estimate'] + fill:.2f}",
                    c["estimate"] + fill <= cap, "" if c["estimate"] + fill <= cap
                    else "a paid stage refuses this cap and spends nothing")
        print(f"\nthe smallest cap that leaves every launch its own estimate: "
              f"${hm.cap_for_launches(a.stage, a.gpu, pricing.FALLBACK, points, repeats, fill, a.cpu, a.memory_gib):.2f}, "
              f"against a launch estimate of ${c['estimate'] + fill:.2f}")
    else:
        ok &= check("the run and its report are the last two steps", names[-2:] == ["run", "report"], f"{names[-2:]}")
        drawn = hm.run_result(work, sub="out/run/result.json")
        ok &= check("the run left a result.json with a row per point measured",
                    bool(drawn) and len(drawn.get("points") or []) == len(points),
                    f"{len((drawn or {}).get('points') or [])} of {len(points)}")
        problems = hm.result_block_problems(drawn)
        if (drawn or {}).get("points_missing"):
            ok &= check("a point list that is not the row's own gives no block, and the reason names the points",
                        bool(problems) and "left out" in " ".join(problems), "; ".join(problems))
        else:
            ok &= check("every point of the row measured, so the manifest's block is available", not problems,
                        "; ".join(problems))
        print("\n" + hm.result_table(drawn))
        print(f"\n{hm.launches(a.stage, points, repeats)} launches by the kit's own count "
              f"({len(points)} points, {repeats} repeats, the probes and {hm.WARM_UPS_PER_POINT} warm-ups a point)")
    # Only this run's own launch is looked for: another job of this machine may be running the kit at the same moment,
    # and its process is not this rehearsal's to report.
    running = subprocess.run(["pgrep", "-fa", str(work)], capture_output=True, text=True, check=False).stdout
    followers = "\n".join(line for line in running.splitlines() if "compare.py" in line)
    ok &= check("no follower outlived its step", not followers.strip(), followers.strip())
    if a.keep:
        print(f"\nworkspace {work}")
    else:
        shutil.rmtree(work, ignore_errors=True)
    print("\n" + ("rehearsal passed" if ok else "rehearsal FAILED") + "\n\n" + WHAT_IS_LEFT)
    return 0 if ok else 1


WHAT_IS_LEFT = """\
What this cannot show, and one 8 GPU `fit` must:
  the model load across 8 ranks (67.47 GB on the Volume; the page cache decides whether the second launch pays it again),
  the kernel compiles of the first launch (the kit's own note: 35 to 90 s),
  the 25 step times, the window from step 6, and the loss series the gate reads,
  NCCL and DeepEP on 8 ranks, and 8 ranks' resident memory against the container's RAM,
  the image pull into the container and the scheduling wait before it starts.
A `fit` with `--mirror-log` prints these as they happen: the stamped [bw] lines and their seconds, the kit's launch log,
a GPU memory line every 10 s, and the `measure.json` of every launch that finished."""


if __name__ == "__main__":
    sys.exit(main())
