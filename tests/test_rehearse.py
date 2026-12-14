"""rehearse.py: a whole stage's steps, paths and launch command line, run here with no GPU and no Modal account.

The rehearsal stands in for the kit's launch boundary only, so what it pins is the pieces around it: the step list, the
step limits, the kit's own timeout under them, the follower, the result echo, the reading of measure.json, and the cap
arithmetic that refuses a run which cannot finish even one launch.
"""
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]


def rehearse(*args):
    return subprocess.run([sys.executable, str(HERE / "rehearse.py"), *args], capture_output=True, text=True, check=False,
                          timeout=300)


def test_a_one_launch_fit_rehearses_clean_in_the_seconds_a_four_seventy_cap_buys():
    run = rehearse("fit", "--points", "1024x1", "--timeout", "450", "--cap", "4.70")
    assert run.returncode == 0, run.stdout + run.stderr
    assert "rehearsal passed" in run.stdout and "FAIL" not in run.stdout
    assert "| measure-1024x1-1 | 1024x1 |" in run.stdout  # the row a real run is read for
    assert " 68 | 57 |" in run.stdout  # the launch's own seconds, then the time to the end of its first step
    assert "the smallest cap that leaves every launch its own estimate" in run.stdout


def test_the_five_points_of_the_fit_stage_do_not_fit_a_three_dollar_container_and_the_rehearsal_says_so():
    """Two runs killed at a small cap: five launches in 265 s get the 60 s floor, which finishes none of them, and the
    stage's own estimate is over the cap. A paid stage refuses this instead of spending it."""
    run = rehearse("fit", "--timeout", "265", "--cap", "3.0")
    assert run.returncode == 1, run.stdout + run.stderr
    assert "FAIL  every launch's kit window covers what it needs" in run.stdout
    assert "FAIL  $3.00 covers the stage's estimate" in run.stdout
    assert "a paid stage refuses this cap and spends nothing" in run.stdout


def test_the_five_points_rehearse_clean_at_the_cap_that_covers_every_launch():
    """The stage the base `fit` runs: five launches at $15. The runner's own stamped lines have to name all seven steps,
    which a check of two lines a step never could."""
    run = rehearse("fit", "--timeout", "1504", "--cap", "15")
    assert run.returncode == 0, run.stdout + run.stderr
    assert "rehearsal passed" in run.stdout and "FAIL" not in run.stdout
    assert "PASS  every launch's kit window covers what it needs (255 s at the largest)" in run.stdout
    assert "the smallest cap that leaves every launch its own estimate: $14.26" in run.stdout


def test_the_kits_port_pool_is_rehearsed_from_a_checkout(tmp_path):
    """The pool is what the two 8 GPU runs died on, and it needs no GPU and no torch: a fake checkout with the kit's
    ports.py is enough to hold the mode to its own checks."""
    import textwrap
    kit = tmp_path / "kit"
    (kit / "tests/common").mkdir(parents=True)
    (kit / "tests/common/ports.py").write_text(textwrap.dedent("""
        import os
        POOL_FLOOR = 20000
        def ephemeral_floor():
            first = int(open("/proc/sys/net/ipv4/ip_local_port_range").read().split()[0])
            return first
        _next = iter(range(POOL_FLOOR, POOL_FLOOR + 400))
        def free_port():
            return next(_next)
    """))
    run = rehearse("--ports", "--kit", str(kit))
    assert run.returncode == 0, run.stdout + run.stderr
    assert "every port it hands out is inside the pool and below the floor" in run.stdout
    assert "the pool works on this kernel" in run.stdout
    missing = rehearse("--ports", "--kit", str(tmp_path / "nowhere"))
    assert missing.returncode == 1 and "FAIL" in missing.stdout


def test_what_only_an_eight_gpu_run_can_show_is_stated():
    run = rehearse("--what-is-left")
    assert run.returncode == 0
    for named in ("model load across 8 ranks", "kernel compiles", "step times", "NCCL and DeepEP", "image pull"):
        assert named in run.stdout


def test_the_measure_stage_rehearses_its_own_window_too():
    run = rehearse("measure", "--points", "8192x1", "--timeout", "700", "--cap", "8.0")
    assert "measure-8192x1-1" in run.stdout
    assert "rehearsal passed" in run.stdout, run.stdout + run.stderr


def test_the_ab_stage_rehearses_the_run_its_report_and_the_block_it_does_not_give():
    """`ab` runs a subset of the row's points, so the kit's own rule gives no result block: the rehearsal has to read
    result.json, say which points are left out, and keep the report step running after a run that does not pass."""
    run = rehearse("ab", "--points", "4096x1,8192x1", "--gpu", "H200")
    assert run.returncode == 0, run.stdout + run.stderr
    assert "rehearsal passed" in run.stdout and "FAIL" not in run.stdout
    assert "the run and its report are the last two steps" in run.stdout
    assert "a point list that is not the row's own gives no block, and the reason names the points" in run.stdout
    assert "left out" in run.stdout
    assert "16 launches by the kit's own count" in run.stdout


def test_the_full_stage_rehearses_every_point_of_the_row_and_the_block_is_available():
    run = rehearse("full", "--gpu", "H200")
    assert run.returncode == 0, run.stdout + run.stderr
    assert "rehearsal passed" in run.stdout and "FAIL" not in run.stdout
    assert "every point of the row measured, so the manifest's block is available" in run.stdout
    assert "132 launches by the kit's own count" in run.stdout


def test_a_maximum_batch_point_is_refused_for_a_fit():
    run = rehearse("fit", "--points", "1024xmax")
    assert run.returncode != 0
    assert "cannot measure 1024xmax" in run.stderr


def test_the_real_trees_kit_is_checked_when_a_checkout_is_given(tmp_path):
    """The rehearsal's own stand in is replaced by the checkout's trees: a base that lacks a head kit file is refused
    here, before a container exists, with the file named."""
    import subprocess
    repo = tmp_path / "halo"
    (repo / "scripts/benchmarks/reference").mkdir(parents=True)
    (repo / "competition").mkdir()
    for args in (("init", "-q"),):
        subprocess.run(["git", "-C", str(repo), *args], check=True)
    (repo / "scripts/benchmarks/reference/compare.py").write_text("print('kit')\n")
    (repo / "scripts/benchmarks/__init__.py").write_text("")
    (repo / "scripts/__init__.py").write_text("")
    (repo / "scripts/benchmarks/reference/__init__.py").write_text("")
    subprocess.run(["git", "-C", str(repo), "add", "-A"], check=True)
    subprocess.run(["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "base"],
                   check=True)
    (repo / "scripts/benchmarks/reference/host.py").write_text("NULL = None\n")
    subprocess.run(["git", "-C", str(repo), "add", "-A"], check=True)
    subprocess.run(["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "head"],
                   check=True)
    run = rehearse("fit", "--points", "1024x1", "--timeout", "388", "--cap", "4.10",
                   "--repo", str(repo), "--base", "HEAD~1", "--head", "HEAD")
    assert run.returncode == 1
    assert "lacks scripts/benchmarks/reference/host.py" in run.stdout
