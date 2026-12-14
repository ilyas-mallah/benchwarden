"""The Halo stages on the engine, with Modal replaced by a stand in: cost and cap arithmetic, refusals, packaging, steps,
the volume, the matrix, the GPU pin."""
import json
import subprocess
import tarfile
from pathlib import Path

import pytest

from benchwarden import halo as hm
from benchwarden import launcher, ledger, modal_client, pricing

RATES = pricing.FALLBACK


def test_full_row_launch_count_matches_the_kit_note():
    # compare.py show: 72 measured launches, up to 36 probes, and one discarded warm-up of each side per point (24),
    # which is launching.resolve_warm_up's "point" for this row.
    assert hm.launches("full", hm.SWEEP, 3) == 132
    assert hm.launches("ab", hm.parse_points("4096x1,8192x1"), 3) == 16
    assert hm.WARM_UPS_PER_POINT == 2 and hm.MAX_BATCH_PROBE == 6


def test_cost_is_gpu_cpu_and_memory_by_the_hour():
    c = hm.costs("layer", "H100", RATES, [], 1)
    assert c["rate_hour"] == pytest.approx(3.95 + 8 * 0.0473 + 64 * 0.008)
    assert c["estimate"] == pytest.approx(c["rate_hour"] * hm.LAYER_MIN / 60)


def test_eight_gpu_stage_scales_the_gpu_part_only():
    one = hm.costs("full", "H100", RATES, hm.SWEEP, 3, cpu=32, mem_gib=256)
    assert one["rate_hour"] == pytest.approx(8 * 3.95 + 32 * 0.0473 + 256 * 0.008)


def test_cap_bounds_the_container_time():
    c = hm.costs("ab", "B300", RATES, hm.parse_points("4096x1,8192x1"), 3)
    t = pricing.timeout_for(30.0, c["rate_hour"])
    assert t / 3600 * c["rate_hour"] <= 30.0
    assert pricing.timeout_for(1e9, c["rate_hour"]) == pricing.TIMEOUT_MAX_S


ROWS_YAML = """rows:
  - id: other-row
    model: {id: other/model, revision: 1234567}

  - id: nemotron-3.5-lightning-sft-ep8
    category: step-time
    model: {id: nvidia/Model-X, revision: a9904d24bcc1d289a1950fa9d2b978c47cf903b9}
    dataset: *ultrachat
"""


def git(repo, *args):
    subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", "-C", str(repo), *args], check=True,
                   capture_output=True)


@pytest.fixture()
def repo(tmp_path):
    r = tmp_path / "repo"
    (r / "scripts/benchmarks/reference").mkdir(parents=True)
    git(r, "init", "-q")
    (r / hm.KIT).write_text("print('kit')\n")
    (r / "scripts/benchmarks/reference/rows.yaml").write_text(ROWS_YAML)
    (r / "tests/common/equivalence").mkdir(parents=True)
    for package in ("scripts", "scripts/benchmarks", "scripts/benchmarks/reference", "tests", "tests/common",
                    "tests/common/equivalence"):
        (r / package / "__init__.py").write_text("")
    (r / "tests/common/ports.py").write_text("POOL_FLOOR = 20000\n")
    (r / "tests/common/repo.py").write_text("")
    (r / "tests/common/equivalence/revisions.py").write_text("")
    (r / "competition").mkdir()
    git(r, "add", "-A")
    git(r, "commit", "-qm", "base")
    base = launcher.resolve(r, "HEAD")
    (r / "competition/submission.yaml").write_text(f'base_commit: "{base}"\n')
    (r / "halo.py").write_text("x = 1\n")
    git(r, "add", "-A")
    git(r, "commit", "-qm", "head")
    return r, base, launcher.resolve(r, "HEAD")


def test_package_keeps_real_hashes_for_head_and_base(repo, tmp_path):
    r, base, head = repo
    assert hm.manifest_base(r, head) == base
    hm.check_kit(r, head, base)
    dest = tmp_path / "pkg"
    dest.mkdir()
    tree, shallow = hm.package(r, head, base, dest)
    with tarfile.open(tree) as tar:
        assert "halo.py" in tar.getnames()
    out = tmp_path / "unpacked"
    out.mkdir()
    with tarfile.open(shallow) as tar:
        tar.extractall(out, filter="data")
    assert subprocess.run(["git", "-C", str(out), "rev-parse", "HEAD"], capture_output=True,
                          text=True).stdout.strip() == head
    for commit in (head, base):
        kind = subprocess.run(["git", "-C", str(out), "cat-file", "-t", commit], capture_output=True, text=True)
        assert kind.stdout.strip() == "commit"


def test_the_kit_must_be_whole_at_the_base_and_at_the_head(repo):
    r, _, head = repo
    hm.check_kit(r, head, head)
    with pytest.raises(hm.Refusal):
        hm.check_kit(r, head, "0" * 40)


def test_a_base_that_lacks_host_py_is_refused_before_anything_starts(repo):
    """The old base 2ffbfc15 has compare.py and no host.py, which the kit at db5cca3f2 requires: the refusal is the
    kit's own, so the stage must name it in the plan rather than inside a paid container."""
    r, base, head = repo
    (r / "scripts/benchmarks/reference/host.py").write_text("NULL = None\n")
    git(r, "add", "-A")
    git(r, "commit", "-qm", "head")
    head = launcher.resolve(r, "HEAD")
    assert hm.missing_kit_files(r, head, base) == ["scripts/benchmarks/reference/host.py"]
    with pytest.raises(hm.Refusal, match=r"lacks scripts/benchmarks/reference/host.py"):
        hm.check_kit(r, head, base)
    hm.check_kit(r, head, head)


def test_the_env_step_is_a_shell_string():
    assert isinstance(hm.ENV_STEP, str)


def test_the_env_step_resolves_halo_into_the_measured_tree_first():
    """The Blackwell image sets PYTHONPATH=/workspace for its own Halo 1.3.0 checkout, so a run whose tree is installed
    anywhere else would measure the image's copy. The import is printed first and a `halo` outside the worktree stops the
    job before any launch, which is the rental this check exists to avoid."""
    assert hm.ENV_STEP.startswith(hm.HALO_IMPORT_STEP)
    assert "import halo" in hm.HALO_IMPORT_STEP and "halo.__file__" in hm.HALO_IMPORT_STEP
    assert "worktree" in hm.HALO_IMPORT_STEP
    assert "sys.exit(0 if w in f.parents else 1)" in hm.HALO_IMPORT_STEP


def test_measure_refuses_a_maximum_batch_point_and_run_does_not():
    """`compare.py measure --point` launches one fixed batch, so a `batch: max` point in a `fit` is refused here rather
    than by the kit in a paid container; `full` runs `compare.py run`, which is what finds the batch that fits."""
    with pytest.raises(hm.Refusal, match=r"cannot measure 1024xmax"):
        hm.check_points("fit", hm.parse_points("1024x1,1024xmax"))
    with pytest.raises(hm.Refusal, match=r"cannot measure 8192xmax"):
        hm.check_points("measure", hm.parse_points("8192xmax"))
    hm.check_points("full", hm.SWEEP)
    hm.check_points("ab", hm.SWEEP)


def test_the_estimate_counts_the_warm_ups_the_kit_discards_per_point():
    points = hm.parse_points("4096x1,8192x1")
    without = (hm.PREAMBLE_MIN + hm.COLD_MIN) + 12 * hm.launch_minutes("H100", (4096, 1))
    assert hm.stage_minutes("ab", "H100", points, 3) > without  # 4 more launches than the measured 12


def test_a_run_result_is_read_for_every_point_and_for_the_block_the_manifest_carries(tmp_path):
    """The block is the judges' own: every point of the row, no failed check, the kit the base's copy. A subset of
    points is a diagnosis run and gives none, and the reason names the points it left out."""
    run = tmp_path / "files/data/out/run"
    run.mkdir(parents=True)
    complete = {"points": [{"point": "1024x1", "base_fits": True, "head_fits": True, "speedup": 1.05,
                           "within_noise": False, "checks": {"loss_band": {"pass": True}}}],
                "points_missing": [], "points_outside_row": [], "kit_modified": False, "launches": 6, "repeats": 3,
                "base_commit": "a" * 40, "head_commit": "b" * 40,
                "verdict": {"pass": True, "failed": [], "points_measured": 1, "gain": 1.05}}
    (run / "result.json").write_text(json.dumps(complete), encoding="utf-8")
    assert hm.result_block_problems(hm.run_result(tmp_path)) == []
    subset = {**complete, "points_missing": ["8192x1", "32768x1"], "points_outside_row": ["512x1"]}
    (run / "result.json").write_text(json.dumps(subset), encoding="utf-8")
    reasons = hm.result_block_problems(hm.run_result(tmp_path))
    assert any("left out 8192x1, 32768x1" in reason for reason in reasons)
    assert any("added 512x1" in reason for reason in reasons)
    assert "1024x1" in hm.result_table(hm.run_result(tmp_path))
    failed = {**complete, "verdict": {**complete["verdict"], "failed": ["head launch 2: loss_band"]}}
    (run / "result.json").write_text(json.dumps(failed), encoding="utf-8")
    assert hm.result_block_problems(hm.run_result(tmp_path)) == ["a check failed: head launch 2: loss_band"]
    assert hm.result_summary(None)["block_problems"] == ["no result.json came back: the run step did not finish"]
    assert hm.run_result(tmp_path / "nowhere") is None


def test_steps_per_stage():
    a = {"row": "r", "head": "h", "base": "b", "points": hm.parse_points("8192x1"), "repeats": 2,
         "tests": list(hm.LAYER_TESTS), "also": None, "all_points": False}
    assert [s["name"] for s in hm.build_steps("measure", a)] == ["env", "portrange", "measure-8192x1-1",
                                                                 "measure-8192x1-2"]
    run = hm.build_steps("full", {**a, "all_points": True})
    assert "--points all" in run[2]["cmd"] and run[3]["name"] == "report"
    layer = hm.build_steps("layer", {**a, "also": "x"})
    assert {s.get("tree") for s in layer[2:]} == {"head", "also"}
    smoke = hm.build_steps("smoke", a)
    assert all(s.get("expect_fail") for s in smoke if s["name"].endswith("guard"))


def test_every_stage_moves_the_ephemeral_port_range_second_and_says_so():
    """The kit's port pool ends at the kernel's ephemeral floor: a container under 20000 gets no launch at all."""
    a = {"row": "r", "head": "h", "base": "b", "points": hm.parse_points("1024x1"), "repeats": 1,
         "tests": list(hm.LAYER_TESTS), "also": None, "all_points": False}
    for stage in ("measure", "fit", "ab", "full", "platform", "smoke", "layer"):
        names = [s["name"] for s in hm.build_steps(stage, a)]
        assert names[:2] == ["env", "portrange"], stage
    assert f'sysctl -q -w net.ipv4.ip_local_port_range="{hm.PORT_RANGE}"' in hm.PORT_RANGE_STEP
    assert "-gt 20000" in hm.PORT_RANGE_STEP  # a range that did not move fails this step, not the launch


def test_fit_and_measure_read_the_data_root_they_are_given():
    """On a mounted volume the kit's data is built once into it, so a stage does not rebuild it in every container."""
    a = {"row": "r", "head": "h", "base": "b", "points": hm.parse_points("1024x1"), "repeats": 1,
         "tests": list(hm.LAYER_TESTS), "also": None, "all_points": False}
    steps = hm.build_steps("measure", {**a, "data_root": "/mnt/halo/ref"})
    assert "--root /mnt/halo/ref" in steps[2]["cmd"]
    assert "--root /data/ref" in hm.build_steps("measure", a)[2]["cmd"]


def test_the_launch_log_is_followed_and_the_result_echoed_into_the_step_output():
    """A container killed at its cap never collects its step logs, so the launch log, a GPU memory line and the launch's
    measure.json all go to the app's stream while the step runs."""
    a = {"row": "r", "head": "h", "base": "b", "points": hm.parse_points("1024x1"), "repeats": 1,
         "tests": list(hm.LAYER_TESTS), "also": None, "all_points": False, "windows": [(300, 240)]}
    plain = hm.build_steps("measure", a)[2]["cmd"]
    assert "launch.log" not in plain and "nvidia-smi --query-gpu=memory.used" not in plain
    assert "cat /data/out/measure-1024x1-1/measure.json" in plain and plain.endswith("exit $code")
    streamed = hm.build_steps("measure", {**a, "mirror_log": True})[2]["cmd"]
    assert "tail -n +1 -F /data/out/measure-1024x1-1/launch.log" in streamed
    assert "nvidia-smi --query-gpu=memory.used" in streamed and streamed.endswith("exit $code")
    assert hm.compare("measure r --point 1024x1 --root /data/ref --out /data/out/measure-1024x1-1 --timeout 240") in streamed


def test_each_launch_gets_its_own_step_limit_and_a_kit_timeout_under_it():
    """The kit stops a launch that runs long and prints the end of its log; the step's own limit is what kills it, and a
    launch that cannot be finished is a launch this stage must not start."""
    a = {"row": "r", "head": "h", "base": "b", "points": hm.parse_points("1024x1,32768x1"), "repeats": 1,
         "tests": list(hm.LAYER_TESTS), "also": None, "all_points": False,
         "windows": hm.launch_windows(900, "H100", hm.parse_points("1024x1,32768x1"), 1)}
    steps = hm.build_steps("fit", a)[2:]
    assert [s["timeout"] for s in steps] == [w[0] for w in a["windows"]]
    assert all(f"--timeout {w[1]}" in s["cmd"] for s, w in zip(steps, a["windows"]))
    assert all(w[1] == w[0] - hm.KIT_STOP_GRACE_S for w in a["windows"])


def test_a_launch_is_its_load_plus_its_steps_not_a_fixed_eight_minutes():
    one = hm.stage_minutes("fit", "H100", [(1024, 1)], 1)
    assert one == pytest.approx(hm.PREAMBLE_MIN + hm.COLD_MIN + 1.2 + 25 * 1024 / 9700 / 60)
    assert hm.stage_minutes("fit", "H100", [(32768, 1)], 1) > one + 1.0  # 25 steps at 32k are a minute of tokens
    five = hm.stage_minutes("fit", "H100", hm.parse_points(hm.FIT_POINTS), 1)
    assert 12.0 < five < 20.0  # the plan's $11 gate number, not the 18.5 min the old fixed guess charged


def test_the_first_launch_of_a_container_pays_the_kernel_compiles():
    assert hm.first_launch_seconds("H100", (1024, 1)) == pytest.approx(hm.launch_minutes("H100", (1024, 1)) * 60
                                                                     + hm.COLD_MIN * 60)
    assert hm.launch_needs("H100", [(1024, 1)], 1) == [pytest.approx(hm.first_launch_seconds("H100", (1024, 1)))]
    windows = hm.launch_windows(388, "H100", [(1024, 1)], 1)
    assert windows[0][0] > hm.first_launch_seconds("H100", (1024, 1))  # a $4.10 cap can finish one launch
    tight = hm.launch_windows(265, "H100", hm.parse_points(hm.FIT_POINTS), 1)
    # Five launches in a $3 cap: the first cannot even keep its own estimate and the four behind it fall to the 60 s
    # floor, which finishes none of them.
    assert [w[0] for w in tight[1:]] == [60] * 4
    assert tight[0][1] < hm.first_launch_seconds("H100", (1024, 1))
    assert hm.short_launches("H100", hm.parse_points(hm.FIT_POINTS), 1, tight) ==         [(i + 1, w[1], need) for i, (w, need) in enumerate(zip(tight, hm.launch_needs("H100", hm.parse_points(hm.FIT_POINTS), 1)))]


def test_the_job_sends_back_the_old_result_layout_and_caches_on_the_volume_only_when_mounted():
    plain = hm.step_job("layer", [], 1000, None)
    assert plain["env"]["HF_HOME"] == "/data/hf" and plain["deadline_s"] == 850
    assert plain["collect"] == {"dirs": ["/data/out", "/data/ref", "/data/steps"], "base": "/", "prefix": "files/",
                                "skip": ["/halo/"]}
    mounted = hm.step_job("fit", [], 1000, {"mount": "/mnt/halo"})
    assert mounted["env"]["HF_HOME"] == "/mnt/halo/hf" and "/mnt/halo/hf" in mounted["mkdirs"]
    # Kernel compiles are per container unless their caches outlive it, and the first launch pays 35 to 90 s for them.
    for key in ("TRITON_CACHE_DIR", "TORCHINDUCTOR_CACHE_DIR", "TORCH_EXTENSIONS_DIR", "CUDA_CACHE_PATH"):
        assert mounted["env"][key].startswith("/mnt/halo/cache") and plain["env"][key].startswith("/data/cache")
    assert "/mnt/halo/cache" in mounted["mkdirs"]


def test_a_cold_cache_job_keeps_the_kernel_caches_per_container():
    """A judged rerun starts in a fresh environment, so the run that measures its wall time must pay the compiles too."""
    cold = hm.step_job("fit", [], 1000, {"mount": "/mnt/halo"}, shared_caches=False)
    assert not [key for key in cold["env"] if key.endswith(("_CACHE_DIR", "_CACHE_PATH", "EXTENSIONS_DIR"))]
    assert cold["env"]["HF_HOME"] == "/mnt/halo/hf"  # the weights stay on the volume: they are the row's data
    assert "/mnt/halo/cache" not in cold["mkdirs"]


def test_a_finished_launch_is_read_back_from_its_measure_json(tmp_path):
    """A fit is read for its step time and its first step, which is what the next cap and the judged point are decided
    from: the step's own wall seconds next to the launch's and the time to the end of the first step."""
    out = tmp_path / "files/data/out/measure-1024x1-1"
    out.mkdir(parents=True)
    (out / "measure.json").write_text(json.dumps({"point": "1024x1", "rate": 9700.0, "unit": "tokens per second per GPU",
                                                  "seconds": 68.0, "time_to_first_step_s": 57.0, "step1_loss": 0.91,
                                                  "last_loss": 0.81, "peak_mem_allocated_gib": 47.4}))
    rows = hm.measure_rows(tmp_path)
    assert rows[0]["launch"] == "measure-1024x1-1" and rows[0]["time_to_first_step_s"] == 57.0
    steps = [{"name": "env", "seconds": 4.0}, {"name": "measure-1024x1-1", "seconds": 241.0}]
    table = hm.measure_table(rows, steps)
    assert "| measure-1024x1-1 | 1024x1 | 241 | 68 | 57 |" in table and "0.9100" in table
    assert "| measure-1024x1-1 | 1024x1 | 0 | 68 | 57 |" in hm.measure_table(rows)  # a step list is optional
    assert "no launch finished" in hm.measure_table(hm.measure_rows(tmp_path / "nothing"))


def refuse_modal(monkeypatch):
    monkeypatch.setattr(modal_client, "cli", lambda *a, **k: pytest.fail("Modal was contacted"))
    monkeypatch.setattr(modal_client, "cli_json", lambda *a, **k: pytest.fail("Modal was contacted"))
    monkeypatch.setattr(pricing, "live", lambda: None)


def test_an_estimate_above_the_cap_is_refused_before_modal_is_touched(monkeypatch, repo):
    refuse_modal(monkeypatch)
    with pytest.raises(hm.Refusal, match="exceeds the cap"):
        hm.main(["full", "--gpu", "B300", "--max-usd", "50", "--go", "--repo", str(repo[0]), "--base", "HEAD"])


def test_a_paid_stage_needs_the_budget_and_workspace_flags(monkeypatch, repo):
    monkeypatch.setattr(pricing, "live", lambda: None)
    monkeypatch.setattr(modal_client, "cli_json", lambda *a, **k: pytest.fail("Modal was contacted"))
    args = ["layer", "--max-usd", "8", "--go", "--repo", str(repo[0]), "--base", "HEAD"]
    with pytest.raises(hm.Refusal, match="budget-confirmed"):
        hm.main(args)
    with pytest.raises(hm.Refusal, match="workspace"):
        hm.main([*args, "--budget-confirmed"])


def test_smoke_cap_is_fixed_low(repo):
    with pytest.raises(hm.Refusal, match=r"capped at \$0.50"):
        hm.main(["smoke", "--max-usd", "5", "--go", "--repo", str(repo[0]), "--base", "HEAD"])


def test_without_go_nothing_runs(monkeypatch, capsys, repo):
    refuse_modal(monkeypatch)
    assert hm.main(["ab", "--gpu", "H200", "--repo", str(repo[0]), "--base", "HEAD"]) == 0
    assert "Dry run" in capsys.readouterr().out


# The GPU request is pinned to the named type

def test_the_plan_shows_the_pinned_gpu_request_and_the_flag_lifts_it(monkeypatch, capsys, repo):
    refuse_modal(monkeypatch)
    base = ["--repo", str(repo[0]), "--base", "HEAD"]
    hm.main(["layer", *base])
    assert "Modal request H100!" in capsys.readouterr().out
    hm.main(["fit", *base])
    assert "Modal request H100!:8" in capsys.readouterr().out
    hm.main(["layer", "--allow-upgrade", *base])
    assert "Modal request H100)" in capsys.readouterr().out
    hm.main(["layer", "--gpu", "B200", *base])
    assert "Modal request B200)" in capsys.readouterr().out


# Volume

def test_the_model_comes_from_the_rows_file_of_the_head_tree(repo):
    r, _, head = repo
    assert hm.model_of(r, head, "nemotron-3.5-lightning-sft-ep8") == (
        "nvidia/Model-X", "a9904d24bcc1d289a1950fa9d2b978c47cf903b9")
    assert hm.model_of(r, head, "other-row") == ("other/model", "1234567")
    with pytest.raises(hm.Refusal, match="names no model"):
        hm.model_of(r, head, "missing-row")


def test_the_volume_is_on_for_fit_and_optional_for_layer(monkeypatch, capsys, repo):
    refuse_modal(monkeypatch)
    base = ["--repo", str(repo[0]), "--base", "HEAD"]
    for stage, flags, expect in (("fit", [], True), ("ab", [], True), ("layer", [], False), ("layer", ["--volume"], True),
                                 ("fit", ["--no-volume"], False)):
        assert hm.main([stage, *flags, *base]) == 0
        assert ("volume halo-runs (v2, persistent)" in capsys.readouterr().out) is expect, (stage, flags)
    with pytest.raises(hm.Refusal, match="mounts no volume"):
        hm.main(["smoke", "--volume", *base])


def test_the_volume_fill_is_inside_the_cap(monkeypatch, repo):
    refuse_modal(monkeypatch)
    with pytest.raises(hm.Refusal, match="does not cover the volume fill"):
        hm.main(["layer", "--volume", "--max-usd", "0.5", "--repo", str(repo[0]), "--base", "HEAD"])


H100_SMI = "NVIDIA H100 80GB HBM3, 81559 MiB, 580.95.05, 1980 MHz"


def go_args(repo, *more):
    return [*more, "--go", "--budget-confirmed", "--workspace", "w", "--repo", str(repo[0]), "--base", "HEAD",
            "--results-dir", str(repo[0].parent / "results")]


def fake_modal(monkeypatch, repo, seen, smi=H100_SMI):
    """Modal replaced: the spec is kept, each entry gets the answer a container would send back."""
    (repo[0].parent / "results").mkdir(exist_ok=True)
    # Credits used: wide enough that the credit column also covers a $195 open booking of another pool.
    state = {"billing": [(1.0, 0.0, 300.0), (1.4, 0.0, 300.0)]}
    monkeypatch.setattr(pricing, "live", lambda: None)
    monkeypatch.setattr(modal_client, "workspace", lambda: "w")
    monkeypatch.setattr(modal_client, "billing", lambda: state["billing"].pop(0) if len(state["billing"]) > 1
                        else state["billing"][0])
    monkeypatch.setattr(modal_client, "stop_apps", lambda prefix: [])
    seen["state"] = state

    def stream(spec_path, log_path, options, log):
        spec = json.loads(Path(spec_path).read_text())
        seen["spec"] = spec
        seen["options"] = options
        if spec.get("prefetch"):
            (Path(spec["out_root"]) / "prefetch.json").write_text(json.dumps({"exit": 0, "wall_s": 60.0}))
        for entry in spec["entries"]:
            out = Path(entry["out_dir"])
            out.mkdir(parents=True, exist_ok=True)
            steps = [{"name": s["name"], "ok": entry["label"] != "bad" or s["name"] == "env", "code": 0,
                      "note": "", "expect_fail": False} for s in entry["job"]["steps"]]
            answer = {"result": {"steps": steps, "runtime_s": 120.0, "stage": entry["job"]["stage"]}, "exit": 0,
                      "runtime_s": 125.0, "client_wall_s": 140.0, "nvidia_smi": smi}
            (out / "answer.json").write_text(json.dumps(answer))
        Path(log_path).write_text("log")
        return 0, 130.0

    monkeypatch.setattr(launcher, "stream_modal", stream)
    monkeypatch.setattr(modal_client, "host_path", lambda p: str(p))


def rows_of(repo):
    return ledger.runs(ledger.read(repo[0].parent / "results" / "ledger.jsonl"))


def test_a_fit_run_carries_the_volume_in_its_spec_and_ledger(monkeypatch, repo):
    seen = {}
    fake_modal(monkeypatch, repo, seen)
    assert hm.main(go_args(repo, "fit", "--max-usd", "17")) == 0
    spec = seen["spec"]
    assert spec["volume"] == {"name": "halo-runs", "mount": "/mnt/halo"}
    fill = spec["prefetch"]
    assert fill["model_id"] == "nvidia/Model-X" and fill["model_revision"].startswith("a9904d24")
    assert fill["cpu"] == hm.FETCH_CPU and fill["timeout_s"] > 0 and fill["env"]["HF_HOME"] == "/mnt/halo/hf"
    row = rows_of(repo)[0]
    assert row["volume"] == "halo-runs" and row["fetch_s"] == 60.0 and row["paid_from"] == "starter"
    assert row["pool"] == "starter"  # a Starter funded run does not eat the $200 of the competition credit
    entry = spec["entries"][0]
    rate = pricing.container_rate(RATES, "H100:8", 32, 256)
    assert entry["timeout_s"] / 3600 * rate + hm.FETCH_CAP_USD <= 17.0 + 1e-6
    assert spec["disk_mib"] == 512 * 1024
    assert row["spent"] == pytest.approx(125 / 3600 * rate + 60 / 3600 * (8 * 0.0473 + 32 * 0.008), abs=1e-3)


@pytest.mark.parametrize("stage", ["fit", "ab"])
def test_one_point_routes_the_selected_refs_and_environment(monkeypatch, repo, stage):
    seen = {}
    fake_modal(monkeypatch, repo, seen)
    r, base, _ = repo
    (r / "competition/submission.yaml").write_text('base_commit: ""\n')
    git(r, "commit", "-qam", "probe head without a base in its submission")
    head = launcher.resolve(r, "HEAD")
    git(r, "commit", "--allow-empty", "-qm", "other head")
    refs = [] if stage == "fit" else ["--base", base]
    assert hm.main([stage, "--repo", str(r), "--head", head, *refs, "--points", "6144x8",
                    "--env", "HALO_EXPERT_CAST_CACHE=0", "--env", "EXAMPLE=a=b",
                    "--max-usd", "30", "--go", "--budget-confirmed", "--workspace", "w",
                    "--results-dir", str(r.parent / "results")]) == 0
    job = seen["spec"]["entries"][0]["job"]
    assert job["env"]["HALO_EXPERT_CAST_CACHE"] == "0"
    assert job["env"]["EXAMPLE"] == "a=b"
    assert rows_of(repo)[0]["head"] == head
    if stage == "fit":
        assert rows_of(repo)[0]["base"] is None
        setup, ports, launch = job["steps"]
        assert [setup["name"], ports["name"]] == ["env", "portrange"]
        assert launch["name"] == "measure-6144x8-1" and launch.get("tree", "head") == "head"
        assert f"{hm.KIT} measure {hm.DEFAULT_ROW} --point 6144x8" in launch["cmd"]
        assert "--base" not in launch["cmd"]
    else:
        assert rows_of(repo)[0]["base"] == base
        assert f"{hm.KIT} run {hm.DEFAULT_ROW} --base {base} --points 6144x8" in job["steps"][2]["cmd"]


def test_a_paid_run_records_whether_its_wall_time_was_a_cold_cache_number(monkeypatch, repo, capsys):
    """Lead P30: the rerun's budget is measured cold, so the row says which kind of number it holds."""
    seen = {}
    fake_modal(monkeypatch, repo, seen)
    assert hm.main(go_args(repo, "fit", "--max-usd", "17", "--cold-cache")) == 0
    assert "cold caches" in capsys.readouterr().out
    assert rows_of(repo)[0]["cold_cache"] is True
    assert not [key for key in seen["spec"]["entries"][0]["job"]["env"] if key == "TRITON_CACHE_DIR"]


def test_a_layer_run_has_no_volume_unless_asked(monkeypatch, repo):
    seen = {}
    fake_modal(monkeypatch, repo, seen)
    assert hm.main(go_args(repo, "layer", "--max-usd", "3")) == 0
    assert "volume" not in seen["spec"] and "prefetch" not in seen["spec"]


def test_the_gpu_is_pinned_and_the_gpu_the_container_reports_is_recorded(monkeypatch, repo, capsys):
    seen = {}
    fake_modal(monkeypatch, repo, seen)
    assert hm.main(go_args(repo, "layer", "--max-usd", "3")) == 0
    entry = seen["spec"]["entries"][0]
    assert entry["gpu"] == "H100!" and entry["requested"] == "H100" and seen["spec"]["base_gpu"] == "H100!"
    row = rows_of(repo)[0]
    assert row["gpu_seen"] == "NVIDIA H100 80GB HBM3" and row["gpu"] == "H100" and row["n"] == 1
    summary = json.loads((next((repo[0].parent / "results").glob("*-layer-h100")) / "summary.json").read_text())
    assert summary["gpu_seen"] == "NVIDIA H100 80GB HBM3" and summary["gpu_matches"] is True
    assert "WARNING asked for" not in capsys.readouterr().out


def test_an_eight_gpu_stage_is_pinned_too_and_an_upgrade_needs_the_flag(monkeypatch, repo):
    seen = {}
    fake_modal(monkeypatch, repo, seen)
    assert hm.main(go_args(repo, "fit", "--max-usd", "17")) == 0
    assert seen["spec"]["entries"][0]["gpu"] == "H100!:8"
    fake_modal(monkeypatch, repo, seen)
    assert hm.main(go_args(repo, "fit", "--max-usd", "17", "--allow-upgrade")) == 0
    assert seen["spec"]["entries"][0]["gpu"] == "H100:8"


def test_a_container_on_another_gpu_is_flagged_in_the_summary_and_the_ledger(monkeypatch, repo, capsys):
    seen = {}
    fake_modal(monkeypatch, repo, seen, smi="NVIDIA H200, 143771 MiB, 580.95.05, 1980 MHz")
    assert hm.main(go_args(repo, "layer", "--max-usd", "3", "--allow-upgrade")) == 0
    assert "WARNING asked for H100, the container reported NVIDIA H200" in capsys.readouterr().out
    assert rows_of(repo)[0]["gpu_seen"] == "NVIDIA H200"
    summary = json.loads((next((repo[0].parent / "results").glob("*-layer-h100")) / "summary.json").read_text())
    assert summary["gpu_matches"] is False


def test_a_run_books_the_cap_first_and_settles_with_the_estimate(monkeypatch, repo):
    seen = {}
    fake_modal(monkeypatch, repo, seen)
    assert hm.main(go_args(repo, "layer", "--max-usd", "3")) == 0
    rows = ledger.read(repo[0].parent / "results" / "ledger.jsonl")
    assert [r["kind"] for r in rows] == ["reserve", "settle"]
    assert rows[0]["cap"] == 3.0 and rows[0]["caller"] == "halo" and rows[0]["pool"] == "starter"
    run = rows_of(repo)[0]
    assert run["stage"] == "layer" and run["head"] == repo[2] and run["base"] == repo[2]
    assert run["metered_delta"] == pytest.approx(0.4) and run["left_behind"] == []


def test_the_total_cap_counts_the_credit_pool_of_the_run_only(monkeypatch, repo):
    seen = {}
    fake_modal(monkeypatch, repo, seen)
    path = repo[0].parent / "results" / "ledger.jsonl"
    ledger.reserve(path, "other", 195.0, {"total": None}, pool="competition")
    assert hm.main(go_args(repo, "layer", "--max-usd", "9")) == 0  # Starter funded, the competition pool is not touched
    (repo[0].parent / "results" / "pool.json").write_text('{"competition_credit_since": "2020-01-01T00:00:00+00:00"}')
    seen2 = {}
    fake_modal(monkeypatch, repo, seen2)
    with pytest.raises(ledger.OverBudget, match="competition credit"):
        hm.main(go_args(repo, "layer", "--max-usd", "9"))
    assert "spec" not in seen2


def test_clean_keeps_the_persistent_volume_unless_asked(monkeypatch, capsys):
    calls = []
    monkeypatch.setattr(modal_client, "stop_apps", lambda prefix: calls.append(("stop", prefix)) or [])
    monkeypatch.setattr(modal_client, "delete_volume", lambda name: calls.append(("delete", name)) or True)
    assert hm.main(["clean"]) == 2 and calls == []  # no app name and no --all-apps: refuses, stops nothing
    hm.main(["clean", "--app", "benchwarden-mine"])
    assert calls == [("stop", "benchwarden-mine")]
    hm.main(["clean", "--all-apps"])
    assert calls[-1] == ("stop", launcher.APP_PREFIX)
    hm.main(["clean", "--all-apps", "--delete-volume"])
    assert calls[-1] == ("delete", "halo-runs") and "volume halo-runs deleted" in capsys.readouterr().out


# Matrix

def test_a_lead_has_a_label_a_ref_its_own_tests_and_cap():
    lead = hm.parse_lead("E6 scan=e6-business-kernel;tests=a.py,b.py;cap=2", ["x.py"], 3.0)
    assert lead == {"ref": "e6-business-kernel", "label": "e6-scan", "tests": ["a.py", "b.py"], "cap": 2.0}
    plain = hm.parse_lead("e3-gpt-triton", ["x.py"], None)
    assert plain["ref"] == "e3-gpt-triton" and plain["tests"] == ["x.py"] and plain["cap"] is None
    with pytest.raises(hm.Refusal, match="unknown option"):
        hm.parse_lead("a=b;speed=2", [], 1)


def test_the_matrix_refuses_duplicates_and_too_many_leads():
    with pytest.raises(hm.Refusal, match="share a label"):
        hm.parse_leads(["a=x", "a=y"], [], 1)
    with pytest.raises(hm.Refusal, match="1 to 12"):
        hm.parse_leads([f"l{i}=x" for i in range(13)], [], 1)
    with pytest.raises(hm.Refusal, match="1 to 12"):
        hm.parse_leads([], [], 1)


def test_a_matrix_dry_run_prints_the_estimate_and_touches_nothing(monkeypatch, capsys, repo):
    refuse_modal(monkeypatch)
    assert hm.main(["matrix", "--repo", str(repo[0]), "--lead", "a=HEAD", "--lead", "b=HEAD;cap=2"]) == 0
    out = capsys.readouterr().out
    assert "matrix of 2 leads" in out and "at most 2 at once" in out and "caps add up to" in out and "Dry run" in out
    assert "1x H100!" in out


def test_a_matrix_estimate_above_a_lead_cap_or_the_total_is_refused(monkeypatch, repo):
    seen = {}
    fake_modal(monkeypatch, repo, seen)
    base = ["matrix", "--repo", str(repo[0]), "--budget-confirmed", "--workspace", "w", "--go"]
    with pytest.raises(hm.Refusal, match="exceeds the cap"):
        hm.main([*base, "--lead", "a=HEAD;cap=1"])
    with pytest.raises(hm.Refusal, match="--max-total-usd"):
        hm.main([*base, "--lead", "a=HEAD;cap=3", "--lead", "b=HEAD;cap=3", "--max-total-usd", "5"])
    with pytest.raises(hm.Refusal, match="--go needs"):
        hm.main([*base, "--lead", "a=HEAD"])
    with pytest.raises(hm.Refusal, match="no volume"):
        hm.main([*base, "--lead", "a=HEAD", "--volume"])
    assert "spec" not in seen


def test_a_matrix_runs_one_container_per_lead_and_prints_one_table(monkeypatch, capsys, repo):
    seen = {}
    fake_modal(monkeypatch, repo, seen)
    r, base, head = repo
    args = ["matrix", "--repo", str(r), "--results-dir", str(r.parent / "results"), "--budget-confirmed",
            "--workspace", "w", "--go", "--lead", f"good={head}", "--lead", f"bad={base};tests=t.py;cap=2"]
    assert hm.main(args + ["--max-usd", "3"]) == 0
    spec = seen["spec"]
    assert spec["parallel"] == 2 and len(spec["entries"]) == 2 and spec["base_gpu"] == "H100!"
    good, bad = spec["entries"]
    assert good["job"]["deadline_s"] < good["timeout_s"] and good["timeout_s"] > bad["timeout_s"]  # caps 3 and 2
    assert spec["timeout_s"] == good["timeout_s"]
    assert [s["name"] for s in bad["job"]["steps"]] == ["env", "portrange", "head-t"]
    assert good["payload"] != bad["payload"] and good["label"] == "good"
    out = capsys.readouterr().out
    assert out.count("| Lead | Ref | Commit |") == 1 and "| Total (2 leads)" in out
    assert "| bad |" in out and "head-t" in out  # the failed step is named
    rows = rows_of(repo)
    assert len(rows) == 2 and {x["group"] for x in rows} == {rows[0]["group"]} and rows[0]["stage"] == "matrix"
    assert rows[0]["metered_delta"] == rows[1]["metered_delta"]
    assert {x["run"].split("-matrix-h100-")[1] for x in rows} == {"good", "bad"}
    assert (next((r.parent / "results").glob("*-matrix-h100")) / "good" / "summary.json").exists()


def test_a_matrix_never_runs_more_than_six_at_once(monkeypatch, repo):
    seen = {}
    fake_modal(monkeypatch, repo, seen)
    leads = [x for i in range(8) for x in ("--lead", f"l{i}=HEAD")]
    assert hm.main(["matrix", "--repo", str(repo[0]), "--results-dir", str(repo[0].parent / "results"),
                    "--budget-confirmed", "--workspace", "w", "--go", "--max-usd", "3", *leads]) == 0
    assert seen["spec"]["parallel"] == 6 and len(seen["spec"]["entries"]) == 8


def test_the_matrix_books_every_lead_or_none(monkeypatch, repo):
    seen = {}
    fake_modal(monkeypatch, repo, seen)
    path = repo[0].parent / "results" / "ledger.jsonl"
    ledger.reserve(path, "other", 9.0, {"total": None}, pool="starter")
    args = ["matrix", "--repo", str(repo[0]), "--results-dir", str(repo[0].parent / "results"), "--budget-confirmed",
            "--workspace", "w", "--go", "--max-usd", "3", "--lead", "a=HEAD", "--lead", "b=HEAD",
            "--total-cap", "12", "--per-caller-usd", "5"]
    with pytest.raises(ledger.OverBudget, match="caller halo"):
        hm.main(args)
    assert len(ledger.read(path)) == 1 and "spec" not in seen


def test_the_matrix_table_names_failed_steps():
    rows = [{"label": "a", "ref": "ra", "sha": "1" * 40, "spent": 0.4, "cap": 3.0,
             "summary": {"runtime_s": 150.0, "steps": [{"name": "env", "ok": True}, {"name": "t1", "ok": True},
                                                      {"name": "t2", "ok": False}]}},
            {"label": "b", "ref": "rb", "sha": "2" * 40, "spent": 0.0, "cap": 2.0, "summary": None}]
    table = hm.matrix_table(rows)
    assert "| a | ra | 11111111 | 1/2 | t2 | 2.5 | $0.40 | $3.00 |" in table
    assert "container failed" in table and "$0.40 | $5.00" in table


def test_a_layer_minutes_guess_replaces_the_default_estimate(monkeypatch, capsys, repo):
    refuse_modal(monkeypatch)
    assert hm.main(["layer", "--layer-minutes", "5", "--repo", str(repo[0]), "--base", "HEAD"]) == 0
    assert "estimate 5 min" in capsys.readouterr().out
    assert hm.main(["matrix", "--layer-minutes", "5", "--lead", "a=HEAD", "--repo", str(repo[0])]) == 0
    assert "estimate 5 min" in capsys.readouterr().out


def test_an_estimate_minutes_guess_raises_the_estimate_and_never_lowers_it(monkeypatch, capsys, repo):
    """A guess can only make the estimate more careful: fewer --points or --repeats is what makes a stage smaller. The old
    behaviour let `--estimate-min 7` talk the runner past its own cap arithmetic, which is how a $4.10 cap went on a
    five launch stage that could not finish one."""
    refuse_modal(monkeypatch)
    base = ["measure", "--gpu", "H100", "--points", "1024x1", "--repo", str(repo[0]), "--base", "HEAD", "--no-volume"]
    assert hm.main([*base, "--estimate-min", "30"]) == 0
    assert "estimate 30 min" in capsys.readouterr().out
    assert hm.main([*base, "--estimate-min", "1"]) == 0
    assert f"estimate {hm.stage_minutes('measure', 'H100', [(1024, 1)], hm.STAGE_DEFAULTS['measure'][1]):.0f} min" \
           in capsys.readouterr().out


def test_a_fit_cap_under_its_estimate_is_refused_and_spends_nothing(monkeypatch, repo):
    """Five launches cannot be done for $4.10: the refusal names the estimate instead of starting and being killed."""
    refuse_modal(monkeypatch)
    with pytest.raises(hm.Refusal, match="exceeds the cap"):
        hm.main(go_args(repo, "fit", "--max-usd", "4.10"))
    estimate = hm.stage_minutes("fit", "H100", hm.parse_points(hm.FIT_POINTS), 1) * 35.16 / 60 + hm.FETCH_CAP_USD
    assert 8.0 < estimate < 12.0  # the plan's $11 gate number for the base fit


def test_a_cap_that_leaves_the_first_launch_unfinished_is_refused(monkeypatch, repo):
    """A cap that passes the estimate but stops the kit's first launch before its load and steps is money for nothing."""
    refuse_modal(monkeypatch)
    with pytest.raises(hm.Refusal, match="covers every launch"):
        hm.main(go_args(repo, "fit", "--max-usd", "12"))


def test_every_launch_keeps_its_own_estimate_plus_the_grace_the_kit_needs():
    """The four launches behind the first used to get their own estimate as the step's limit and the kit was told to stop
    them a minute before it, so every launch after the first was killed inside its own load and steps."""
    points = hm.parse_points(hm.FIT_POINTS)
    needs = hm.launch_needs("H100", points, 1)
    hour = hm.costs("fit", "H100", pricing.FALLBACK, points, 1)["rate_hour"]
    smallest = hm.cap_for_launches("fit", "H100", pricing.FALLBACK, points, 1, hm.FETCH_CAP_USD)
    windows = hm.launch_windows(pricing.timeout_for(smallest - hm.FETCH_CAP_USD, hour), "H100", points, 1)
    assert [w[1] >= need for w, need in zip(windows, needs)] == [True] * len(needs)
    assert hm.short_launches("H100", points, 1, windows) == []
    assert windows[0][0] >= hm.first_launch_seconds("H100", points[0]) + hm.KIT_STOP_GRACE_S
    # $13 is what 1.5x the estimate suggests, and it was still short of the fifth launch, which is why the suggestion
    # itself now carries the cap that covers every launch.
    thirteen = hm.launch_windows(pricing.timeout_for(13.0 - hm.FETCH_CAP_USD, hour), "H100", points, 1)
    assert [number for number, _, _ in hm.short_launches("H100", points, 1, thirteen)] == [5]
    estimate = hm.costs("fit", "H100", pricing.FALLBACK, points, 1)["estimate"]
    assert estimate * hm.HEAVY < smallest < estimate * hm.HEAVY + 1.5


def test_a_cap_that_starves_a_late_launch_is_refused_with_the_cap_that_covers_it(monkeypatch, repo):
    """$13 passes the estimate and the first launch, and still leaves the last launch of the five inside its own load."""
    refuse_modal(monkeypatch)
    points = hm.parse_points(hm.FIT_POINTS)
    assert hm.cap_for_launches("fit", "H100", pricing.FALLBACK, points, 1, hm.FETCH_CAP_USD) > 13.0
    with pytest.raises(hm.Refusal, match=r"starves \d of its 5 launches: launch 5"):
        hm.main(go_args(repo, "fit", "--max-usd", "13"))


def test_the_report_stage_prints_the_table_and_the_text(monkeypatch, capsys, tmp_path):
    path = tmp_path / "ledger.jsonl"
    path.write_text(json.dumps({"run": "20261201-214053-layer-h100", "stage": "layer", "gpu": "H100", "pool": "competition",
                                "cap": 3.0, "spent": 0.5, "head": "a" * 40, "metered_delta": 0.5, "left_behind": []}) + "\n")
    monkeypatch.setattr(modal_client, "billing", lambda: (4.0, 0.0, 4.0))
    out = tmp_path / "out.md"
    assert hm.main(["report", "--results-dir", str(tmp_path), "--out", str(out)]) == 0
    printed = capsys.readouterr().out
    assert "## Platforms used" in printed and "| Run | Stage | GPU |" in printed
    assert out.read_text().strip() == printed.strip()
