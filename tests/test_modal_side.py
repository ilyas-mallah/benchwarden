"""The Modal side with the real modal package where it is installed (skipped elsewhere), and the CLI wrappers."""
import io
import tarfile

import pytest

from benchwarden import modal_client


def test_stop_apps_reports_only_containers_of_its_own_app(monkeypatch):
    apps = [{"app_id": "ap-1", "description": "benchwarden-A", "state": "stopped"},
            {"app_id": "ap-2", "description": "benchwarden-B", "state": "ephemeral"}]
    containers = {"ap-1": [{"id": "ta-1"}], "ap-2": [{"id": "ta-2"}, {"id": "ta-3"}]}

    def fake_json(*a):
        if a[:2] == ("app", "list"):
            return apps
        if a[:2] == ("container", "list"):
            return containers[a[3]]
        return []

    stopped = []
    monkeypatch.setattr(modal_client, "cli_json", fake_json)
    monkeypatch.setattr(modal_client, "cli", lambda *a, **k: stopped.append(a) or (0, ""))
    monkeypatch.setattr(modal_client.time, "sleep", lambda s: None)
    assert modal_client.stop_apps("benchwarden-A") == ["app benchwarden-A lists 1 containers"]
    left = modal_client.stop_apps("benchwarden-")
    assert "app benchwarden-B is ephemeral" in left and "app benchwarden-B lists 2 containers" in left
    assert not any("benchwarden-A" in x for x in left)  # a stopped app of an older run is not checked


def test_billing_reads_the_meter_the_card_and_the_credits(monkeypatch):
    monkeypatch.setattr(modal_client, "cli_json", lambda *a: {"metered_cost": "9.24", "billed_cost": "0",
                                                              "adjustments": {"credits": "-27.5"}})
    assert modal_client.billing() == (9.24, 0.0, 27.5)
    monkeypatch.setattr(modal_client, "cli_json", lambda *a: None)
    assert modal_client.billing() is None


def test_volume_listing_and_delete(monkeypatch):
    calls = []
    monkeypatch.setattr(modal_client, "cli_json", lambda *a: [{"name": "halo-runs"}, {"name": "other"}])
    monkeypatch.setattr(modal_client, "cli", lambda *a, **k: calls.append(a) or (0, ""))
    assert modal_client.volume_listed("halo-runs") == {"name": "halo-runs"}
    assert modal_client.volume_listed("nope") is None
    assert modal_client.delete_volume("halo-runs") and calls == [("volume", "delete", "halo-runs", "--yes")]


@pytest.fixture()
def side():
    pytest.importorskip("modal")
    from benchwarden import modal_side
    return modal_side


def test_collect_keeps_the_layout_skips_and_trims(side, tmp_path, monkeypatch):
    out = tmp_path / "data" / "out"
    (out / "halo").mkdir(parents=True)
    (out / "result.json").write_text("{}")
    (out / "halo" / "shard.bin").write_text("x")
    (out / "big.bin").write_bytes(b"0" * (side.MAX_FILE + 1))
    (out / "big.log").write_bytes(b"a" * 10 + b"b" * side.MAX_FILE)
    spec = {"dirs": [str(out)], "base": str(tmp_path), "prefix": "files/", "skip": ["/halo/"]}
    with tarfile.open(fileobj=io.BytesIO(side.collect(spec)), mode="r:gz") as tar:
        names = tar.getnames()
        assert sorted(names) == ["files/data/out/big.log", "files/data/out/result.json"]
        assert tar.extractfile("files/data/out/big.log").read() == b"b" * side.MAX_FILE
    monkeypatch.setattr(side, "MAX_TAR", side.MAX_FILE + 1)
    with tarfile.open(fileobj=io.BytesIO(side.collect({"dirs": [str(out)], "base": str(out)})), mode="r:gz") as tar:
        assert tar.getnames() == ["big.log", "result.json"]


def test_collect_prioritizes_diagnostics_across_every_launch(side, tmp_path, monkeypatch):
    out = tmp_path / "out"
    steps = tmp_path / "steps"
    base = out / "run/6144x8/base-1"
    head = out / "run/6144x8/head-3"
    for folder in (base / "datasets-cache", head / "output/checkpoint-20", steps):
        folder.mkdir(parents=True)
    skipped = [base / "datasets-cache/config.json", base / "shard.arrow", head / "model.safetensors",
               head / "checkpoint.ckpt", head / "output/checkpoint-20/trainer_state.json"]
    diagnostics = [base / "launch.log", head / "launch.log", head / "run.log", head / "recording.json",
                   head / "config.yaml", steps / "report.txt"]
    for path in [*skipped, *diagnostics]:
        path.write_bytes(b"x")
    (base / "a.blob").write_bytes(b"0123456789")
    (base / "b.blob").write_bytes(b"x")
    spec = {"dirs": [str(out), str(steps)], "base": str(tmp_path)}
    for budget, extra in ((len(diagnostics) + 1, [base / "b.blob"]), (1, [])):
        monkeypatch.setattr(side, "MAX_TAR", budget)
        with tarfile.open(fileobj=io.BytesIO(side.collect(spec)), mode="r:gz") as tar:
            assert tar.getnames() == [path.relative_to(tmp_path).as_posix() for path in [*sorted(diagnostics), *extra]]


def test_the_module_decorates_without_a_spec(side):
    assert side.SPEC["app_name"] == "benchwarden-container" and side.DEPS == {"volume": None, "secrets": []}
    assert side.MOUNTS == {}
