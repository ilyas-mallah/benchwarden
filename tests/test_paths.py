"""A drive path or a mount path means the same folder on Windows, WSL and Git Bash."""
import os
from pathlib import Path

import pytest

from benchwarden import cli, halo, paths

TAIL = "projects/bench-results"
DRIVE = "D" + ":/" + TAIL
DRIVE_BACKSLASH = "D" + ":\\" + TAIL.replace("/", "\\")
MOUNT = "/mnt" + "/d/" + TAIL
GIT_BASH = "/d/" + TAIL


@pytest.mark.parametrize("text", [DRIVE, DRIVE_BACKSLASH])
def test_a_drive_path_becomes_a_mount_path_off_windows(text):
    assert paths.convert(text, windows=False) == MOUNT
    assert paths.convert("D:", windows=False) == "/mnt" + "/d"


@pytest.mark.parametrize("text", [MOUNT, GIT_BASH, DRIVE])
def test_a_mount_or_git_bash_path_becomes_a_drive_path_on_windows(text):
    assert paths.convert(text, windows=True) == DRIVE
    assert paths.convert("/mnt" + "/d", windows=True) == "D" + ":/"


@pytest.mark.parametrize("text", ["results", "rel/x", "/srv/results", "/data/x", "/mnt/disk/x", "/mnt"])
def test_other_paths_are_left_alone(text):
    assert paths.convert(text, windows=False) == text
    assert paths.convert(text, windows=True) == text


def test_the_results_root_is_one_folder_whichever_way_it_is_spelled(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    a = halo.parser().parse_args(["layer", "--results-dir", DRIVE])
    b = halo.parser().parse_args(["layer", "--results-dir", MOUNT])
    assert a.results_dir.is_absolute() and b.results_dir.is_absolute()
    assert a.results_dir.resolve() == b.results_dir.resolve()
    assert tmp_path not in a.results_dir.resolve().parents


def test_the_drive_path_is_not_taken_as_a_folder_under_the_working_directory(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    got = paths.native(DRIVE).resolve()
    assert str(tmp_path) not in str(got)
    assert got == (Path(DRIVE) if os.name == "nt" else Path(MOUNT))


def test_the_engine_flags_read_a_drive_path_the_same_way(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    assert cli.main(["ledger", "--results", DRIVE.replace("bench-results", "no-such-results")]) == 0
    assert not any(tmp_path.iterdir())
