"""Calls to the `modal` CLI and to the Python that has the modal package. On Windows both run in WSL."""
import json
import os
import shlex
import subprocess
import time
from pathlib import Path

# The Python next to the `modal` command (a uv tool, pipx or venv install), unless set.
MODAL_PYTHON = os.environ.get("BENCHWARDEN_MODAL_PYTHON") or '"$(dirname "$(readlink -f "$(command -v modal)")")/python"'


def on_windows():
    return os.name == "nt"


def host_path(path):
    """The path as the Modal side sees it (a /mnt/<drive>/ path when the client is on Windows)."""
    p = Path(path).resolve()
    if not on_windows():
        return str(p)
    drive = p.drive.rstrip(":").lower()
    return "/mnt/" + drive + "/" + "/".join(p.parts[1:]).replace("\\", "/")


def shell(command):
    """argv for a shell line, through WSL on Windows."""
    return ["wsl.exe", "-e", "bash", "-lc", command] if on_windows() else ["bash", "-lc", command]


def cli(*args, timeout=120):
    """Run `modal <args>`; returns (exit code, stdout)."""
    line = os.environ.get("BENCHWARDEN_MODAL_BIN", "modal") + " " + " ".join(shlex.quote(a) for a in args)
    try:
        out = subprocess.run(shell(line), capture_output=True, text=True, encoding="utf-8", errors="replace",
                             timeout=timeout, check=False)
    except (OSError, subprocess.TimeoutExpired) as error:
        return 127, str(error)
    return out.returncode, out.stdout


def cli_json(*args):
    code, text = cli(*args, "--json")
    if code or not text.strip():
        return None
    try:
        return json.loads(text[text.index(text.lstrip()[0]):])
    except (ValueError, IndexError):
        return None


def billing():
    """(metered, billed, credits used) dollars of this billing month, or None when the CLI cannot tell."""
    data = cli_json("billing", "summary")
    if not isinstance(data, dict) or "metered_cost" not in data:
        return None
    return (float(data["metered_cost"]), float(data.get("billed_cost", 0.0)),
            -float(data.get("adjustments", {}).get("credits", 0)))


def rates():
    """The account's rates as a dict from `modal billing rates`, or None."""
    data = cli_json("billing", "rates")
    return data if isinstance(data, dict) else None


def workspace():
    data = cli_json("profile", "list")
    if isinstance(data, list):
        for item in data:
            if item.get("active"):
                return item.get("workspace") or item.get("name")
    return None


def apps(prefix):
    data = cli_json("app", "list")
    return [a for a in data if isinstance(a, dict) and str(a.get("description", "")).startswith(prefix)] \
        if isinstance(data, list) else []


def stopped(item):
    return "stopped" in str(item.get("state", "")).lower()


def stop_apps(prefix):
    """Stop the listed apps whose name starts with `prefix` (a full app name stops that run alone), wait for the stop to
    show, and report what is still running or still lists containers. Containers are checked for running apps and for
    the app named exactly `prefix`, never for the workspace, so another run's containers are not blamed."""
    for item in apps(prefix):
        if not stopped(item) and item.get("app_id"):
            cli("app", "stop", "--yes", item["app_id"])
    for _ in range(6):
        listed = apps(prefix)
        if all(stopped(i) for i in listed):
            break
        time.sleep(3)
    left = []
    for item in listed:
        if not stopped(item):
            left.append(f"app {item.get('description')} is {item.get('state')}")
        if item.get("app_id") and (not stopped(item) or item.get("description") == prefix):
            containers = cli_json("container", "list", "--app-id", item["app_id"])
            if isinstance(containers, list) and containers:
                left.append(f"app {item.get('description')} lists {len(containers)} containers")
    return left


def stop_app_exact(name):
    """`modal app stop` for the live app whose name is exactly `name` (never one that only starts with it). Returns the
    ids it stopped."""
    ids = []
    for item in apps(name):
        if item.get("description") == name and not stopped(item) and item.get("app_id"):
            cli("app", "stop", "--yes", item["app_id"])
            ids.append(item["app_id"])
    return ids


def volume_listed(name):
    """The listing row of a volume, or None."""
    data = cli_json("volume", "list")
    return next((v for v in data if isinstance(v, dict) and v.get("name") == name), None) if isinstance(data, list) else None


def delete_volume(name):
    return cli("volume", "delete", name, "--yes")[0] == 0
