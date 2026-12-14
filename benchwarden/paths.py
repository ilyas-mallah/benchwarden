"""One spelling of a path on every platform: a drive path (letter, colon, slash) on Linux or WSL becomes the folder under
the /mnt mount, and a /mnt/<letter> or Git Bash /<letter> path on Windows becomes the drive path.

Without it a drive path given on Linux is a relative folder under the working directory, so a run lands under the wrong
root and its ledger rows go to a ledger nobody reads.
"""
import os
import re
from pathlib import Path

MOUNT_ROOT = "/" + "mnt" + "/"
DRIVE = re.compile(r"^([A-Za-z]):([\\/].*)?$")
MOUNT = re.compile(r"^/(?:mnt/)?([A-Za-z])(/.*)?$")


def convert(text, windows=None):
    """`text` spelled for this platform (`windows` overrides the detection, for tests)."""
    windows = os.name == "nt" if windows is None else windows
    text = str(text)
    if windows:
        m = MOUNT.match(text.replace("\\", "/"))
        return f"{m.group(1).upper()}:{m.group(2) or '/'}" if m else text
    m = DRIVE.match(text)
    return f"{MOUNT_ROOT}{m.group(1).lower()}{(m.group(2) or '').replace(chr(92), '/')}" if m else text


def native(text):
    """A Path for a command line or environment value, whichever platform spelled it."""
    return Path(convert(text))
