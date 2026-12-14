"""The repository stays free of private paths, tokens and machine specific figures."""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SUFFIXES = {".py", ".md", ".toml", ".json", ".txt"}
BANNED = [r"/home/\w", r"\b[A-Za-z]:[\\/]Development", r"\bak-[A-Za-z0-9]{10,}", r"\bas-[A-Za-z0-9]{10,}",
          r"\bhf_[A-Za-z0-9]{20,}", r"\bghp_[A-Za-z0-9]{20,}", r"\bsk-[A-Za-z0-9]{20,}", r"halo-results"]


def files():
    for path in sorted(ROOT.rglob("*")):
        parts = set(path.relative_to(ROOT).parts)
        if path.is_file() and path.suffix in SUFFIXES and not parts & {".git", ".venv", "__pycache__", "benchwarden-results"} \
                and not any(part.endswith(".egg-info") for part in parts) and path.name != "test_release_hygiene.py":
            yield path


def test_no_private_path_or_token_shape_is_committed():
    hits = [(str(p.relative_to(ROOT)), n) for p in files() for n, line in enumerate(p.read_text(encoding="utf-8").splitlines(), 1)
            if any(re.search(pattern, line) for pattern in BANNED)]
    assert hits == []


def test_no_card_guard_figures_ship_in_the_package():
    assert not list((ROOT / "benchwarden").glob("card_*.json"))
