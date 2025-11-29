import os
from pathlib import Path


def ensure_dir(path: str | Path) -> Path:
    """Create directory if missing and return Path."""
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def basename_stem(path: str | Path) -> str:
    """Return filename stem without suffix."""
    return Path(path).stem
