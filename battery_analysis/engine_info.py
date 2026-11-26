"""
Which engine made these results: LIBs version + the exact git commit.

run_all() writes this next to the exports (engine_version.json), so any
figure or number can be traced back to the code that produced it, and
remade exactly with `git -C LIBs checkout <commit>`.
"""
from __future__ import annotations

import subprocess
from datetime import datetime
from importlib import metadata
from pathlib import Path

ENGINE_ROOT = Path(__file__).resolve().parents[1]   # the LIBs/ folder (git repository)


def engine_version() -> str:
    try:
        return metadata.version("battery-analysis")
    except metadata.PackageNotFoundError:
        return "unknown"


def _git(*args: str) -> str | None:
    try:
        out = subprocess.run(["git", "-C", str(ENGINE_ROOT), *args],
                             capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout.strip() if out.returncode == 0 else None


def engine_info() -> dict:
    """Version, commit and whether the engine had uncommitted changes."""
    from battery_analysis import APP_NAME
    commit = _git("rev-parse", "HEAD")
    status = _git("status", "--porcelain", "--", "battery_analysis", "pyproject.toml")
    return {
        "engine": APP_NAME,
        "version": engine_version(),
        "commit": commit,
        "uncommitted_changes": bool(status) if status is not None else None,
        "engine_path": str(ENGINE_ROOT),
        "run_at": datetime.now().isoformat(timespec="seconds"),
    }
