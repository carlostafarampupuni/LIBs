"""
Re-read a YAML file when it changes, without restarting the notebook.

Before each notebook cell runs, every watched object checks its YAML files. If one was
saved since the last cell, the object loads it again and says so. If the file has a mistake,
the old settings stay in use and the mistake is printed. Outside a notebook nothing happens.
"""
from __future__ import annotations

import weakref
from pathlib import Path

_watched: dict = {}          # (kind, yaml path) -> weak reference; a newer object replaces an older one
_registered = None


def stamp(paths) -> dict:
    """{path: (time saved, size)}; a file that is missing (for example, mid-save) is left out."""
    out = {}
    for p in map(Path, paths):
        try:
            s = p.stat()
            out[p] = (s.st_mtime_ns, s.st_size)
        except OSError:
            pass
    return out


def watch(obj, path) -> None:
    """obj needs _yaml_files() -> list of paths, and _reload(changed paths) and _what (its name in the message)."""
    global _registered
    obj._yaml_stamp = stamp(obj._yaml_files())
    _watched[type(obj).__name__, Path(path)] = weakref.ref(obj)
    try:
        from IPython import get_ipython
        shell = get_ipython()
    except ImportError:
        return
    if shell is not None and shell is not _registered:
        shell.events.register("pre_run_cell", lambda *_: check())
        _registered = shell


def check() -> None:
    """Load every watched YAML that changed. Never raises: a bad file must not stop the cell."""
    for key, ref in list(_watched.items()):
        obj = ref()
        if obj is None:
            _watched.pop(key, None)
            continue
        now = stamp(obj._yaml_files())
        changed = [p for p, s in now.items() if obj._yaml_stamp.get(p) != s]
        if not changed:
            continue
        obj._yaml_stamp = {**obj._yaml_stamp, **now}
        names = ", ".join(p.name for p in changed)
        try:
            obj._reload(changed)
            print(f"🔄  {names} changed: {obj._what} reloaded.")
        except Exception as e:
            print(f"⚠️  {names} has a mistake, so the old settings are still in use. Fix it, save, and run the cell again.\n    {type(e).__name__}: {e}")
