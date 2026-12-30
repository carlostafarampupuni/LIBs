"""A saved YAML is used by the next notebook cell; a broken one keeps the old settings."""
import os
from pathlib import Path

from battery_analysis.config import live


class Thing:
    _what = "thing"

    def __init__(self, path):
        self.path = Path(path)
        self._reload([])
        live.watch(self, path)

    def _yaml_files(self):
        return [self.path]

    def _reload(self, changed):
        self.value = int(self.path.read_text())


def save(path, text):
    before = path.stat().st_mtime_ns if path.exists() else 0
    path.write_text(text)
    os.utime(path, ns=(before + 10**9, before + 10**9))


def test_reload_and_mistake(tmp_path, capsys):
    f = tmp_path / "a.yaml"
    save(f, "1")
    t = Thing(f)
    live.check()
    assert t.value == 1 and capsys.readouterr().out == ""
    save(f, "2")
    live.check()
    assert t.value == 2 and "reloaded" in capsys.readouterr().out
    save(f, "two")
    live.check()
    assert t.value == 2 and "mistake" in capsys.readouterr().out
    live.check()
    assert capsys.readouterr().out == ""      # said once, not before every cell
    save(f, "3")
    live.check()
    assert t.value == 3
