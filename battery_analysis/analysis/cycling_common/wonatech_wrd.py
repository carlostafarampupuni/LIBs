"""
WonATech raw files (.wrd, Smart Interface / WBCS3000), read directly: no export needed.

A .wrd file is two .NET headers followed by the data records:
    1. DataFileHeader  instrument, start, the whole test schedule, and the cell report
                       the operator typed in (name, cell type, weight, area)
    2. DataHeader      the name and type of every data column
    3. records         one after another until the end of the file

The headers are read as plain data (nothing in the file is ever executed), and the
records are read with the columns the file itself declares, so another column set
still reads. Checked on WBCS3000Le32 files, app version 1.8.9.0: no bytes left over,
and the integral of the current matches the cycler's own capacity.

    w = WrdFile("cell.wrd")
    w.info()             name, weight, schedule in words
    w.data               time_h, voltage_V, current_mA, charge_mAh, discharge_mAh, cycle, step, ...
    w.steps()            one row per step
    w.cc_cv()            how much capacity went in at constant current and at constant voltage

Sign: positive current = the instrument's "charge". In a half cell (electrode vs Li)
that is DElithiation; the negative current, its "discharge", is lithiation.
"""
from __future__ import annotations

import re
import struct
from pathlib import Path

import numpy as np
import pandas as pd

from .models import CyclingSeries

_PRIM = {1: ("?", 1), 2: ("B", 1), 6: ("d", 8), 7: ("h", 2), 8: ("i", 4), 9: ("q", 8), 10: ("b", 1),
         11: ("f", 4), 12: ("q", 8), 13: ("q", 8), 14: ("H", 2), 15: ("I", 4), 16: ("Q", 8)}
_COLUMN = {"System.Int64": "q", "System.Int32": "i", "System.Byte": "B", "System.Double": "d",
           "System.Single": "f", "System.Int16": "h", "System.Boolean": "?"}
_END = object()


class WrdError(ValueError):
    """The file is not a WonATech .wrd file this reader understands."""


class _Net:
    """Just enough of the .NET binary serialisation format (MS-NRBF) to read the headers."""

    def __init__(self, raw: bytes, pos: int):
        self.b, self.p, self.classes, self.objects = raw, pos, {}, {}

    def _u8(self):
        self.p += 1
        return self.b[self.p - 1]

    def _i32(self):
        self.p += 4
        return struct.unpack_from("<i", self.b, self.p - 4)[0]

    def _str(self):
        n = shift = 0
        while True:
            c = self._u8()
            n |= (c & 127) << shift
            shift += 7
            if c < 128:
                break
        self.p += n
        return self.b[self.p - n:self.p].decode("utf-8", "replace")

    def _prim(self, t):
        if t in (5, 18):
            return self._str()
        f, n = _PRIM[t]
        self.p += n
        return struct.unpack_from("<" + f, self.b, self.p - n)[0]

    def _types(self, n):
        kinds = [self._u8() for _ in range(n)]
        extra = [self._u8() if k in (0, 7) else self._str() if k == 3 else (self._str(), self._i32()) if k == 4 else None
                 for k in kinds]
        return kinds, extra

    def _members(self, oid, cls):
        out = self.objects[oid] = {}
        for name, kind, extra in zip(*cls):
            key = re.sub(r"^<(.*)>k__BackingField$", r"\1", name)
            out[key] = self._prim(extra) if kind == 0 else self._record()
        return out

    def _array(self, n, kind, extra):
        if kind == 0:
            return [self._prim(extra) for _ in range(n)]
        out = []
        while len(out) < n:
            v = self._record()
            out += [None] * v[1] if isinstance(v, tuple) and v[0] == "nulls" else [v]
        return out

    def _record(self):
        t = self._u8()
        if t == 0:
            self.p += 16
            return self._record()
        if t == 12:
            self._i32(), self._str()
            return self._record()
        if t in (4, 5):
            oid = self._i32()
            self._str()
            names = [self._str() for _ in range(self._i32())]
            kinds, extra = self._types(len(names))
            if t == 5:
                self._i32()
            self.classes[oid] = (names, kinds, extra)
            return self._members(oid, self.classes[oid])
        if t == 1:
            oid, like = self._i32(), self._i32()
            self.classes[oid] = self.classes[like]
            return self._members(oid, self.classes[like])
        if t == 6:
            oid = self._i32()
            self.objects[oid] = self._str()
            return self.objects[oid]
        if t == 7:
            oid, kind, rank = self._i32(), self._u8(), self._i32()
            sizes = [self._i32() for _ in range(rank)]
            if kind >= 3:
                [self._i32() for _ in range(rank)]
            (k,), (e,) = self._types(1)
            self.objects[oid] = self._array(int(np.prod(sizes)), k, e)
            return self.objects[oid]
        if t == 8:
            return self._prim(self._u8())
        if t == 9:
            return ("ref", self._i32())
        if t == 10:
            return None
        if t == 11:
            return _END
        if t == 13:
            return ("nulls", self._u8())
        if t == 14:
            return ("nulls", self._i32())
        if t in (15, 16, 17):
            oid, n = self._i32(), self._i32()
            self.objects[oid] = self._array(n, 0, self._u8()) if t == 15 else self._array(n, 2, None)
            return self.objects[oid]
        raise WrdError(f"unknown header record {t} at byte {self.p - 1}")

    def read(self):
        root = self._record()
        while self._record() is not _END:
            pass
        return self._resolve(root)

    def _resolve(self, v, seen=()):
        if isinstance(v, tuple) and v[0] == "ref":
            return None if v[1] in seen else self._resolve(self.objects.get(v[1]), seen + (v[1],))
        if isinstance(v, dict):
            if set(v) >= {"_items", "_size"}:                       # a .NET List: only the used part
                return [self._resolve(x, seen) for x in self._resolve(v["_items"], seen)[:v["_size"]]]
            if set(v) == {"value__"}:                               # an enum
                return v["value__"]
            return {k: self._resolve(x, seen) for k, x in v.items()}
        if isinstance(v, list):
            return [self._resolve(x, seen) for x in v]
        return v


def is_wrd(path) -> bool:
    try:
        with open(path, "rb") as f:
            return b"WbcsFile" in f.read(200)
    except OSError:
        return False


class WrdFile:
    def __init__(self, path):
        self.path = Path(path)
        raw = self.path.read_bytes()
        if b"WbcsFile" not in raw[:200]:
            raise WrdError(f"{self.path.name}: not a WonATech .wrd file")
        try:
            net = _Net(raw, 0)
            self.header = net.read()
            net2 = _Net(raw, net.p)
            columns = net2.read()["ColumnList"]
            self.data, left = self._records(raw, net2.p, [(c["Name"], c["DataType"]["Data"]) for c in columns])
        except (KeyError, IndexError, TypeError, struct.error) as e:
            raise WrdError(f"{self.path.name}: a .wrd version this reader does not know ({e!r})") from e
        if left:
            print(f"⚠️  {self.path.name}: {left} bytes at the end were not a complete record (file copied while running?)")

    def _records(self, raw, pos, columns):
        parts, fmt = [], "<"                       # fixed blocks, split where a text column sits
        for _, t in columns:
            if t == "System.String":
                parts += [struct.Struct(fmt), None]
                fmt = "<"
            else:
                fmt += _COLUMN[t]
        parts.append(struct.Struct(fmt))
        rows, end = [], len(raw)
        while pos < end:
            row, p = [], pos
            for part in parts:
                if part is None:
                    if p >= end:
                        break
                    n = raw[p]
                    row.append(raw[p + 1:p + 1 + n].decode("utf-8", "replace"))
                    p += 1 + n
                else:
                    if p + part.size > end:
                        break
                    row += part.unpack_from(raw, p)
                    p += part.size
            if len(row) < len(columns):
                break
            rows.append(row)
            pos = p
        d = pd.DataFrame(rows, columns=[n for n, _ in columns])
        scale = 1 / 3.6 if self.header.get("UnitCoulomb") else 1e3            # C or Ah -> mAh
        out = pd.DataFrame({
            "time_h": d["TEST TIME"] / 3.6e10, "step_time_h": d["STEP TIME"] / 3.6e10,
            "cycle": d["CYCLE INDEX"] + 1, "step": d["TOTAL STEP"], "schedule_step": d["STEP INDEX"],
            "voltage_V": d["VOLTAGE"], "current_mA": d["CURRENT"] * 1e3,
            "charge_mAh": d["CHARGE Q"] * scale, "discharge_mAh": d["DISCHARGE Q"] * scale})
        if "TEMPERATURE" in d:
            out["temperature_C"] = d["TEMPERATURE"]
        return out, end - pos

    # ── what the operator typed in ──────────────────────────────────
    @property
    def report(self) -> dict:
        return self.header.get("StartReport") or {}

    @property
    def name(self) -> str:
        return (self.report.get("Name") or self.path.stem).strip()

    @property
    def weight_g(self) -> float | None:
        w = self.report.get("CellWeight")
        return float(w) if w else None

    def schedule(self) -> list[str]:
        """The test schedule in words (types seen so far; others are shown by number)."""
        out = []
        for seq in self.header["SeqDataSet"]["SeqDataList"]:
            for i, s in enumerate(((seq or {}).get("SchData") or {}).get("SchStepList") or []):
                c = s["Control"]
                loop = c.get("Loop") or {}
                if loop.get("Type") == 1:
                    text = f"rest, then repeat from {s['CutOffCondsList'][0]['TurnStep']}, {loop['Count']} times"
                elif c["Type"] == 13:
                    text = (f"CC-CV: {c['Value'] * 1e3:g} mA to {c['Value2'] * 1e3:g} mV, "
                            f"hold until {abs(c['Value3']) * 1e6:g} uA")
                elif c["Type"] == 0:
                    text = f"CC: {c['Value'] * 1e3:g} mA to {s['CutOffCondsList'][0]['CutOff1']['Value']:g} V"
                elif c["Type"] == 7:
                    text = f"rest {s['CutOffCondsList'][0]['CutOff1']['TimeValue'] / 6e8:g} min"
                else:
                    text = f"step type {c['Type']}, value {c['Value']:g}"
                out.append(f"{i + 1}. {text}")
        return out

    def info(self) -> None:
        print(f"{self.path.name}\n  cell: {self.name} ({self.report.get('CellType') or 'type not given'})")
        w = self.weight_g
        print(f"  weight typed into the cycler: {w * 1e3:g} mg" if w else "  no weight in the file")
        print(f"  {self.data['time_h'].iloc[-1]:.0f} h recorded, in cycle {self.data['cycle'].max()}")
        print("  " + "\n  ".join(self.schedule()))

    # ── tables ──────────────────────────────────────────────────────
    def steps(self) -> pd.DataFrame:
        d = self.data
        g = d.groupby(["cycle", "step"])
        t = pd.DataFrame({
            "current_mA": g["current_mA"].agg(lambda x: x.iloc[len(x) // 2] if len(x) < 3 else x.loc[x.abs().idxmax()]),
            "hours": g["step_time_h"].max(), "V_start": g["voltage_V"].first(), "V_end": g["voltage_V"].last(),
            "current_end_mA": g["current_mA"].last()})
        t["mode"] = np.where(t["current_mA"] < -1e-6, "discharge", np.where(t["current_mA"] > 1e-6, "charge", "rest"))
        t["complete"] = True
        if t["mode"].iloc[-1] != "rest":
            t.loc[t.index[-1], "complete"] = False                 # still running when the file was copied
        return t

    def complete_cycles(self) -> list[int]:
        s = self.steps().reset_index()
        ok = []
        for c, g in s.groupby("cycle"):
            if {"charge", "discharge"} <= set(g["mode"]) and g["complete"].all():
                ok.append(int(c))
        return ok

    def cc_cv(self, mode: str = "discharge", tolerance: float = 0.02) -> pd.DataFrame:
        """
        Per cycle: capacity and hours passed at constant current, and in the hold after it.
        mode "discharge" is lithiation in a half cell. A point belongs to CC while the
        current is within `tolerance` of the step's set current.
        """
        col, rows = f"{mode}_mAh", []
        s = self.steps()
        for (c, k), r in s[(s["mode"] == mode) & s["complete"]].iterrows():
            g = self.data[(self.data["cycle"] == c) & (self.data["step"] == k)]
            i = g["current_mA"].abs()
            cc = g[i >= i.max() * (1 - tolerance)]
            before = self.data[(self.data["cycle"] == c) & (self.data["step"] < k)][col]
            q0 = before.max() if len(before) else 0.0
            rows.append({"cycle": c, "current_mA": i.max(), "cc_mAh": cc[col].iloc[-1] - q0 if len(cc) else 0.0,
                         "total_mAh": g[col].iloc[-1], "cc_h": cc["step_time_h"].max(), "total_h": g["step_time_h"].max()})
        t = pd.DataFrame(rows).groupby("cycle", as_index=False).agg(
            {"current_mA": "max", "cc_mAh": "sum", "total_mAh": "max", "cc_h": "sum", "total_h": "sum"})
        t["cv_mAh"] = t["total_mAh"] - t["cc_mAh"]
        t["cc_pct"], t["cv_time_pct"] = 100 * t["cc_mAh"] / t["total_mAh"], 100 * (1 - t["cc_h"] / t["total_h"])
        return t

    def series(self, sample: str, active_mass_g: float, electrode_type: str = "cathode") -> CyclingSeries:
        """Complete cycles only, in mAh/g. anode: 'charge' = lithiation (the instrument's discharge)."""
        d = self.data[self.data["cycle"].isin(self.complete_cycles())].groupby("cycle")[["charge_mAh", "discharge_mAh"]].max()
        ch, dis = (d["discharge_mAh"], d["charge_mAh"]) if electrode_type == "anode" else (d["charge_mAh"], d["discharge_mAh"])
        q = lambda x: x.to_numpy() / active_mass_g
        return CyclingSeries(sample, d.index.to_numpy(), q(ch), q(dis),
                             100 * dis.to_numpy() / ch.to_numpy(), self.path)

    def profile(self, cycle: int, mode: str, active_mass_g: float, electrode_type: str = "cathode"):
        """(voltage, capacity in mAh/g) of one cycle, or (None, None)."""
        inst = {"charge": "discharge", "discharge": "charge"}[mode] if electrode_type == "anode" else mode
        s = self.steps()
        keys = [k for (c, k), r in s.iterrows() if c == cycle and r["mode"] == inst and r["complete"]]
        g = self.data[(self.data["cycle"] == cycle) & self.data["step"].isin(keys)]
        if g.empty:
            return None, None
        return g["voltage_V"].to_numpy(), g[f"{inst}_mAh"].to_numpy() / active_mass_g


def _cc_profile(self, cycle: int, mode: str, active_mass_g: float, electrode_type: str = "cathode", tolerance: float = 0.02):
    """(voltage, capacity in mAh/g, current in mA) of the constant-current part only: in a voltage
    hold dV = 0, so dQ/dV has no meaning there. (None, None, None) if the cycle is not complete."""
    inst = {"charge": "discharge", "discharge": "charge"}[mode] if electrode_type == "anode" else mode
    s = self.steps()
    keys = [k for (c, k), r in s.iterrows() if c == cycle and r["mode"] == inst and r["complete"]]
    g = self.data[(self.data["cycle"] == cycle) & self.data["step"].isin(keys)]
    if g.empty:
        return None, None, None
    i = g["current_mA"].abs()
    g = g[i >= i.max() * (1 - tolerance)]
    return g["voltage_V"].to_numpy(), g[f"{inst}_mAh"].to_numpy() / active_mass_g, float(i.max())


WrdFile.cc_profile = _cc_profile


def find_wrd_cells(data_dir, wrd_files=()) -> list[dict]:
    """The cells of one batch: the YAML's wrd_files list, or every .wrd in the folder under its own name."""
    data_dir, cells = Path(data_dir), []
    if wrd_files:
        for w in wrd_files:
            hits = [p for p in sorted(data_dir.glob("*.wrd")) if w.file in p.name]
            if len(hits) != 1:
                print(f"⚠️  wrd_files: {w.file!r} matches {len(hits)} files in {data_dir}, skipped (needs exactly one)")
                continue
            cells.append({"path": hits[0], "sample": w.sample, "replicate": w.replicate, "mass": w.active_mass_g})
    else:
        cells = [{"path": p, "sample": p.stem, "replicate": 1, "mass": None} for p in sorted(data_dir.glob("*.wrd")) if is_wrd(p)]
    out = []
    for c in cells:
        try:
            c["wrd"] = WrdFile(c["path"])
        except WrdError as e:
            print(f"⚠️  {e}")
            continue
        c["mass_from_file"] = c["mass"] is None
        c["mass"] = c["mass"] or c["wrd"].weight_g
        if not c["mass"]:
            print(f"⚠️  {c['path'].name}: no weight in the file and no active_mass_g in cycle.yaml, skipped")
            continue
        out.append(c)
    typed = [c["mass"] for c in out if c["mass_from_file"]]
    if typed:
        same = " All cells have the same one, so it may be a default." if len(typed) > 1 and len(set(typed)) == 1 else ""
        print(f"⚠️  Using the weight typed into the cycler ({', '.join(f'{m * 1e3:g} mg' for m in sorted(set(typed)))}).{same} "
              "Check that it is the ACTIVE mass, or set active_mass_g in cycle.yaml.")
    return out
