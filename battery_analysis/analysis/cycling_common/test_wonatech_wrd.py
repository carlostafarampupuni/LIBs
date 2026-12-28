"""Self-test for the .wrd reader: a file built here with known numbers must read back exactly.
Run:  python -m battery_analysis.analysis.cycling_common.test_wonatech_wrd   (or pytest)"""
import struct
import tempfile
from pathlib import Path

from battery_analysis.analysis.cycling_common.wonatech_wrd import WrdError, WrdFile


def _s(t):
    b = t.encode()
    return bytes([len(b)]) + b


def _obj(oid, cls, members):
    """One class record whose members are all strings, doubles, booleans or nested records (bytes)."""
    out = b"\x05" + struct.pack("<i", oid) + _s(cls) + struct.pack("<i", len(members)) + b"".join(_s(k) for k in members)
    kind = {str: b"\x01", float: b"\x00", bool: b"\x00", bytes: b"\x02"}
    out += b"".join(kind[type(v)] for v in members.values())
    out += b"".join({float: b"\x06", bool: b"\x01"}[type(v)] for v in members.values() if type(v) in (float, bool))
    out += struct.pack("<i", 2)
    for i, v in enumerate(members.values()):
        out += (b"\x06" + struct.pack("<i", oid * 100 + i) + _s(v) if isinstance(v, str)
                else struct.pack("<d", v) if isinstance(v, float) else struct.pack("<?", v) if isinstance(v, bool) else v)
    return out


def _file(records):
    head = b"\x00" + struct.pack("<iiii", 1, -1, 1, 0) + b"\x0c" + struct.pack("<i", 2) + _s("WbcsFile")
    rep = _obj(5, "TestReport", {"Name": "Demo", "CellType": "coin", "CellWeight": 0.002})
    one = head + _obj(1, "DataFileHeader", {"UnitCoulomb": False, "StartReport": rep}) + b"\x0b"
    cols = [("TEST TIME", "System.Int64"), ("STEP TIME", "System.Int64"), ("CYCLE INDEX", "System.Int32"),
            ("TOTAL STEP", "System.Int32"), ("STEP INDEX", "System.Int32"), ("I RANGE", "System.String"),
            ("VOLTAGE", "System.Double"), ("CURRENT", "System.Double"), ("CHARGE Q", "System.Double"), ("DISCHARGE Q", "System.Double")]
    items = b"".join(_obj(20 + 2 * i, f"C{i}", {"Name": n, "DataType": _obj(21 + 2 * i, f"T{i}", {"Data": t})}) for i, (n, t) in enumerate(cols))
    arr = b"\x10" + struct.pack("<ii", 9, len(cols)) + items
    two = head + _obj(1, "DataHeader", {"ColumnList": arr}) + b"\x0b"
    body = b"".join(struct.pack("<qqiii", int(t * 3.6e10), int(st * 3.6e10), c, k, 0) + _s("1mA") + struct.pack("<dddd", v, i / 1e3, qc / 1e3, qd / 1e3)
                    for t, st, c, k, v, i, qc, qd in records)
    return one + two + body


#       time step_time cycle step V     mA    Qch  Qdis (mAh)
DEMO = [(0.0, 0.0, 0, 1, 1.0, -1.0, 0.0, 0.0), (1.0, 1.0, 0, 1, 0.005, -1.0, 0.0, 1.0),     # CC: 1 mAh in 1 h
        (2.0, 2.0, 0, 1, 0.005, -0.4, 0.0, 1.6), (3.0, 3.0, 0, 1, 0.005, -0.1, 0.0, 2.0),   # CV: 1 mAh more in 2 h
        (3.1, 0.1, 0, 2, 0.1, 0.0, 0.0, 2.0),
        (3.1, 0.0, 0, 3, 0.2, 1.0, 0.0, 2.0), (4.9, 1.8, 0, 3, 2.0, 1.0, 1.8, 2.0), (5.0, 0.1, 0, 4, 1.0, 0.0, 1.8, 2.0),
        (5.1, 0.0, 1, 5, 0.5, -1.0, 0.0, 0.0), (5.6, 0.5, 1, 5, 0.3, -1.0, 0.0, 0.5)]        # still running


def _demo(raw):
    p = Path(tempfile.mkdtemp()) / "demo.wrd"
    p.write_bytes(raw)
    return WrdFile(p)


def test_known_file_reads_back():
    w = _demo(_file(DEMO))
    assert len(w.data) == len(DEMO) and w.name == "Demo" and w.weight_g == 0.002
    assert w.complete_cycles() == [1]                              # the running cycle is left out
    t = w.cc_cv().iloc[0]
    assert (t["cc_mAh"], t["cv_mAh"], t["cc_pct"]) == (1.0, 1.0, 50.0) and round(t["cv_time_pct"]) == 67
    s = w.series("Demo", 0.002, "anode")
    assert round(s.capacity_charge[0]) == 1000 and round(s.capacity_discharge[0]) == 900 and round(s.ce_pct[0]) == 90
    v, q = w.profile(1, "charge", 0.002, "anode")
    assert len(v) == 4 and round(q[-1]) == 1000


def test_cut_off_file_keeps_the_complete_records():
    assert len(_demo(_file(DEMO)[:-20]).data) == len(DEMO) - 1


def test_other_files_are_refused():
    try:
        _demo(b"not a cycler file" * 50)
    except WrdError:
        return
    raise AssertionError("should have been refused")


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok ", name)
