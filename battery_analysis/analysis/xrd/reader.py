"""
Read an XRD pattern from whatever file the diffractometer (or its software)
wrote, without being told the format.

The format is recognised from the file's CONTENT first and its extension
second, so a renamed file still reads:

    Panalytical  .xrdml          XML, <positions axis="2Theta"> + <intensities>/<counts>
    Bruker       .brml           a zip holding RawData*.xml with <Datum> rows
    Bruker       .uxd            text, _2THETA/_COUNTS blocks or plain pairs
    Rigaku       .ras / .asc     text, *RAS_INT_START ... *RAS_INT_END
    any          .xy .csv .txt .dat .asc .prn ...
                                 text with two (or more) numeric columns,
                                 any delimiter, any header lines
    any          .xlsx / .xls    first sheet, first two numeric columns

Binary Bruker .raw (v3/v4) is not decoded: export it from DIFFRAC.EVA as
.xy or .brml instead (the error message says so). A .raw that is really
text (some instruments write text .raw files) reads like any other text.

Every reader returns an XRDPattern: 2θ in degrees (ascending), intensity
in counts (or whatever the file had), and whatever metadata the file
carried (wavelength in Å when the file states it).
"""
from __future__ import annotations

import re
import xml.etree.ElementTree as ET
import zipfile
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd


class XRDReadError(ValueError):
    """The file could not be read as an XRD pattern; the message says why."""


@dataclass
class XRDPattern:
    two_theta: np.ndarray
    intensity: np.ndarray
    source_format: str
    wavelength_A: float | None = None      # only when the file itself states it
    meta: dict = field(default_factory=dict)

    def __len__(self) -> int:
        return len(self.two_theta)


# File types that are never XRD patterns: skipped quietly when scanning a folder.
IGNORED_SUFFIXES = {
    ".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".gif", ".svg", ".pdf",
    ".doc", ".docx", ".ppt", ".pptx", ".md", ".yaml", ".yml", ".json", ".log",
    ".ini", ".py", ".ipynb", ".zip",
}


def read_xrd(path: str | Path) -> XRDPattern:
    """Read one XRD file in any supported format; raise XRDReadError if not possible."""
    path = Path(path)
    if not path.is_file():
        raise XRDReadError(f"{path} is not a file")
    head = path.read_bytes()[:4096]

    if head.startswith(b"PK"):                       # zip container
        if path.suffix.lower() in (".xlsx", ".xlsm"):
            pattern = _read_excel(path)
        else:
            pattern = _read_brml(path)
    elif head[:8] == b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1":   # old binary .xls
        pattern = _read_excel(path)
    elif head.startswith(b"RAW") and not _looks_like_text(head):
        raise XRDReadError(
            f"{path.name}: Bruker binary .raw files are not read directly. "
            "Open it in DIFFRAC.EVA and export it as .xy (or .brml), then put that file here."
        )
    elif not _looks_like_text(head):
        raise XRDReadError(f"{path.name}: binary file in a format LIBs does not know")
    else:
        text = _decode(path.read_bytes())
        stripped = text.lstrip()
        if stripped.startswith("<") and "xrdMeasurement" in text[:20000]:
            pattern = _read_xrdml(text)
        elif "*RAS_INT_START" in text or "*RAS_DATA_START" in text:
            pattern = _read_ras(text)
        elif "_2THETA" in text.upper() and ("_START" in text.upper() or "_STEPSIZE" in text.upper()):
            pattern = _read_uxd(text)
        else:
            pattern = _read_columns(text, path.name)

    return _clean(pattern, path.name)


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def _looks_like_text(head: bytes) -> bool:
    if not head:
        return False
    if head.startswith((b"\xff\xfe", b"\xfe\xff", b"\xef\xbb\xbf")):
        return True
    if b"\x00" in head:
        return False
    printable = sum(32 <= b < 127 or b in (9, 10, 13) for b in head)
    return printable / len(head) > 0.9


def _decode(raw: bytes) -> str:
    for enc in ("utf-8-sig", "utf-16", "cp949", "latin-1"):
        try:
            text = raw.decode(enc)
        except UnicodeDecodeError:
            continue
        if enc == "utf-16" and not raw.startswith((b"\xff\xfe", b"\xfe\xff")):
            continue
        return text
    return raw.decode("latin-1", errors="replace")


def _clean(p: XRDPattern, name: str) -> XRDPattern:
    """Ascending 2θ, finite values only, duplicates averaged; sanity-checked."""
    x = np.asarray(p.two_theta, dtype=float)
    y = np.asarray(p.intensity, dtype=float)
    n = min(len(x), len(y))
    x, y = x[:n], y[:n]
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    if len(x) < 10:
        raise XRDReadError(f"{name}: fewer than 10 data points found")
    order = np.argsort(x, kind="stable")
    x, y = x[order], y[order]
    if np.any(np.diff(x) == 0):
        df = pd.DataFrame({"x": x, "y": y}).groupby("x", as_index=False)["y"].mean()
        x, y = df["x"].to_numpy(), df["y"].to_numpy()
    if x.min() < -5 or x.max() > 180:
        raise XRDReadError(
            f"{name}: first column runs {x.min():.4g}…{x.max():.4g}, which is not 2θ in degrees"
        )
    p.two_theta, p.intensity = x, y
    return p


def _float(s) -> float | None:
    try:
        return float(str(s).strip().replace(",", "."))
    except (TypeError, ValueError):
        return None


# ---------------------------------------------------------------------------
# Panalytical .xrdml
# ---------------------------------------------------------------------------

def _strip_ns(root: ET.Element) -> None:
    for el in root.iter():
        if "}" in el.tag:
            el.tag = el.tag.split("}", 1)[1]


def _read_xrdml(text: str) -> XRDPattern:
    # Drop the <?xml ... encoding=...?> line: the text is already decoded.
    root = ET.fromstring(re.sub(r"^\s*<\?xml[^>]*\?>", "", text).encode("utf-8"))
    _strip_ns(root)
    scan = root.find(".//scan")
    if scan is None:
        raise XRDReadError("xrdml: no <scan> element")
    dp = scan.find(".//dataPoints")
    y_el = dp.find("intensities") if dp is not None else None
    if y_el is None and dp is not None:
        y_el = dp.find("counts")
    if y_el is None or not (y_el.text or "").strip():
        raise XRDReadError("xrdml: no <intensities> or <counts>")
    y = np.array(y_el.text.split(), dtype=float)

    # counting time per step: intensities are counts; keep them as they are
    pos = None
    for p in dp.findall("positions"):
        if p.get("axis", "").lower() in ("2theta", "2theta-omega", "2θ"):
            pos = p
            break
    if pos is None:
        raise XRDReadError("xrdml: no 2Theta positions")
    listed = pos.find("listPositions")
    if listed is not None and listed.text:
        x = np.array(listed.text.split(), dtype=float)
    else:
        start = _float(pos.findtext("startPosition"))
        end = _float(pos.findtext("endPosition"))
        if start is None or end is None:
            raise XRDReadError("xrdml: 2Theta start/end missing")
        x = np.linspace(start, end, len(y))

    wl = None
    usedwl = root.find(".//usedWavelength")
    if usedwl is not None:
        a1 = _float(usedwl.findtext("kAlpha1"))
        a2 = _float(usedwl.findtext("kAlpha2"))
        ratio = _float(usedwl.findtext("ratioKAlpha2KAlpha1"))
        # Report Kα1: peak positions are fitted to the Kα1 line (the stronger one).
        wl = a1 if a1 else None
        meta = {"kAlpha1": a1, "kAlpha2": a2, "ratio_ka2_ka1": ratio}
    else:
        meta = {}
    anode = root.find(".//anodeMaterial")
    if anode is not None and anode.text:
        meta["anode"] = anode.text.strip()
    return XRDPattern(x, y, "Panalytical xrdml", wl, meta)


# ---------------------------------------------------------------------------
# Bruker .brml (zip of XML)
# ---------------------------------------------------------------------------

def _read_brml(path: Path) -> XRDPattern:
    try:
        zf = zipfile.ZipFile(path)
    except zipfile.BadZipFile as e:
        raise XRDReadError(f"{path.name}: not a readable zip/brml ({e})")
    names = [n for n in zf.namelist() if re.search(r"RawData\d*\.xml$", n, re.I)]
    if not names:
        raise XRDReadError(f"{path.name}: no RawData*.xml inside (not a Bruker .brml?)")
    root = ET.fromstring(zf.read(sorted(names)[0]))
    _strip_ns(root)

    # Which column of each <Datum> is 2θ? Read it from <DataView>/<ScanAxisInfo> when
    # present; the common layout is "time, enabled, 2Theta, Theta, counts".
    rows = [d.text.split(",") for d in root.iter("Datum") if d.text]
    if not rows:
        raise XRDReadError(f"{path.name}: no <Datum> rows")
    arr = np.array([[_float(v) for v in r] for r in rows], dtype=float)
    axis_ids = [a.get("AxisId") or a.get("AxisName") or "" for a in root.iter("ScanAxisInfo")]
    if "TwoTheta" in axis_ids:
        # scan-axis values sit right after the 2 leading columns, counts are last
        x_col = 2 + axis_ids.index("TwoTheta")
    else:
        x_col = 2 if arr.shape[1] >= 4 else 0
    x, y = arr[:, x_col], arr[:, -1]

    wl = None
    for tag in ("WaveLengthAlpha1", "WavelengthAlpha1"):
        el = root.find(f".//{tag}")
        if el is not None:
            wl = _float(el.get("Value") or el.text)
            break
    return XRDPattern(x, y, "Bruker brml", wl, {})


# ---------------------------------------------------------------------------
# Rigaku .ras
# ---------------------------------------------------------------------------

def _read_ras(text: str) -> XRDPattern:
    xs, ys, inside, meta = [], [], False, {}
    wl = None
    for line in text.splitlines():
        s = line.strip()
        if s.startswith("*RAS_INT_START"):
            inside = True
            continue
        if s.startswith("*RAS_INT_END"):
            inside = False
            continue
        if inside:
            parts = s.split()
            if len(parts) >= 2:
                x, y = _float(parts[0]), _float(parts[1])
                att = _float(parts[2]) if len(parts) >= 3 else 1.0
                if x is not None and y is not None:
                    xs.append(x)
                    ys.append(y * (att or 1.0))   # 3rd column = attenuator factor
        elif s.startswith("*HW_XG_WAVE_LENGTH_ALPHA1"):
            wl = _float(s.split(None, 1)[1].strip('" ')) if len(s.split(None, 1)) > 1 else None
        elif s.startswith("*HW_XG_TARGET_NAME"):
            meta["anode"] = s.split(None, 1)[1].strip('" ') if len(s.split(None, 1)) > 1 else None
    if not xs:
        raise XRDReadError("ras: no data between *RAS_INT_START and *RAS_INT_END")
    return XRDPattern(np.array(xs), np.array(ys), "Rigaku ras", wl, meta)


# ---------------------------------------------------------------------------
# Bruker .uxd (text)
# ---------------------------------------------------------------------------

def _read_uxd(text: str) -> XRDPattern:
    start = step = None
    wl = None
    xs, ys, counts_only = [], [], []
    for line in text.splitlines():
        s = line.strip()
        if not s or s.startswith(";"):
            continue
        if s.startswith("_"):
            key, _, val = s.partition("=")
            key, val = key.strip().upper(), val.strip()
            if key == "_START":
                start = _float(val)
            elif key == "_STEPSIZE":
                step = _float(val)
            elif key in ("_WL1", "_WLA1"):
                wl = _float(val)
            continue
        nums = [_float(v) for v in s.split()]
        nums = [v for v in nums if v is not None]
        if len(nums) >= 2:
            xs.append(nums[0]); ys.append(nums[1])
        elif len(nums) == 1:
            counts_only.append(nums[0])
    if xs:
        return XRDPattern(np.array(xs), np.array(ys), "Bruker uxd", wl, {})
    if counts_only and start is not None and step:
        y = np.array(counts_only)
        return XRDPattern(start + step * np.arange(len(y)), y, "Bruker uxd", wl, {})
    raise XRDReadError("uxd: no data rows")


# ---------------------------------------------------------------------------
# Any text with numeric columns (.xy, .csv, .txt, .dat, .asc, ...)
# ---------------------------------------------------------------------------

_NUM = r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?"
_SPLIT = re.compile(r"[,\t; ]+")
_Y_NAMES = ("intens", "count", "cps", "int.", "i(", "yobs", "y_obs")


def _numeric_row(line: str, decimal_comma: bool) -> list[float] | None:
    s = line.strip()
    if not s:
        return None
    if decimal_comma:
        # "12,34;567,8" or "12,34\t567,8": commas are decimal points
        s = s.replace(",", ".")
    parts = [p for p in _SPLIT.split(s) if p]
    vals = []
    for p in parts:
        if not re.fullmatch(_NUM, p):
            return None
        vals.append(float(p))
    return vals if len(vals) >= 1 else None


def _read_columns(text: str, name: str) -> XRDPattern:
    lines = text.splitlines()
    # Decimal comma if numbers look like "12,345" and fields are split by ; or tab.
    sample = "\n".join(lines[:400])
    decimal_comma = bool(re.search(r"\d,\d+[;\t]", sample)) and not re.search(r"\d\.\d+[,;\t]", sample)

    rows: list[list[float]] = []
    header_line = None
    best_rows: list[list[float]] = []
    best_header = None
    last_text_line = None
    for line in lines:
        vals = _numeric_row(line, decimal_comma)
        if vals is not None and len(vals) >= 2:
            if not rows:
                header_line = last_text_line
            if rows and len(vals) != len(rows[0]):
                if len(rows) > len(best_rows):
                    best_rows, best_header = rows, header_line
                rows, header_line = [], last_text_line
            rows.append(vals)
        else:
            if len(rows) > len(best_rows):
                best_rows, best_header = rows, header_line
            rows = []
            if line.strip():
                last_text_line = line
    if len(rows) > len(best_rows):
        best_rows, best_header = rows, header_line

    if len(best_rows) < 10:
        raise XRDReadError(f"{name}: no block of two or more numeric columns found")
    arr = np.array(best_rows, dtype=float)
    x_col, y_col = _pick_columns(arr, best_header)
    wl = _wavelength_from_text(text)
    return XRDPattern(arr[:, x_col], arr[:, y_col], "text columns", wl,
                      {"columns": arr.shape[1], "x_col": x_col, "y_col": y_col})


def _pick_columns(arr: np.ndarray, header: str | None) -> tuple[int, int]:
    """2θ = the first column that is monotonic and inside 0–180°; intensity = a column
    whose header says intensity/counts, else the next column."""
    ncol = arr.shape[1]
    x_col = 0
    for c in range(ncol):
        col = arr[:, c]
        d = np.diff(col)
        if 0 <= col.min() and col.max() <= 180 and (np.all(d > 0) or np.all(d < 0)):
            x_col = c
            break
    y_col = None
    if header:
        cells = [h.strip().lower() for h in _SPLIT.split(header.strip()) if h.strip()]
        if len(cells) == ncol:
            for c, h in enumerate(cells):
                if c != x_col and any(k in h for k in _Y_NAMES):
                    y_col = c
                    break
    if y_col is None:
        y_col = x_col + 1 if x_col + 1 < ncol else (0 if x_col != 0 else 1)
    return x_col, y_col


def _wavelength_from_text(text: str) -> float | None:
    m = re.search(r"(?:wave\s*length|lambda|kalpha1|k-alpha1|wl1)[^0-9\n]{0,20}(" + _NUM + ")",
                  text[:5000], re.I)
    if m:
        v = _float(m.group(1))
        if v and 0.3 < v < 3.0:     # Å; anything else is not a lab X-ray wavelength
            return v
    return None


# ---------------------------------------------------------------------------
# Excel
# ---------------------------------------------------------------------------

def _read_excel(path: Path) -> XRDPattern:
    try:
        df = pd.read_excel(path, sheet_name=0, header=None)
    except Exception as e:  # noqa: BLE001 — any reader failure is "not readable"
        raise XRDReadError(f"{path.name}: could not open workbook ({e})")
    num = df.apply(pd.to_numeric, errors="coerce")
    keep = num.columns[num.notna().sum() >= 10]
    num = num[keep].dropna(how="any")
    if num.shape[1] < 2 or len(num) < 10:
        raise XRDReadError(f"{path.name}: no two numeric columns in the first sheet")
    arr = num.to_numpy(dtype=float)
    header_row = df.iloc[: max(0, num.index[0])]
    header = None
    if len(header_row):
        header = "\t".join(str(v) for v in header_row.iloc[-1][keep].tolist())
    x_col, y_col = _pick_columns(arr, header)
    return XRDPattern(arr[:, x_col], arr[:, y_col], "Excel", None, {})


def read_bytes_as_text(data: bytes, name: str = "pasted") -> XRDPattern:
    """Read a pattern from bytes in memory (used by tests and quick checks)."""
    return _clean(_read_columns(_decode(data), name), name)


__all__ = ["XRDPattern", "XRDReadError", "read_xrd", "IGNORED_SUFFIXES", "read_bytes_as_text"]
