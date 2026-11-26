"""
Incoming quality control (IQC): is every cell in a delivery what the supplier promised?

Input: one row per cell, one column per measured number (capacity, internal
resistance, open-circuit voltage, mass, thickness ...). That can be a CSV or
Excel sheet from the incoming-inspection bench, or LIBs' own per-cell feature
table from a cycling dataset.

Each metric gets two independent checks:

1. Spec check (only when you give limits): is the value inside the datasheet
   limits (min / max)? Outside = FAIL.
2. Batch check (always): is the cell an outlier among its own batch? Uses a
   robust z-score, z = 0.6745 · (x − median) / MAD, so one bad cell cannot hide
   by inflating the spread. |z| > outlier_z (default 3.5, Iglewicz & Hoaglin)
   = SUSPECT, provided it is also at least min_rel_dev (0.2 %) from the batch
   median. A cell can be inside the datasheet limits and still be suspect:
   that is the early warning a spec check misses.

Per cell: FAIL if any spec check fails, else SUSPECT if any metric is an
outlier, else PASS. Per metric: mean, standard deviation, control limits
(median ± 3 robust σ) and, with spec limits, Cp/Cpk (process capability:
≥ 1.33 is the usual automotive target).

Spec file (YAML), all keys optional:

    id_column: cell_id
    outlier_z: 3.5
    metrics:
      capacity_ah:     {label: Discharge capacity, unit: Ah, nominal: 5.0, min: 4.85}
      resistance_mohm: {label: AC resistance (1 kHz), unit: mΩ, max: 25}
      ocv_v:           {label: Open-circuit voltage, unit: V, min: 3.55, max: 3.65}

Without a spec file every numeric column gets the batch check only.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

MAD_TO_SIGMA = 1.4826        # MAD × this = σ for normally distributed data
OUTLIER_Z = 3.5
MIN_CELLS_FOR_STATS = 5      # fewer cells than this: no batch check (spec check still runs)
MIN_REL_DEV = 0.002          # an outlier must also be ≥ 0.2 % away from the batch median


@dataclass
class Metric:
    column: str
    label: str = ""
    unit: str = ""
    nominal: float | None = None
    min: float | None = None
    max: float | None = None

    @property
    def name(self) -> str:
        return self.label or self.column

    @property
    def has_spec(self) -> bool:
        return self.min is not None or self.max is not None


@dataclass
class Spec:
    id_column: str | None = None
    outlier_z: float = OUTLIER_Z
    min_rel_dev: float = MIN_REL_DEV
    metrics: list[Metric] = field(default_factory=list)


@dataclass
class IQCResult:
    cells: pd.DataFrame      # one row per cell: verdict, reasons, values, z-scores
    summary: pd.DataFrame    # one row per metric: statistics, limits, capability
    spec: Spec

    @property
    def counts(self) -> dict:
        v = self.cells["verdict"].value_counts()
        return {k: int(v.get(k, 0)) for k in ("PASS", "SUSPECT", "FAIL")}


# ── reading ─────────────────────────────────────────────────────────

def load_spec(path: str | Path | None) -> Spec:
    if path is None:
        return Spec()
    import yaml

    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    metrics = []
    for col, m in (raw.get("metrics") or {}).items():
        m = m or {}
        metrics.append(Metric(column=str(col), label=str(m.get("label", "")), unit=str(m.get("unit", "")),
                              nominal=_num(m.get("nominal")), min=_num(m.get("min")), max=_num(m.get("max"))))
    return Spec(id_column=raw.get("id_column"), outlier_z=float(raw.get("outlier_z", OUTLIER_Z)),
                min_rel_dev=float(raw.get("min_rel_dev", MIN_REL_DEV)), metrics=metrics)


def read_table(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    if path.suffix.lower() in (".xlsx", ".xls"):
        return pd.read_excel(path)
    return pd.read_csv(path, sep=None, engine="python")   # comma, semicolon or tab


def _num(x):
    return None if x is None or x == "" else float(x)


# ── the checks ──────────────────────────────────────────────────────

def robust_z(x: pd.Series) -> pd.Series:
    """
    0.6745·(x − median)/MAD. NaN where x is NaN. When more than half the values are
    identical (MAD = 0, e.g. rounded readings) it falls back to the mean absolute
    deviation (× 1.2533); 0 everywhere if every value is the same.
    """
    v = pd.to_numeric(x, errors="coerce")
    med = v.median()
    mad = (v - med).abs().median()
    if np.isfinite(mad) and mad > 0:
        return 0.6745 * (v - med) / mad
    mean_ad = (v - med).abs().mean()
    if np.isfinite(mean_ad) and mean_ad > 0:
        return (v - med) / (1.253314 * mean_ad)
    return pd.Series(np.where(v.isna(), np.nan, 0.0), index=v.index)


def capability(values: pd.Series, lo: float | None, hi: float | None) -> tuple[float, float]:
    """(Cp, Cpk). Cp needs both limits; Cpk needs at least one. NaN when undefined."""
    v = pd.to_numeric(values, errors="coerce").dropna()
    if len(v) < 2:
        return np.nan, np.nan
    mu, sd = v.mean(), v.std(ddof=1)
    if not sd > 0:
        return np.nan, np.nan
    cp = (hi - lo) / (6 * sd) if lo is not None and hi is not None else np.nan
    sides = [(hi - mu) / (3 * sd)] if hi is not None else []
    sides += [(mu - lo) / (3 * sd)] if lo is not None else []
    return cp, (min(sides) if sides else np.nan)


def inspect(table: pd.DataFrame, spec: Spec | None = None) -> IQCResult:
    spec = spec or Spec()
    df = table.copy()
    id_col = spec.id_column or _guess_id(df)
    ids = df[id_col].astype(str) if id_col in df else pd.Series([f"cell {i + 1}" for i in range(len(df))])

    metrics = spec.metrics or [Metric(c) for c in df.columns
                               if c != id_col and pd.api.types.is_numeric_dtype(df[c]) and df[c].notna().any()]
    missing = [m.column for m in metrics if m.column not in df]
    if missing:
        raise KeyError(f"Columns in the spec but not in the data: {', '.join(missing)}. "
                       f"Columns found: {', '.join(map(str, df.columns))}")

    cells = pd.DataFrame({"cell_id": ids.to_numpy()})
    reasons: list[list[str]] = [[] for _ in range(len(df))]
    fail = np.zeros(len(df), bool)
    suspect = np.zeros(len(df), bool)
    rows = []

    for m in metrics:
        v = pd.to_numeric(df[m.column], errors="coerce").reset_index(drop=True)
        cells[m.column] = v
        unit = f" {m.unit}" if m.unit else ""

        # 1. spec check
        lo_bad = (v < m.min) if m.min is not None else pd.Series(False, index=v.index)
        hi_bad = (v > m.max) if m.max is not None else pd.Series(False, index=v.index)
        no_value = v.isna() & m.has_spec
        for i in np.flatnonzero(lo_bad):
            reasons[i].append(f"{m.name} {_fmt(v[i])}{unit} below spec min {_fmt(m.min)}")
        for i in np.flatnonzero(hi_bad):
            reasons[i].append(f"{m.name} {_fmt(v[i])}{unit} above spec max {_fmt(m.max)}")
        for i in np.flatnonzero(no_value):
            reasons[i].append(f"{m.name} not measured")
        fail |= (lo_bad | hi_bad | no_value).to_numpy()

        # 2. batch check
        n = int(v.notna().sum())
        z = robust_z(v) if n >= MIN_CELLS_FOR_STATS else pd.Series(np.nan, index=v.index)
        cells[f"{m.column}.z"] = z.round(2)
        # an outlier must be unusual (z) AND differ by a practical amount, so a batch
        # with almost no spread does not flag cells that differ in the 4th decimal
        big_enough = (v - v.median()).abs() > spec.min_rel_dev * abs(v.median())
        out = ((z.abs() > spec.outlier_z) & big_enough).fillna(False)
        for i in np.flatnonzero(out):
            side = "high" if z[i] > 0 else "low"
            reasons[i].append(f"{m.name} {_fmt(v[i])}{unit} unusually {side} for this batch (z = {z[i]:.1f})")
        suspect |= out.to_numpy()

        med = v.median()
        sigma = MAD_TO_SIGMA * (v - med).abs().median()
        cp, cpk = capability(v, m.min, m.max)
        rows.append({
            "metric": m.column, "label": m.name, "unit": m.unit, "n": n,
            "mean": v.mean(), "std": v.std(ddof=1), "min_measured": v.min(), "max_measured": v.max(),
            "median": med, "lcl": med - 3 * sigma, "ucl": med + 3 * sigma,
            "spec_min": m.min, "spec_max": m.max, "nominal": m.nominal,
            "out_of_spec": int((lo_bad | hi_bad).sum()), "outliers": int(out.sum()),
            "cp": cp, "cpk": cpk,
            "mean_vs_nominal_pct": (v.mean() / m.nominal - 1) * 100 if m.nominal else np.nan,
        })

    cells.insert(1, "verdict", np.where(fail, "FAIL", np.where(suspect, "SUSPECT", "PASS")))
    cells.insert(2, "reasons", ["; ".join(r) for r in reasons])
    return IQCResult(cells=cells, summary=pd.DataFrame(rows), spec=spec)


def _guess_id(df: pd.DataFrame) -> str | None:
    for c in df.columns:
        if str(c).lower() in ("cell_id", "cell", "id", "serial", "serial_number", "barcode", "sample", "name"):
            return c
    first = df.columns[0] if len(df.columns) else None
    return first if first is not None and not pd.api.types.is_numeric_dtype(df[first]) else None


def _fmt(x) -> str:
    if x is None or not np.isfinite(x):
        return "–"
    return f"{x:.4g}"


# ── reporting ───────────────────────────────────────────────────────

def report_markdown(res: IQCResult, title: str = "Incoming inspection") -> str:
    c, n = res.counts, len(res.cells)
    yield_pct = 100 * c["PASS"] / n if n else 0
    lines = [f"# {title}", "",
             f"**{n} cells checked: {c['PASS']} pass, {c['SUSPECT']} suspect, {c['FAIL']} fail** "
             f"(first-pass yield {yield_pct:.1f} %).", "",
             "- **FAIL**: outside the datasheet limits.",
             f"- **SUSPECT**: inside the limits, but unusual for this batch (robust |z| > {res.spec.outlier_z:g}). "
             "Re-test or set aside.", "",
             "## Per metric", "",
             "| Metric | n | Mean | Std | Spec | Out of spec | Outliers | Cpk |",
             "|---|---|---|---|---|---|---|---|"]
    for _, r in res.summary.iterrows():
        unit = f" {r['unit']}" if r["unit"] else ""
        spec = _spec_text(r)
        cpk = "–" if not np.isfinite(r["cpk"]) else f"{r['cpk']:.2f}" + (" ⚠️" if r["cpk"] < 1.33 else "")
        lines.append(f"| {r['label']} | {r['n']} | {_fmt(r['mean'])}{unit} | {_fmt(r['std'])} | {spec} | "
                     f"{r['out_of_spec']} | {r['outliers']} | {cpk} |")
    lines += ["", "Cpk below 1.33 (⚠️) means the supplier's process is not reliably inside your limits, "
              "even if every cell in this delivery passed.", ""]
    flagged = res.cells[res.cells["verdict"] != "PASS"]
    if len(flagged):
        lines += ["## Cells to act on", "", "| Cell | Verdict | Why |", "|---|---|---|"]
        order = {"FAIL": 0, "SUSPECT": 1}
        for _, r in flagged.sort_values("verdict", key=lambda s: s.map(order)).iterrows():
            lines.append(f"| {r['cell_id']} | {r['verdict']} | {r['reasons']} |")
    else:
        lines += ["Every cell passed both checks."]
    return "\n".join(lines) + "\n"


def _spec_text(r) -> str:
    lo, hi = r["spec_min"], r["spec_max"]
    has_lo, has_hi = lo is not None and np.isfinite(lo), hi is not None and np.isfinite(hi)
    if has_lo and has_hi:
        return f"{_fmt(lo)} – {_fmt(hi)}"
    if has_lo:
        return f"≥ {_fmt(lo)}"
    if has_hi:
        return f"≤ {_fmt(hi)}"
    return "batch check only"


def plot_metric(res: IQCResult, metric: str, path: str | Path) -> Path:
    """Individuals chart: every cell in order, control limits dashed, spec limits solid."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    r = res.summary.set_index("metric").loc[metric]
    v = res.cells[metric].to_numpy(float)
    verdict = res.cells["verdict"].to_numpy()
    x = np.arange(1, len(v) + 1)
    colour = np.where(verdict == "FAIL", "#d62728", np.where(verdict == "SUSPECT", "#ff7f0e", "#1f77b4"))

    fig, ax = plt.subplots(figsize=(6.4, 2.8))
    ax.plot(x, v, color="0.75", lw=0.8, zorder=1)
    ax.scatter(x, v, c=colour, s=18, zorder=2)
    ax.axhline(r["median"], color="0.4", lw=0.8)
    for y in (r["lcl"], r["ucl"]):
        if np.isfinite(y):
            ax.axhline(y, color="0.4", lw=0.8, ls="--")
    for y in (r["spec_min"], r["spec_max"]):
        if y is not None and np.isfinite(y):
            ax.axhline(y, color="#d62728", lw=1.0)
    unit = f" ({r['unit']})" if r["unit"] else ""
    ax.set_xlabel("Cell (in file order)")
    ax.set_ylabel(f"{r['label']}{unit}")
    ax.set_title("Red line: spec limit · dashed: batch control limits · orange: suspect · red: fail", fontsize=7)
    fig.tight_layout()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
    return path


def write_report(res: IQCResult, out_dir: str | Path, title: str = "Incoming inspection",
                 figures: bool = True) -> dict[str, Path]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    paths = {"cells": out / "IQC_cells.csv", "summary": out / "IQC_summary.csv", "report": out / "IQC_report.md"}
    res.cells.to_csv(paths["cells"], index=False)
    res.summary.to_csv(paths["summary"], index=False)
    paths["report"].write_text(report_markdown(res, title), encoding="utf-8")
    if figures:
        for m in res.summary["metric"]:
            safe = "".join(ch if ch.isalnum() or ch in "-_." else "_" for ch in str(m))
            paths[f"figure:{m}"] = plot_metric(res, m, out / f"IQC_{safe}.svg")
    return paths
