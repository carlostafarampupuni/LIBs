"""
Publication figures — assemble multi-panel figures from the PlotData every
technique already exports, at the journal's final printed size.

    gcd.ipynb, xps.ipynb, ...  ->  <exports>/PlotData/<Technique>/<batch>/...csv
    notebooks/figures.yaml     ->  assemble  ->  <Figures>/Publication/Fig1.pdf/.svg/.png/.tiff

From a notebook (figures.ipynb):
    project.assemble_figures()            # every figure in figures.yaml, shown inline
    project.assemble_figures("Fig1")      # one

From the terminal (rebuilds whenever a source CSV or figures.yaml changes):
    python -m battery_analysis.plotting.assemble path/to/Results --watch

Why: the technique figures come in fixed sizes (small/medium/large/huge) so they
could be laid side by side in Affinity — which meant exporting every size and
re-importing after each change. Here the layout is a grid in figures.yaml; the
panels are drawn straight into it, so a change is one re-run, never a re-import.

figures.yaml — see the template in battery_analysis/plotting/templates/figures.yaml.
"""
from __future__ import annotations

import argparse
import csv
import re
import string
import sys
import time
from pathlib import Path
from typing import Iterable, Optional

import numpy as np
import yaml

MM = 1 / 25.4

#: printed widths (mm) — override per figure with width_mm, or in defaults: widths_mm
WIDTHS_MM = {"single": 85, "onehalf": 120, "double": 180}

DEFAULTS = {
    "width": "double",
    "aspect": 0.85,            # panel height / panel width when height_mm is not given
    "font_size": 7,            # pt at final size (journals ask 6–8 pt)
    "legend_font_size": 6.5,
    "legend": "best",          # in-plot legend on every data panel; false = none
    "letter_size": 9,
    "letter_case": "lower",    # a, b, c — or upper: A, B, C
    "letter_offset_pt": [6, 2],
    "pad_mm": 1.5,
    "wspace": 0.02,
    "hspace": 0.02,
    "formats": ["pdf", "svg", "png", "tiff"],
    "dpi": 600,
}


# ---------------------------------------------------------------------------
# PlotData CSVs: 3 header rows (name, units, how the column is drawn)
# ---------------------------------------------------------------------------
def read_plotdata(path: Path):
    with open(path, encoding="utf-8-sig", newline="") as f:
        rows = list(csv.reader(f))
    body = np.array([[float(v) if v not in ("", "nan") else np.nan for v in r] for r in rows[3:]])
    return rows[0], rows[1], rows[2], body


def _parse_style(s: str) -> dict:
    """'line #6b7280 0.8 pt -, alpha 1.0' | 'scatter size 25, face #.., edge #.., edge width 0.11, alpha 1.0'."""
    d = {"kind": "scatter" if s.startswith("scatter") else "line"}
    if m := re.search(r"alpha ([\d.]+)", s):
        d["alpha"] = float(m.group(1))
    if d["kind"] == "line":
        if m := re.match(r"line (#[0-9a-fA-F]{6}) ([\d.]+) pt (\S+?),?(?:\s|$)", s + " "):
            d.update(color=m.group(1), lw=float(m.group(2)), ls=m.group(3).rstrip(","))
    else:
        for key, pat in (("s", r"size ([\d.]+)"), ("fc", r"face (#[0-9a-fA-F]{6})"),
                         ("ec", r"edge (#[0-9a-fA-F]{6})"), ("ew", r"edge width ([\d.]+)")):
            if m := re.search(pat, s):
                d[key] = m.group(1) if key in ("fc", "ec") else float(m.group(1))
    return d


def series(path: Path) -> list[dict]:
    """X/Y column pairs -> [{name, x, y, style, xunit, yunit}]. 'line N' / '2nd' columns are unnamed."""
    names, units, styles, body = read_plotdata(path)
    out = []
    for j in range(0, len(names) - 1, 2):
        name = names[j].rsplit(" X", 1)[0]
        x, y = body[:, j], body[:, j + 1]
        ok = ~(np.isnan(x) | np.isnan(y))
        out.append(dict(name=None if re.fullmatch(r"line \d+|\d+(st|nd|rd|th)", name) else name,
                        x=x[ok], y=y[ok], style=_parse_style(styles[j]), xunit=units[j], yunit=units[j + 1]))
    return out


def tex_units(label: str) -> str:
    """'Capacity (mAh cm-2)' -> 'Capacity (mAh cm$^{-2}$)'."""
    return re.sub(r"(\w)(-\d+)", r"\1$^{\2}$", label)


def _fmt(ax, axis):
    import matplotlib.pyplot as plt
    getattr(ax, f"{axis}axis").set_major_formatter(plt.FuncFormatter(lambda v, _: f"{round(v, 6):g}"))


def _limits(ax, axis, lim, step):
    if lim is None:
        return
    lo, hi = lim
    getattr(ax, f"set_{axis}lim")(lo, hi)
    if step:
        getattr(ax, f"set_{axis}ticks")(np.arange(min(lo, hi), max(lo, hi) + step / 2, step))
    _fmt(ax, axis)


# ---------------------------------------------------------------------------
# Panel types
# ---------------------------------------------------------------------------
def panel_plotdata(ax, p: dict, ctx: dict) -> dict:
    """Any line/scatter PlotData CSV: GCD profiles, CE, nucleation, EIS, rate, cycle, dQ/dV, ..."""
    from battery_analysis.plotting.style import chem_label
    data = series(ctx["source"](p["source"]))
    handles = {}
    for s in data:
        st = s["style"]
        if p.get("only") and s["name"] and ctx["name"](s["name"]) not in p["only"]:
            continue
        if st["kind"] == "line":
            if st.get("ls") == "--" and len(s["y"]) and np.ptp(s["y"]) == 0:   # reference line, e.g. CE = 100 %
                if p.get("reference_lines", True):
                    ax.axhline(s["y"][0], color=st.get("color", "#999999"), lw=st.get("lw", 0.6), ls="--", zorder=1)
                continue
            h, = ax.plot(s["x"], s["y"], color=st.get("color", "k"), lw=p.get("lw", st.get("lw", 1.0)),
                         ls=st.get("ls", "-"), alpha=st.get("alpha", 1.0))
        else:
            h = ax.scatter(s["x"], s["y"], s=p.get("marker_size", st.get("s", 20)), fc=st.get("fc"),
                           ec=st.get("ec", "none"), lw=st.get("ew", 0.2), zorder=3, clip_on=False)
        if s["name"]:
            label = chem_label(ctx["name"](s["name"]))
            if label not in handles or st["kind"] == "scatter":   # CE: the marker is the legend key
                handles[label] = h
    ax.set_xlabel(tex_units(p.get("xlabel", data[0]["xunit"])))
    ax.set_ylabel(tex_units(p.get("ylabel", data[0]["yunit"])))
    _limits(ax, "x", p.get("xlim"), p.get("xtick_step"))
    _limits(ax, "y", p.get("ylim"), p.get("ytick_step"))
    loc = p.get("legend", ctx["legend"])
    if loc and handles:
        ax.legend(list(handles.values()), list(handles.keys()), loc=loc, ncol=p.get("legend_ncol", 1),
                  fontsize=ctx["legend_fs"], handlelength=1.2, borderaxespad=0.3, labelspacing=0.25,
                  columnspacing=0.8)
    return handles


def panel_xps(ax, p: dict, ctx: dict) -> dict:
    """A fitted XPS region from its PlotData CSV (component columns already include the background)."""
    import matplotlib.pyplot as plt
    from battery_analysis.analysis.xps.pubplot import format_label, pretty_region
    names, units, styles, body = read_plotdata(ctx["source"](p["source"]))
    x, raw, bg = body[:, 0], body[:, 1], body[:, 2]
    env = body[:, names.index("Envelope")] if "Envelope" in names else None
    xr = p.get("x_range")
    if xr is None and (m := re.search(r"x axis ([\d.]+)→([\d.]+)", styles[0])):
        xr = [float(m.group(1)), float(m.group(2))]
    comps = []
    for j in range(4 if env is not None else 3, len(names)):
        st = styles[j]
        comps.append((names[j], body[:, j], re.search(r"fill (#[0-9a-fA-F]{6})", st).group(1),
                      float(re.search(r"alpha ([\d.]+)", st).group(1))))
    for _, c, col, a in sorted(comps, key=lambda t: -np.nansum(t[1] - bg)):   # largest first
        ax.fill_between(x, bg, c, color=col, alpha=a, lw=0, zorder=2)
    for _, c, _, _ in comps:
        ax.plot(x, c, color="black", lw=0.3, zorder=3)
    ax.plot(x, bg, color="#737373", lw=0.5, zorder=3)
    k = max(1, int(p.get("raw_every", 1)))
    ax.scatter(x[::k], raw[::k], s=p.get("raw_marker_size", 3), fc="white", ec="black", lw=0.35, zorder=4)
    if env is not None:
        ax.plot(x, env, color="#ff0000", lw=0.8, zorder=5)

    ax.set_xlim(*xr)
    if p.get("xtick_step"):
        ax.set_xticks(np.arange(min(xr), max(xr) + 1e-9, p["xtick_step"]))
    _fmt(ax, "x")
    ax.set_xlabel(p.get("xlabel", "B.E. (eV)"))
    ax.set_yticks([])
    for side in ("top", "left", "right"):
        ax.spines[side].set_visible(False)
    lo, hi = np.nanmin(bg), np.nanmax(np.r_[raw, env if env is not None else raw])
    ax.set_ylim(lo - 0.04 * (hi - lo), hi + p.get("headroom", 0.22) * (hi - lo))
    if p.get("region", True):
        region = p.get("region") if isinstance(p.get("region"), str) else \
            re.search(r"_([A-Z][a-z]?\d[spdf])_", Path(p["source"]).name).group(1)
        ax.text(0.03, 0.97, pretty_region(region), transform=ax.transAxes, ha="left", va="top", fontstyle="italic")
    if p.get("title"):
        ax.text(0.97, 0.97, p["title"], transform=ax.transAxes, ha="right", va="top")
    if p.get("row_label"):                     # sample name left of a row (the y axis is hidden anyway)
        ax.set_ylabel(p["row_label"], fontweight="bold")
    handles = {format_label(n): plt.Rectangle((0, 0), 1, 1, fc=col, ec="black", lw=0.3, alpha=a)
               for n, _, col, a in comps}
    loc = p.get("legend")                      # XPS: no legend unless asked
    kw = dict(fontsize=ctx["legend_fs"], handlelength=0.9, handleheight=0.9, labelspacing=0.2,
              columnspacing=0.8, ncol=p.get("legend_ncol", 1))
    if loc == "below":                         # under the panel — one legend per column, under the bottom row
        ax.legend(list(handles.values()), list(handles.keys()), loc="upper center",
                  bbox_to_anchor=(0.5, -0.32), borderaxespad=0, **kw)
    elif loc:
        ax.legend(list(handles.values()), list(handles.keys()), loc=loc, borderaxespad=0.2, **kw)
    return handles


def panel_image(ax, p: dict, ctx: dict) -> dict:
    """A raster image (Blender render, SEM, photo) — PNG/JPG/TIFF, aspect kept."""
    import matplotlib.image as mpimg
    path = Path(p["source"])
    path = path if path.is_absolute() else ctx["figures"] / path
    ax.imshow(mpimg.imread(path))
    ax.set_axis_off()
    return {}


PANELS = {"plotdata": panel_plotdata, "xps": panel_xps, "image": panel_image}


# ---------------------------------------------------------------------------
# One figure
# ---------------------------------------------------------------------------
def _order(layout) -> list[str]:
    seen = []
    for row in layout:
        for k in row:
            if k != "." and k not in seen:
                seen.append(k)
    return seen


def _sample_namer(config_yaml: Optional[Path]):
    """'BareAlP2O5Ref' (PlotData column) -> 'BareAl_P2O5Ref' (config.yaml samples)."""
    names = {}
    if config_yaml and Path(config_yaml).exists():
        cfg = yaml.safe_load(Path(config_yaml).read_text()) or {}
        names = {s["name"].replace("_", ""): s["name"] for s in cfg.get("samples") or []}
    return lambda n: names.get(n, n)


def build(name: str, spec: dict, *, defaults: dict, plotdata_root: Path, figures_root: Path,
          out_dir: Path, config_yaml: Optional[Path] = None):
    """Draw and save one figure. Returns (matplotlib figure, [saved paths])."""
    import matplotlib.pyplot as plt
    from battery_analysis.plotting import plotdata
    from battery_analysis.plotting.style import RC_PARAMS

    d = {**DEFAULTS, **(defaults or {}), **spec}
    widths = {**WIDTHS_MM, **(d.get("widths_mm") or {})}
    width_mm = d.get("width_mm") or widths[d["width"]]
    ncols = max(len(r) for r in d["layout"])
    nrows = len(d["layout"])
    height_mm = d.get("height_mm") or (width_mm / ncols * d["aspect"] * nrows
                                       + (8 if d.get("figure_legend") else 0))

    def source(rel):
        p = Path(rel).expanduser()
        return p if p.is_absolute() else (plotdata_root / p).resolve()

    ctx = {"source": source, "figures": figures_root, "name": _sample_namer(config_yaml),
           "legend": False if d.get("figure_legend") else d["legend"], "legend_fs": d["legend_font_size"]}

    with plt.rc_context({**RC_PARAMS, "font.size": d["font_size"], "axes.labelsize": d["font_size"],
                         "xtick.labelsize": d["font_size"], "ytick.labelsize": d["font_size"],
                         "savefig.transparent": False, "figure.facecolor": "white"}):
        fig = plt.figure(figsize=(width_mm * MM, height_mm * MM), layout="constrained")
        fig.get_layout_engine().set(w_pad=d["pad_mm"] * MM, h_pad=d["pad_mm"] * MM,
                                    wspace=d["wspace"], hspace=d["hspace"])
        axd = fig.subplot_mosaic(d["layout"], width_ratios=d.get("width_ratios"),
                                 height_ratios=d.get("height_ratios"))
        handles, letters = {}, iter(string.ascii_lowercase)
        for key in _order(d["layout"]):
            p = d["panels"][key]
            ax = axd[key]
            handles.update(PANELS[p.get("type", "plotdata")](ax, p, ctx) or {})
            letter = p.get("letter", next(letters))
            if letter:
                ax.annotate(letter.upper() if d["letter_case"] == "upper" else letter,
                            xy=(0, 1), xycoords="axes fraction",
                            xytext=(-d["letter_offset_pt"][0], d["letter_offset_pt"][1]),
                            textcoords="offset points", ha="right", va="bottom",
                            fontsize=d["letter_size"], fontweight="bold")
        if fl := d.get("figure_legend"):             # one shared legend instead of one per panel
            fl = fl if isinstance(fl, dict) else {}
            fig.legend(list(handles.values()), list(handles.keys()), loc=fl.get("loc", "outside upper center"),
                       ncol=fl.get("ncol", len(handles)), fontsize=d["legend_font_size"],
                       handlelength=1.4, columnspacing=1.2, borderaxespad=0.2)

        out_dir.mkdir(parents=True, exist_ok=True)
        saved, was = [], plotdata.ENABLED
        plotdata.ENABLED = False                      # assembled figures are not re-exported as PlotData
        try:
            for ext in d["formats"]:
                path = out_dir / f"{name}.{ext}"
                kw = {"dpi": d["dpi"]} if ext in ("png", "tiff", "tif", "jpg") else {}
                if ext in ("tiff", "tif"):
                    kw["pil_kwargs"] = {"compression": "tiff_lzw"}
                fig.savefig(path, **kw)
                saved.append(path)
        finally:
            plotdata.ENABLED = was
    return fig, saved


# ---------------------------------------------------------------------------
# A project's figures.yaml
# ---------------------------------------------------------------------------
def project_paths(project_dir: Path) -> dict:
    from battery_analysis.config.loader import load_config
    project_dir = Path(project_dir).resolve()
    cfg_path = project_dir / "notebooks" / "config.yaml"
    if not cfg_path.exists():
        cfg_path = project_dir / "config.yaml"
    cfg = load_config(cfg_path, base_dir=project_dir)
    exports = cfg.resolve(cfg.paths.exports_root)
    figures = cfg.resolve(cfg.paths.figures_root)
    return {"config": cfg_path, "figures_yaml": cfg_path.parent / "figures.yaml",
            "plotdata": exports / "PlotData", "figures": figures, "out": figures / "Publication"}


def assemble(project_dir, names: Optional[Iterable[str]] = None, figures_yaml: Optional[Path] = None,
             show: bool = False, verbose: bool = True) -> dict:
    """Build the figures of one project's figures.yaml. Returns {name: [paths]}."""
    import matplotlib.pyplot as plt
    paths = project_paths(project_dir)
    fy = Path(figures_yaml) if figures_yaml else paths["figures_yaml"]
    if not fy.exists():
        raise FileNotFoundError(f"{fy} not found — copy battery_analysis/plotting/templates/figures.yaml there.")
    cfg = yaml.safe_load(fy.read_text()) or {}
    figs = cfg.get("figures") or {}
    names = [names] if isinstance(names, str) else list(names or figs)
    out_dir = (fy.parent / cfg["output_dir"]).resolve() if cfg.get("output_dir") else paths["out"]
    done = {}
    for n in names:
        if n not in figs:
            print(f"✗ {n}: not in {fy.name} (has: {', '.join(figs)})", file=sys.stderr)
            continue
        missing = [s for s in sources(project_dir, [n], fy)[1:] if not s.exists()]
        if missing:
            print(f"✗ {n}: no plot data yet — run the technique notebook first, or fix the path in {fy.name}:\n    "
                  + "\n    ".join(str(m) for m in missing), file=sys.stderr)
            continue
        try:
            fig, saved = build(n, figs[n], defaults=cfg.get("defaults") or {}, plotdata_root=paths["plotdata"],
                               figures_root=paths["figures"], out_dir=out_dir, config_yaml=paths["config"])
        except Exception as e:
            print(f"✗ {n}: {type(e).__name__}: {e}", file=sys.stderr)
            continue
        done[n] = saved
        if verbose:
            print(f"✓ {n}: {out_dir.name}/{n}." + "/".join(p.suffix[1:] for p in saved))
        if show:
            try:
                from IPython.display import display
                display(fig)
            except ImportError:
                pass
        plt.close(fig)
    return done


def sources(project_dir, names=None, figures_yaml: Optional[Path] = None) -> list[Path]:
    paths = project_paths(project_dir)
    fy = Path(figures_yaml) if figures_yaml else paths["figures_yaml"]
    cfg = yaml.safe_load(fy.read_text()) or {}
    figs = cfg.get("figures") or {}
    out = [fy]
    for n in (names or figs):
        for p in figs[n]["panels"].values():
            if "source" in p:
                s = Path(p["source"]).expanduser()
                root = paths["figures"] if p.get("type") == "image" else paths["plotdata"]
                out.append(s if s.is_absolute() else (root / s).resolve())
    return out


def watch(project_dir, names=None, figures_yaml=None, interval: float = 2.0):
    """Rebuild whenever figures.yaml or a source file changes (Ctrl+C to stop)."""
    def stamp():
        try:
            return {f: f.stat().st_mtime for f in sources(project_dir, names, figures_yaml) if f.exists()}
        except Exception:
            return {}
    assemble(project_dir, names, figures_yaml)
    last = stamp()
    print("Watching figures.yaml and its source files — Ctrl+C to stop.")
    while True:
        time.sleep(interval)
        now = stamp()
        if now != last:
            time.sleep(1)                              # let the notebook finish writing
            assemble(project_dir, names, figures_yaml)
            last = stamp()


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m battery_analysis.plotting.assemble",
                                 description="Assemble publication figures from notebooks/figures.yaml.")
    ap.add_argument("project", nargs="?", default=".", help="project folder (the one holding notebooks/)")
    ap.add_argument("figures", nargs="*", help="figure names (default: all)")
    ap.add_argument("-w", "--watch", action="store_true", help="rebuild when a source or figures.yaml changes")
    a = ap.parse_args(argv)
    import matplotlib
    matplotlib.use("Agg")
    if a.watch:
        watch(a.project, a.figures or None)
    else:
        assemble(a.project, a.figures or None)


if __name__ == "__main__":
    main()
