"""
XRD figures, read from the database.

    XRD_<samples>.svg      patterns stacked bottom-to-top, normalised, with
                           reference stick patterns in a panel underneath and
                           a marker on every peak matched to a reference
    XRD_check_<sample>.svg one per sample: raw data, background, fitted peaks
                           (to check the peak settings in xrd.yaml)
"""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from battery_analysis.analysis.xrd.importer import analyse_pattern, build_references
from battery_analysis.analysis.xrd.processing import wavelength_for
from battery_analysis.plotting.style import (
    apply_style, batch_path, figures_dir, finish_figure, fig_sizes, format_axes, legend_style, SAVE_DPI,
)

apply_style()

# Reference phases get their own colours, distinct from the sample palette.
_PHASE_COLORS = ["#D62728", "#1F77B4", "#2CA02C", "#9467BD", "#FF7F0E", "#8C564B", "#E377C2", "#17BECF"]


def _sample_color(config, sample: str, fallback_idx: int) -> str:
    from battery_analysis.discovery import color_for
    override = config.sample_override(sample)
    if override and override.color:
        return override.color
    return color_for(fallback_idx, config.palette or None)


def _nice_x(xmin: float, xmax: float) -> tuple[tuple[float, float], float]:
    """Round 2θ limits out to a tick step that reads well (10°, 5°, 2° or 1°)."""
    span = xmax - xmin
    step = 10 if span >= 40 else 5 if span >= 15 else 2 if span >= 6 else 1
    return (np.floor(xmin / step) * step, np.ceil(xmax / step) * step), step


def _phase_colors(xrd_cfg) -> dict[str, str]:
    return {r.name: r.color or _PHASE_COLORS[i % len(_PHASE_COLORS)]
            for i, r in enumerate(xrd_cfg.references)}


def _representatives(repo, project_id, batch_name, xrd_cfg):
    exps = repo.list_xrd_experiments(project_id, batch_name=batch_name)
    if exps.empty:
        return exps, []
    found = list(dict.fromkeys(exps["sample"]))
    order = [s for s in xrd_cfg.samples if s in found] if xrd_cfg.samples else found
    return exps, order


def _rep_row(exps, sample):
    rows = exps[exps["sample"] == sample]
    rep = rows[rows["is_representative"] == 1]
    return rep.iloc[0] if not rep.empty else rows.iloc[0]


def _wavelength(xrd_cfg, peaks_df) -> float:
    if not peaks_df.empty and peaks_df["wavelength_a"].notna().any():
        return float(peaks_df["wavelength_a"].dropna().iloc[0])
    return wavelength_for(xrd_cfg.anode, xrd_cfg.wavelength_A)[0]


def _stack_figure(config, repo, project_id, batch_name, xrd_cfg, exps, samples, save_name, data_root):
    pc = xrd_cfg.plot
    traces = []
    wl = None
    for i, sample in enumerate(samples):
        row = _rep_row(exps, sample)
        pts = repo.load_xrd_points(int(row["experiment_id"]))
        peaks = repo.load_xrd_peaks(int(row["experiment_id"]))
        if pts.empty:
            continue
        x, y = pts["two_theta"].to_numpy(), pts["intensity"].to_numpy()
        if wl is None:
            wl = _wavelength(xrd_cfg, peaks)
        if pc.subtract_background or xrd_cfg.two_theta_range:
            res = analyse_pattern(x, y, xrd_cfg, wl, [])
            x = res["x"]
            y = res["net"] if pc.subtract_background else res["raw"]
        traces.append((sample, x, y, peaks, _sample_color(config, sample, i)))
    if not traces:
        print(f"⚠️  No XRD patterns to plot for {', '.join(samples)}")
        return

    refs = build_references(xrd_cfg, wl, data_root) if (pc.show_references and xrd_cfg.references) else []
    ref_names = list(dict.fromkeys(r.phase for r in refs))
    colors = _phase_colors(xrd_cfg)

    width, base_h = fig_sizes[pc.figsize]
    h_main = max(base_h, 0.5 * len(traces) + 0.8)
    h_ref = 0.22 * len(ref_names)
    if ref_names:
        fig, (ax, axr) = plt.subplots(2, 1, figsize=(width, h_main + h_ref), sharex=True,
                                      gridspec_kw={"height_ratios": [h_main, h_ref], "hspace": 0.05})
    else:
        fig, ax = plt.subplots(figsize=(width, h_main))
        axr = None

    xmin = min(t[1].min() for t in traces); xmax = max(t[1].max() for t in traces)
    used_phases = set()
    # markers sit a fixed 4 pt above the peak top, whatever the y scale
    from matplotlib.transforms import offset_copy
    marker_offset = offset_copy(ax.transData, fig=fig, x=0, y=4, units="points")
    for k, (sample, x, y, peaks, color) in enumerate(traces):
        y = np.asarray(y, float)
        lo = np.nanmin(y)
        scale = (np.nanmax(y) - lo) or 1.0
        yn = (y - lo) / scale if pc.normalise else y
        shift = k * pc.offset if pc.normalise else k * pc.offset * np.nanmax(y)
        ax.plot(x, yn + shift, color=color, lw=0.8, label=sample)
        if pc.label_samples:
            # outside the right edge, level with the baseline: never on top of a peak
            base = np.nanmedian(yn[-max(5, len(yn) // 20):]) + shift
            ax.text(1.01, base, sample, transform=ax.get_yaxis_transform(), ha="left", va="center",
                    fontsize=7, color=color)
        if pc.mark_peaks and not peaks.empty:
            for p in peaks.itertuples():
                if not p.phase:
                    continue
                j = int(np.argmin(np.abs(x - p.two_theta)))
                ax.plot(p.two_theta, yn[j] + shift, marker="v", ms=2.5, lw=0,
                        color=colors.get(p.phase, "black"), transform=marker_offset)
                used_phases.add(p.phase)

    ax.set_ylabel(pc.ylabel)
    xlim, xstep = (pc.xlim, pc.xtick_step) if pc.xlim else _nice_x(xmin, xmax)
    if pc.xtick_step or pc.xticks_n:
        xstep = pc.xtick_step
    top = (len(traces) - 1) * pc.offset + 1.2 if pc.normalise else None
    format_axes(ax, xlim, pc.ylim or ((-0.05, top) if top else None),
                xtick_step=xstep, xticks_n=pc.xticks_n, ytick_step=pc.ytick_step,
                yticks_n=pc.yticks_n, compact=True)
    if pc.hide_yaxis:
        ax.tick_params(left=False, labelleft=False)
    if not pc.label_samples:
        leg = ax.legend(loc=pc.legend_loc, **legend_style)
        for t in leg.get_texts():
            t.set_color("black")
    elif used_phases and not ref_names:
        handles = [plt.Line2D([], [], marker="v", ls="", ms=4, color=colors[p], label=p)
                   for p in colors if p in used_phases]
        ax.legend(handles=handles, loc=pc.legend_loc, **legend_style)

    if axr is not None:
        for row, name in enumerate(ref_names):
            sticks = [r for r in refs if r.phase == name]
            c = colors.get(name, "black")
            xs = [r.two_theta for r in sticks]
            hs = [0.85 * r.intensity / 100.0 for r in sticks]
            axr.vlines(xs, row, [row + h for h in hs], color=c, lw=0.8)
            axr.text(1.01, row + 0.4, name, transform=axr.get_yaxis_transform(),
                     fontsize=7, color=c, va="center", ha="left")
        axr.set_ylim(0, len(ref_names))
        axr.tick_params(left=False, labelleft=False)
        format_axes(axr, xlim, (0, len(ref_names)),
                    xtick_step=xstep, xticks_n=pc.xticks_n, compact=True)
        axr.tick_params(left=False, labelleft=False)
        axr.set_yticks([])
        axr.set_xlabel(pc.xlabel)
        ax.tick_params(labelbottom=False)
    else:
        ax.set_xlabel(pc.xlabel)

    out = batch_path(figures_dir(config, "XRD", batch_name), save_name, batch_name)
    fig.savefig(out, dpi=SAVE_DPI, bbox_inches="tight", transparent=True)
    print(f"🖼  {out}")
    finish_figure(fig)


def _check_figure(config, repo, batch_name, xrd_cfg, row, sample, color, data_root):
    pts = repo.load_xrd_points(int(row["experiment_id"]))
    if pts.empty:
        return
    peaks_df = repo.load_xrd_peaks(int(row["experiment_id"]))
    wl = _wavelength(xrd_cfg, peaks_df)
    refs = build_references(xrd_cfg, wl, data_root)
    res = analyse_pattern(pts["two_theta"].to_numpy(), pts["intensity"].to_numpy(), xrd_cfg, wl, refs)
    x = res["x"]
    width, _ = fig_sizes["huge"]
    fig, ax = plt.subplots(figsize=(width, 2.6))
    ax.plot(x, res["raw"], color="0.6", lw=0.5, label="raw")
    ax.plot(x, res["background"], color="black", lw=0.8, ls="--", label="background")
    ax.plot(x, res["smooth"], color=color, lw=0.8, label="smoothed")
    for p in res["peaks"]:
        j = int(np.argmin(np.abs(x - p.two_theta)))
        top = res["smooth"][j]
        ax.annotate(f"{p.two_theta:.2f}" + (f"\n{p.assignment}" if p.assignment else ""),
                    (p.two_theta, top), xytext=(0, 3), textcoords="offset points",
                    ha="center", va="bottom", fontsize=5, color="black")
        ax.plot([p.two_theta - p.fwhm_deg / 2, p.two_theta + p.fwhm_deg / 2],
                [res["background"][j] + p.intensity / 2] * 2, color="#D62728", lw=1)
    ax.set_xlabel(xrd_cfg.plot.xlabel)
    ax.set_ylabel("Intensity (counts)")
    ax.set_title(f"{sample}: {row['source_folder']} — {len(res['peaks'])} peaks "
                 f"(red bars = FWHM)", fontsize=7)
    xlim, xstep = _nice_x(x.min(), x.max())
    format_axes(ax, xlim, None, xtick_step=xstep, compact=True)
    ax.set_ylim(top=ax.get_ylim()[1] * 1.15)
    ax.legend(loc="upper right", **legend_style)
    safe = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in sample)
    out = batch_path(figures_dir(config, "XRD", batch_name) / "check", f"XRD_check_{safe}.svg", batch_name)
    fig.savefig(out, dpi=SAVE_DPI, bbox_inches="tight")
    finish_figure(fig)


def run_plot(config, xrd_cfg, repo, project_id: int, batch_name=None) -> None:
    data_root = config.resolve(config.paths.data_root)
    exps, order = _representatives(repo, project_id, batch_name, xrd_cfg)
    if not order:
        print(f"⚠️  No XRD data imported for batch {batch_name!r} — nothing to plot.")
        return
    groups = xrd_cfg.figures or [order]
    for group in groups:
        present = [s for s in group if s in order]
        missing = [s for s in group if s not in order]
        if missing:
            print(f"⚠️  Not in this batch's XRD data: {', '.join(missing)}")
        if not present:
            continue
        name = xrd_cfg.plot.save if (xrd_cfg.plot.save and len(groups) == 1) else \
            f"XRD_{'_'.join(present) if len(present) <= 4 else 'all'}.svg"
        _stack_figure(config, repo, project_id, batch_name, xrd_cfg, exps, present, name, data_root)
    if xrd_cfg.diagnostic_plots:
        for i, sample in enumerate(order):
            _check_figure(config, repo, batch_name, xrd_cfg, _rep_row(exps, sample), sample,
                          _sample_color(config, sample, i), data_root)
        print(f"🔎 Peak-check figures: {figures_dir(config, 'XRD', batch_name) / 'check'}")
