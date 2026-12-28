"""
How much capacity goes in at constant current (CC) and how much in the voltage hold (CV).
Needs the raw current, so it works on .wrd batches. Styling from plotting/style.py.
"""
from __future__ import annotations

import matplotlib.pyplot as plt
import pandas as pd

from battery_analysis.analysis.cycling_common.wonatech_wrd import find_wrd_cells
from battery_analysis.discovery import color_for
from battery_analysis.plotting.style import (
    LINE, PROFILE_LINE, SAVE_DPI, SCATTER, apply_style, batch_path, figures_dir, finish_figure, fig_sizes, format_axes,
    legend_style, nice_limits)


def run_cc_cv(config, cycle_cfg, batch_name=None, cycle: int = 3) -> pd.DataFrame:
    """Table for every cell and cycle, and two figures: CC share per cycle, and voltage/current of one cycle."""
    apply_style()
    data_dir = config.resolve(config.paths.data_root) / cycle_cfg.data_subfolder
    cells = find_wrd_cells(data_dir, cycle_cfg.wrd_files)
    if not cells:
        print(f"⚠️  No .wrd files under {data_dir}")
        return pd.DataFrame()
    folder, tables = figures_dir(config, "Cycle"), []

    def save(fig, name):
        fig.tight_layout()
        fig.savefig(batch_path(folder, name, batch_name), dpi=SAVE_DPI, bbox_inches="tight", transparent=True)
        finish_figure(fig)

    fig, ax = plt.subplots(figsize=fig_sizes["medium"])
    fig.patch.set_alpha(0)
    for i, c in enumerate(cells):
        t = c["wrd"].cc_cv()
        for k in ("cc", "cv", "total"):
            t[f"{k}_mAh_g"] = t[f"{k}_mAh"] / c["mass"]
        t.insert(0, "sample", c["sample"]), t.insert(1, "file", c["path"].name)
        tables.append(t)
        o = config.sample_override(c["sample"])
        c["color"] = (o.color if o and o.color else None) or color_for(i, config.palette or None)
        ax.plot(t["cycle"], t["cc_pct"], color=c["color"], **LINE)
        ax.scatter(t["cycle"], t["cc_pct"], s=SCATTER["marker_size"], color=c["color"], edgecolors=SCATTER["solid_edge_color"],
                   linewidth=SCATTER["solid_edge_width"], label=c["sample"], zorder=3, clip_on=False)
    last = int(max(t["cycle"].max() for t in tables))
    format_axes(ax, (0, last + 1), (0, 100), xtick_step=max(1, round((last + 1) / 5)), ytick_step=25)
    ax.set_xlabel("Cycle No."), ax.set_ylabel("Lithiation in CC (%)")
    ax.legend(loc="lower right", **legend_style)
    save(fig, "CC_share.svg")

    c = cells[0]
    s = c["wrd"].steps().reset_index()
    s = s[(s["cycle"] == cycle) & (s["mode"] == "discharge") & s["complete"]]
    if s.empty:
        print(f"⚠️  {c['sample']}: cycle {cycle} is not complete, no CC-CV profile drawn")
    else:
        g = c["wrd"].data
        g = g[(g["cycle"] == cycle) & (g["step"] == s["step"].iloc[0])]
        fig, ax = plt.subplots(figsize=fig_sizes["medium"])
        fig.patch.set_alpha(0)
        hours, end = g["step_time_h"], tables[0].set_index("cycle").loc[cycle, "cc_h"]
        ax.axvspan(end, hours.max(), color="#5B9BD5", alpha=0.15, lw=0)
        ax.plot(hours, g["voltage_V"], color="black", **PROFILE_LINE)
        _, top, xstep = nice_limits(0, float(hours.max()), 5)
        _, itop, istep = nice_limits(0, float(g["current_mA"].abs().max()) * 1.25, 3)
        format_axes(ax, (0, top), (0, 0.6), xtick_step=xstep, ytick_step=0.2)
        ax.set_xlabel("Time (h)"), ax.set_ylabel("Voltage (V vs. Li/Li$^+$)")
        ax.text(end / 2, 0.55, "CC", ha="center", va="center")
        ax.text((end + hours.max()) / 2, 0.55, "CV", ha="center", va="center")
        bx = ax.twinx()
        bx.plot(hours, g["current_mA"].abs(), color="#E8746A", **PROFILE_LINE)
        format_axes(bx, None, (0, itop), ytick_step=istep, compact=True)
        bx.set_ylabel("Current (mA)", color="#E8746A")
        bx.tick_params(axis="y", labelcolor="#E8746A")
        save(fig, f"CC_CV_profile_cycle{cycle}.svg")

    table = pd.concat(tables, ignore_index=True)
    out = config.resolve(config.paths.exports_root) / "Cycle"
    out.mkdir(parents=True, exist_ok=True)
    table.round(4).to_csv(out / f"CC_CV_{batch_name or 'cycle'}.csv", index=False)
    later = table[table["cycle"] >= 3]
    if len(later):
        print(f"From cycle 3 on, {later['cc_pct'].mean():.0f}% of the lithium goes in during CC and "
              f"{100 - later['cc_pct'].mean():.0f}% during the hold, which takes {later['cv_time_pct'].mean():.0f}% of the time "
              f"({table['sample'].nunique()} cells).")
    return table
