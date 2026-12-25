"""
`libs model`: run the PyBaMM models a project's notebooks/model.yaml asks for,
against the data already in its database, and write figures, tables and a
short report.

model.yaml (every section optional):

    anode_limits:               # which step limits fast charge; needs no data (see anode.py)
      - name: Si_alloy_model0

    rate_capability:            # cathode ‖ Li-metal coin cells, physics model fitted to rate data
      - batch: 260529-25degRATE           # batch name in the rate table
        chemistry: LFP                     # LFP | NMC | LMR
        v_min: 2.5
        v_max: 3.8
        active_mass_g: 0.0032
        c_rate_basis_mah_g: 170            # 1C = this × active mass (what the cycler used)
        c_rates_by_cycle: [0.1, 0.1, 0.5, 0.5, 0.5, 1, 1, 1]   # rate-cycle index -> C-rate
        skip_cycles: [0]                   # e.g. the first formation cycle
        diameter_mm: 14
        model: SPMe                        # or DFN (slower)

    plating:                    # anode-free / metal plating cells (GCD table)
      - batch: Batch1
        current_density_mA_cm2: 1.0
        electrolyte_mol_l: 1.0
        cycles: [1]                        # which cycles' plating plateau to use (median)

Outputs: <exports>/Model/*.csv, <figures>/Model/*.svg, <exports>/Model/Model_report.md
"""
from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd


@dataclass
class ProjectPaths:
    project_dir: Path
    yaml_dir: Path
    database: Path
    exports: Path
    figures: Path


def project_paths(project_dir: Path) -> ProjectPaths:
    from battery_analysis.config.loader import load_config

    cfg_path = project_dir / "notebooks" / "config.yaml"
    if not cfg_path.exists():
        cfg_path = project_dir / "config.yaml"
    cfg = load_config(cfg_path, base_dir=project_dir)
    return ProjectPaths(project_dir, cfg_path.parent, cfg.resolve(cfg.paths.database),
                        cfg.resolve(cfg.paths.exports_root) / "Model",
                        cfg.resolve(cfg.paths.figures_root) / "Model")


def load_model_yaml(paths: ProjectPaths) -> dict:
    import yaml

    f = paths.yaml_dir / "model.yaml"
    if not f.exists():
        raise FileNotFoundError(f"No model.yaml in {paths.yaml_dir}")
    return yaml.safe_load(f.read_text(encoding="utf-8")) or {}


def _experiments(con, technique: str, batch: str) -> pd.DataFrame:
    return pd.read_sql(
        "select e.id, s.name as sample, e.source_folder, e.replicate_number from experiment e "
        "join sample s on s.id = e.sample_id where e.technique = ? and e.batch_name = ? "
        "order by s.name, e.replicate_number, e.id", con, params=(technique, batch))


# ── rate capability ─────────────────────────────────────────────────

def measured_rate_table(con, exp_id: int, c_rates_by_cycle, skip_cycles=()) -> pd.Series:
    d = pd.read_sql("select rate_cycle_index as i, capacity_discharge as q from rate_point "
                    "where experiment_id = ? order by i", con, params=(int(exp_id),))
    d = d[~d["i"].isin(skip_cycles)]
    d["c"] = [c_rates_by_cycle[i] if 0 <= i < len(c_rates_by_cycle) else None for i in d["i"]]
    d = d.dropna(subset=["c", "q"])
    return d.groupby("c")["q"].median()


def run_rate(con, sec: dict, paths: ProjectPaths, log=print) -> tuple[pd.DataFrame, pd.DataFrame]:
    from battery_analysis.modelling.halfcell import HalfCell, fit_rate_capability

    batch = sec["batch"]
    cell = HalfCell(chemistry=sec.get("chemistry", "LFP"), diameter_mm=float(sec.get("diameter_mm", 14)),
                    v_min=float(sec.get("v_min", 2.5)), v_max=float(sec.get("v_max", 3.8)),
                    model=sec.get("model", "SPMe"), overrides=sec.get("overrides") or {})
    exps = _experiments(con, "rate", batch)
    if exps.empty:
        log(f"  rate/{batch}: no experiments in the database — run `libs run` first")
        return pd.DataFrame(), pd.DataFrame()
    fits, points = [], []
    for _, e in exps.iterrows():
        meas = measured_rate_table(con, e["id"], sec["c_rates_by_cycle"], sec.get("skip_cycles", []))
        label = f"{e['sample']} #{e['replicate_number'] or e['id']}"
        if len(meas) < 3 or meas.max() < 1.0:
            log(f"  rate/{batch} {label}: skipped (no usable capacity)")
            continue
        log(f"  rate/{batch} {label}: fitting {len(meas)} C-rates …")
        f = fit_rate_capability(cell, meas.index.values, meas.values, float(sec["active_mass_g"]),
                                float(sec.get("c_rate_basis_mah_g", 170)),
                                fit_diffusivity=bool(sec.get("fit_diffusivity", True)))
        fits.append({"batch": batch, "sample": e["sample"], "experiment_id": int(e["id"]),
                     "source": e["source_folder"], "chemistry": cell.chemistry, "model": cell.model,
                     "r_series_ohm": f.r_series_ohm, "r_series_at_lower_bound": f.r_series_ohm <= 0.0101,
                     "d_factor": f.d_factor, "thickness_factor": f.thickness_factor,
                     "rmse_mah_g": f.rmse_mah_g, "fit_ok": f.ok})
        for c, qm, qs in zip(f.c_rates, f.measured_mah_g, f.simulated_mah_g):
            points.append({"batch": batch, "sample": e["sample"], "experiment_id": int(e["id"]),
                           "c_rate": c, "measured_mah_g": qm, "simulated_mah_g": qs})
    fits, points = pd.DataFrame(fits), pd.DataFrame(points)
    if len(points):
        _plot_rate(points, paths.figures / f"rate_model_{_safe(batch)}.svg", batch)
    return fits, points


def _plot_rate(points: pd.DataFrame, path: Path, batch: str) -> None:
    import matplotlib.pyplot as plt
    from battery_analysis.discovery import DEFAULT_PALETTE as PALETTE
    from battery_analysis.plotting.style import apply_style, fig_sizes, legend_style
    apply_style()

    fig, ax = plt.subplots(figsize=fig_sizes["large"], layout="constrained")
    for i, (eid, g) in enumerate(points.groupby("experiment_id", sort=False)):
        colour = PALETTE[i % len(PALETTE)]
        g = g.sort_values("c_rate")
        ax.plot(g["c_rate"], g["measured_mah_g"], "o", color=colour, ms=4, label=f"{g['sample'].iloc[0]} (cell {eid})")
        ax.plot(g["c_rate"], g["simulated_mah_g"], "-", color=colour, lw=1.2)
    ax.set_xscale("log")
    ax.set_xlabel("C-rate")
    ax.set_ylabel("Discharge capacity (mAh/g)")
    ax.legend(**legend_style)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)


# ── plating kinetics ────────────────────────────────────────────────

def run_plating(con, sec: dict, paths: ProjectPaths, log=print) -> pd.DataFrame:
    from battery_analysis.modelling.plating import classify, rate_constant_from_overpotential

    batch = sec["batch"]
    j = float(sec["current_density_mA_cm2"])
    c_e = float(sec.get("electrolyte_mol_l", 1.0))
    cycles = [int(c) for c in sec.get("cycles", [1])]
    exps = _experiments(con, "gcd", batch)
    if exps.empty:
        log(f"  plating/{batch}: no experiments in the database — run `libs run` first")
        return pd.DataFrame()
    rows = []
    for _, e in exps.iterrows():
        r = pd.read_sql("select cycle, v_plateau_plate, ce_pct from gcd_cycle_result where experiment_id = ?",
                        con, params=(int(e["id"]),))
        r = r[r["cycle"].isin(cycles)]
        eta = float(r["v_plateau_plate"].abs().median()) if len(r) else np.nan
        k = rate_constant_from_overpotential(eta, j, c_e) if np.isfinite(eta) else np.nan
        rows.append({"batch": batch, "sample": e["sample"], "experiment_id": int(e["id"]),
                     "source": e["source_folder"], "cycles": ",".join(map(str, cycles)),
                     "current_density_mA_cm2": j, "overpotential_v": eta,
                     "asr_ohm_cm2": eta / (j / 1000.0) if np.isfinite(eta) else np.nan,
                     "k_apparent_m_s": k, "regime": classify(k),
                     "ce_pct": float(r["ce_pct"].median()) if len(r) else np.nan})
    df = pd.DataFrame(rows)
    log(f"  plating/{batch}: {len(df)} cells, {int((df['regime'] == 'kinetic').sum())} in the kinetic range")
    if len(df):
        _plot_plating(df, paths.figures / f"plating_kinetics_{_safe(batch)}.svg", batch, j, c_e)
    return df


def _plot_plating(df: pd.DataFrame, path: Path, batch: str, j: float, c_e: float) -> None:
    import matplotlib.pyplot as plt
    from battery_analysis.discovery import DEFAULT_PALETTE as PALETTE
    from battery_analysis.plotting.style import apply_style, fig_sizes, legend_style
    apply_style()
    from battery_analysis.modelling.plating import KINETIC_K_MIN, overpotential_from_rate_constant

    ks = np.logspace(-12, -5, 60)
    etas = [overpotential_from_rate_constant(k, j, c_e) for k in ks]
    fig, ax = plt.subplots(figsize=fig_sizes["large"], layout="constrained")
    ax.plot(ks, etas, "-", color="0.3", lw=1.2, label="PyBaMM plating kinetics (OKane2022)")
    ax.axvline(KINETIC_K_MIN, color="0.6", ls="--", lw=0.8)
    d = df.dropna(subset=["overpotential_v"])
    for i, (s, g) in enumerate(d.groupby("sample", sort=False)):
        k = g["k_apparent_m_s"].clip(lower=1.5e-12)
        ax.plot(k, g["overpotential_v"], "o", color=PALETTE[i % len(PALETTE)], ms=5, label=s)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Plating rate constant k (m/s)")
    ax.set_ylabel("Plating overpotential (V)")
    ax.legend(**legend_style)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)


# ── report ──────────────────────────────────────────────────────────

def report(fits: pd.DataFrame, plating: pd.DataFrame) -> str:
    out = ["# PyBaMM model results", ""]
    if len(fits):
        out += ["## Rate capability (cathode ‖ Li metal, physics model)", "",
                "R_series is the extra series resistance the model needs to match the measured capacities: "
                "Li-metal interface, SEI and contacts. D× scales the cathode's solid diffusivity.", "",
                "| Batch | Sample | R_series (Ω) | D× | RMSE (mAh/g) |", "|---|---|---|---|---|"]
        for _, r in fits.iterrows():
            rs = "< 0.1" if r["r_series_at_lower_bound"] else f"{r['r_series_ohm']:.1f}"
            out.append(f"| {r['batch']} | {r['sample']} | {rs} | {r['d_factor']:.3g} | {r['rmse_mah_g']:.1f} |")
        out += ["", "Assumptions: each C-rate simulated as a discharge from fully charged; loading calibrated "
                "to the lowest C-rate; counter-electrode kinetics from Xu2019. Compare samples with each other, "
                "not with literature values.", ""]
    if len(plating):
        out += ["## Plating kinetics (anode-free / metal plating)", "",
                "k is the apparent rate constant PyBaMM's plating kinetics would need for the measured plateau "
                "overpotential. Below 1e-11 m/s the overpotential is too large for kinetics: it is resistance "
                "(SEI, electrolyte, contact).", "",
                "| Batch | Sample | Overpotential (V) | ASR (Ω·cm²) | k (m/s) | Regime | CE (%) |",
                "|---|---|---|---|---|---|---|"]
        for _, r in plating.iterrows():
            k = "–" if not np.isfinite(r["k_apparent_m_s"]) else f"{r['k_apparent_m_s']:.2e}"
            eta = "–" if not np.isfinite(r["overpotential_v"]) else f"{r['overpotential_v']:.4f}"
            asr = "–" if not np.isfinite(r["asr_ohm_cm2"]) else f"{r['asr_ohm_cm2']:.1f}"
            ce = "–" if not np.isfinite(r["ce_pct"]) else f"{r['ce_pct']:.1f}"
            out.append(f"| {r['batch']} | {r['sample']} | {eta} | {asr} | {k} | {r['regime']} | {ce} |")
        out.append("")
    if not len(fits) and not len(plating):
        out.append("Nothing to model yet: model.yaml lists no batch with data in the database.")
    return "\n".join(out) + "\n"


def run_project(project_dir: Path, only: list[str] | None = None, log=print) -> dict[str, Path]:
    paths = project_paths(project_dir)
    spec = load_model_yaml(paths)
    from battery_analysis.plotting.plotdata import register_project
    register_project(paths.figures.parent, paths.exports.parent)   # plot data -> exports/PlotData/
    paths.exports.mkdir(parents=True, exist_ok=True)
    out = {}
    anode = []
    if not only or "anode" in only:
        from battery_analysis.modelling.anode import run_anode
        for sec in spec.get("anode_limits") or []:
            anode.append(run_anode(sec, paths, log))
    if anode:
        for i, name in enumerate(("anode_rates", "anode_limits")):
            out[name] = paths.exports / f"{name}.csv"
            pd.concat([a[i] for a in anode], ignore_index=True).to_csv(out[name], index=False)
    want_rate = (not only or "rate" in only) and spec.get("rate_capability")
    want_plating = (not only or "plating" in only) and spec.get("plating")
    if (want_rate or want_plating) and not paths.database.exists():
        log("  rate/plating skipped: no database yet (run `libs run` first)")
        want_rate = want_plating = False
    con = sqlite3.connect(paths.database) if (want_rate or want_plating) else None
    fits, points, plating = [], [], []
    try:
        if want_rate:
            for sec in spec.get("rate_capability") or []:
                f, p = run_rate(con, sec, paths, log)
                fits.append(f), points.append(p)
        if want_plating:
            for sec in spec.get("plating") or []:
                plating.append(run_plating(con, sec, paths, log))
    finally:
        if con:
            con.close()
    fits = pd.concat(fits, ignore_index=True) if fits else pd.DataFrame()
    points = pd.concat(points, ignore_index=True) if points else pd.DataFrame()
    plating = pd.concat(plating, ignore_index=True) if plating else pd.DataFrame()
    for name, df in (("rate_fit", fits), ("rate_points", points), ("plating_kinetics", plating)):
        if len(df):
            out[name] = paths.exports / f"{name}.csv"
            df.to_csv(out[name], index=False)
    # with --only, keep the parts that were not re-run in the report
    if only and "rate" not in only and (paths.exports / "rate_fit.csv").exists():
        fits = pd.read_csv(paths.exports / "rate_fit.csv")
    if only and "plating" not in only and (paths.exports / "plating_kinetics.csv").exists():
        plating = pd.read_csv(paths.exports / "plating_kinetics.csv")
    out["report"] = paths.exports / "Model_report.md"
    text = report(fits, plating)
    if anode:
        text = text.replace("Nothing to model yet: model.yaml lists no batch with data in the database.\n", "")
        text += ("## Alloy anode, limiting step (not fitted to data)\n\n"
                 "See anode_rates.csv and anode_limits.csv. The voltage curve and reaction rate are published "
                 "silicon values; swelling and the inactive matrix are not modelled.\n")
    out["report"].write_text(text, encoding="utf-8")
    out["figures"] = paths.figures
    return out


def _safe(s: str) -> str:
    return "".join(ch if ch.isalnum() or ch in "-_." else "_" for ch in str(s))
