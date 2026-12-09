"""XRD numbers and narrative per sample, for analyze_xrd(), story() and export_features().
Also writes every peak of every pattern to exports/XRD/XRD_peaks_<batch>.csv."""
from __future__ import annotations

import pandas as pd

from battery_analysis.analysis.xrd.processing import Peak, phase_summary


def _peaks_from_df(df: pd.DataFrame) -> list[Peak]:
    return [Peak(two_theta=r.two_theta, intensity=r.intensity or 0.0, rel_intensity=r.rel_intensity or 0.0,
                 fwhm_deg=r.fwhm_deg or 0.0, area=r.area or 0.0, d_spacing_A=r.d_spacing,
                 crystallite_nm=r.crystallite_nm if pd.notna(r.crystallite_nm) else None,
                 fit=r.fit or "", phase=r.phase or "", hkl=r.hkl or "")
            for r in df.itertuples()]


def summarise_peaks(peaks: list[Peak]) -> dict:
    if not peaks:
        return {"n_peaks": 0}
    strongest = max(peaks, key=lambda p: p.intensity)
    sizes = [p.crystallite_nm for p in peaks if p.crystallite_nm]
    out = {
        "n_peaks": len(peaks),
        "strongest_peak": {
            "two_theta": round(strongest.two_theta, 3),
            "d_spacing_A": round(strongest.d_spacing_A, 4),
            "fwhm_deg": round(strongest.fwhm_deg, 3),
        },
        "crystallite_nm": {
            "strongest_peak": round(strongest.crystallite_nm, 1) if strongest.crystallite_nm else None,
            "mean": round(sum(sizes) / len(sizes), 1) if sizes else None,
        },
        "phases": {k: {"n_peaks": v["n_peaks"], "area_share_pct": round(v["area_share_pct"], 1)}
                   for k, v in phase_summary(peaks).items()},
    }
    if strongest.assignment:
        out["strongest_peak"]["assignment"] = strongest.assignment
    return out


def _narrative(sample: str, s: dict, n_patterns: int) -> str:
    if not s.get("n_peaks"):
        return f"**{sample}**\n- XRD: no peaks found (amorphous, or lower min_prominence in xrd.yaml)"
    sp = s["strongest_peak"]
    lines = [f"**{sample}**"]
    where = f" — {sp['assignment']}" if sp.get("assignment") else ""
    lines.append(f"- {s['n_peaks']} peaks; strongest at 2θ = {sp['two_theta']:.2f}° "
                 f"(d = {sp['d_spacing_A']:.3f} Å, FWHM {sp['fwhm_deg']:.3f}°){where}")
    if sp["fwhm_deg"] > 1.0:
        lines.append("- Peaks are broad (FWHM > 1°): nanocrystalline or largely amorphous material")
    phases = {k: v for k, v in s["phases"].items() if k != "unassigned"}
    if phases:
        parts = [f"{k} ({v['n_peaks']} peaks, {v['area_share_pct']:.0f} % of peak area)"
                 for k, v in sorted(phases.items(), key=lambda kv: -kv[1]["area_share_pct"])]
        lines.append(f"- Phases matched: {', '.join(parts)}")
        un = s["phases"].get("unassigned")
        if un:
            lines.append(f"- {un['n_peaks']} peak(s) match no reference "
                         f"({un['area_share_pct']:.0f} % of peak area) — an extra phase or impurity?")
    c = s["crystallite_nm"]
    if c.get("mean"):
        lines.append(f"- Scherrer crystallite size: {c['strongest_peak'] or '—'} nm (strongest peak), "
                     f"{c['mean']} nm (mean of all peaks) — a lower bound if strain broadens the peaks")
    if n_patterns > 1:
        lines.append(f"- {n_patterns} patterns measured; numbers above are from the first replicate")
    return "\n".join(lines)


def run_analysis(config, xrd_cfg, repo, project_id: int, verbose: bool = True,
                 batch_name: str | None = None) -> dict:
    exps = repo.list_xrd_experiments(project_id, batch_name=batch_name)
    out: dict = {}
    if exps.empty:
        return out

    all_rows = []
    for _, row in exps.iterrows():
        df = repo.load_xrd_peaks(int(row["experiment_id"]))
        if not df.empty:
            all_rows.append(df.assign(sample=row["sample"], file=row["source_folder"],
                                      replicate=row["replicate_number"]))

    order = xrd_cfg.samples or list(dict.fromkeys(exps["sample"]))
    for sample in order:
        rows = exps[exps["sample"] == sample]
        if rows.empty:
            continue
        rep = rows[rows["is_representative"] == 1]
        rep = rep.iloc[0] if not rep.empty else rows.iloc[0]
        peaks = _peaks_from_df(repo.load_xrd_peaks(int(rep["experiment_id"])))
        s = summarise_peaks(peaks)
        text = _narrative(sample, s, len(rows))
        if verbose:
            print(text + "\n")
        out[sample] = {**s, "narrative": text}

    if all_rows:
        table = pd.concat(all_rows, ignore_index=True)
        cols = ["sample", "replicate", "file", "two_theta", "d_spacing", "intensity", "rel_intensity",
                "fwhm_deg", "crystallite_nm", "phase", "hkl", "assignment", "area", "fit", "wavelength_a"]
        table = table[[c for c in cols if c in table.columns]].rename(columns={
            "two_theta": "2theta_deg", "d_spacing": "d_A", "wavelength_a": "wavelength_A"})
        exp_dir = config.resolve(config.paths.exports_root) / "XRD"
        exp_dir.mkdir(parents=True, exist_ok=True)
        path = exp_dir / f"XRD_peaks_{batch_name or 'all'}.csv"
        table.round(5).to_csv(path, index=False)
        if verbose:
            print(f"📄 Peak table: {path}")
    return out
