"""
Raw XRD files -> experiment + xrd_point + xrd_peak rows.

Every file in Data/<data_subfolder>/ (sub-folders included) is tried; the
format is worked out from the file itself (reader.py). Files named
<sample>-<number> become replicate <number> of <sample>, as for every other
technique. Peaks are found here, at import, with the settings in xrd.yaml,
so re-running the import after changing a setting updates them.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from battery_analysis.analysis.xrd.processing import (
    RefPeak, assign_peaks, process_pattern, ref_two_theta_from_d, wavelength_for,
)
from battery_analysis.analysis.xrd.reader import IGNORED_SUFFIXES, XRDReadError, read_xrd
from battery_analysis.discovery import color_for

_REPLICATE = re.compile(r"^(.*?)[-_ ](\d+)$")


@dataclass
class XRDFile:
    path: Path
    sample: str
    replicate: int


def sample_from_stem(stem: str, names: dict[str, str]) -> tuple[str, int]:
    """'SampleA-2' -> ('SampleA', 2). `names` maps a file-name sample (or the
    start of one) to the sample name to use."""
    m = _REPLICATE.match(stem)
    base, rep = (m.group(1), int(m.group(2))) if m else (stem, 1)
    if base in names:
        return names[base], rep
    for prefix in sorted(names, key=len, reverse=True):
        if stem.startswith(prefix):
            return names[prefix], rep
    return base, rep


def discover_xrd_files(data_dir: Path, names: dict[str, str]) -> list[XRDFile]:
    files = []
    for path in sorted(data_dir.rglob("*")):
        if (not path.is_file() or path.name.startswith((".", "~$"))
                or path.suffix.lower() in IGNORED_SUFFIXES):
            continue
        sample, rep = sample_from_stem(path.stem, names)
        files.append(XRDFile(path, sample, rep))
    return files


# ---------------------------------------------------------------------------
# References
# ---------------------------------------------------------------------------

def _read_reference_file(path: Path) -> list[tuple[float, float, str]]:
    """Columns 2θ, intensity[, hkl]; lines that don't start with two numbers are skipped."""
    out = []
    for line in path.read_text(errors="replace").splitlines():
        parts = [p for p in re.split(r"[,\t; ]+", line.strip()) if p]
        if len(parts) < 2:
            continue
        try:
            x, y = float(parts[0]), float(parts[1])
        except ValueError:
            continue
        out.append((x, y, " ".join(parts[2:]).strip("()")))
    return out


def build_references(xrd_cfg, wavelength_A: float, data_root: Path) -> list[RefPeak]:
    refs: list[RefPeak] = []
    for ref in xrd_cfg.references:
        lines: list[tuple[float, float, str]] = []
        for p in ref.peaks:
            x = p.two_theta if p.two_theta is not None else (
                ref_two_theta_from_d(p.d_A, wavelength_A) if p.d_A else None)
            if x is not None:
                lines.append((x, p.intensity, p.hkl))
        if ref.file:
            f = data_root / ref.file
            if f.exists():
                lines.extend(_read_reference_file(f))
            else:
                print(f"⚠️  Reference file for {ref.name!r} not found: {f}")
        if not lines:
            print(f"⚠️  Reference {ref.name!r} has no peaks — add peaks: or file:")
            continue
        top = max(i for _, i, _ in lines) or 1.0
        for x, i, hkl in lines:
            rel = 100.0 * i / top
            if rel >= ref.min_intensity:
                refs.append(RefPeak(ref.name, float(x), hkl, rel))
    return refs


# ---------------------------------------------------------------------------
# Import
# ---------------------------------------------------------------------------

def analyse_pattern(x, y, xrd_cfg, wavelength_A: float, refs: list[RefPeak]) -> dict:
    result = process_pattern(
        x, y, wavelength_A,
        two_theta_range=xrd_cfg.two_theta_range,
        smoothing_window=xrd_cfg.smoothing_window,
        background=xrd_cfg.background,
        background_width_deg=xrd_cfg.background_width_deg,
        min_prominence=xrd_cfg.min_prominence,
        min_snr=xrd_cfg.min_snr,
        min_distance_deg=xrd_cfg.min_distance_deg,
        max_peaks=xrd_cfg.max_peaks,
        scherrer_k=xrd_cfg.scherrer_k,
        instrument_fwhm_deg=xrd_cfg.instrument_fwhm_deg,
        fit_peaks=xrd_cfg.fit_peaks,
    )
    assign_peaks(result["peaks"], refs, xrd_cfg.match_tolerance_deg)
    return result


def import_xrd(config, xrd_cfg, repo, project_id: int, batch_name: str | None = None) -> int:
    """Read every pattern in the batch folder, find its peaks, store both.
    Returns the number of patterns imported."""
    data_root = config.resolve(config.paths.data_root)
    data_dir = data_root / xrd_cfg.data_subfolder
    batch_name = batch_name or Path(xrd_cfg.data_subfolder).name
    if not data_dir.is_dir():
        print(f"⚠️  XRD folder not found: {data_dir}")
        return 0

    names = {**config.sample_aliases(), **xrd_cfg.sample_names}
    files = discover_xrd_files(data_dir, names)
    if not files:
        print(f"⚠️  No files in {data_dir}")
        return 0

    first_rep = {}
    for f in files:
        first_rep[f.sample] = min(first_rep.get(f.sample, f.replicate), f.replicate)

    colors: dict[str, str] = {}
    imported = 0
    refs_cache: dict[float, list[RefPeak]] = {}
    for f in files:
        try:
            pattern = read_xrd(f.path)
        except XRDReadError as e:
            print(f"⚠️  {e}")
            continue
        wl, wl_source = wavelength_for(xrd_cfg.anode, xrd_cfg.wavelength_A, pattern.wavelength_A)
        refs = refs_cache.setdefault(wl, build_references(xrd_cfg, wl, data_root))
        result = analyse_pattern(pattern.two_theta, pattern.intensity, xrd_cfg, wl, refs)

        if f.sample not in colors:
            override = config.sample_override(f.sample)
            colors[f.sample] = (override.color if override and override.color else None) \
                or color_for(len(colors), config.palette or None)
        cell = config.cell_metadata_for(f.sample)
        sample_id = repo.get_or_create_sample(project_id, f.sample, color=colors[f.sample])
        experiment_id = repo.get_or_create_experiment(
            project_id, sample_id, technique="xrd",
            source_folder=str(f.path.relative_to(data_dir)), batch_name=batch_name,
            replicate_number=f.replicate, is_representative=(f.replicate == first_rep[f.sample]),
            cathode=cell.cathode, anode=cell.anode, cell_type=cell.cell_type,
            electrolyte=cell.electrolyte, additives=cell.additives,
            temperature_c=cell.temperature_c, notes=cell.notes,
        )
        repo.clear_xrd(experiment_id)
        repo.save_raw_file(experiment_id, str(f.path))
        repo.save_xrd_points(experiment_id, pattern.two_theta, pattern.intensity)
        repo.save_xrd_peaks(experiment_id, [
            {**p.as_dict(), "d_spacing": p.d_spacing_A, "wavelength_a": wl} for p in result["peaks"]
        ])
        imported += 1
        n_assigned = sum(1 for p in result["peaks"] if p.phase)
        span = f"{np.min(pattern.two_theta):.1f}–{np.max(pattern.two_theta):.1f}°"
        print(f"   {f.path.name}: {pattern.source_format}, {len(pattern)} points, {span}, "
              f"λ={wl:.4f} Å ({wl_source}), {len(result['peaks'])} peaks"
              + (f", {n_assigned} matched to references" if refs else ""))

    if imported:
        print(f"✅  Imported {imported} XRD pattern(s) from {data_dir.name}.")
    else:
        print(f"⚠️  No XRD pattern could be read in {data_dir}")
    return imported
