"""
Ground-truth checks for EIS reading and frequency extraction.

A synthetic spectrum Rs + (R1 || C1) + (R2 || C2) has known values of Z'
at every frequency. The checks:
  - the readers (BioLogic .mpt and the plain 3-column txt) return the same
    numbers that were written, with Im(Z) signed negative for capacitive;
  - Z' inside the measured range matches the analytic value;
  - a frequency outside the measured range gives NaN, never a straight-line
    guess (the bug that made W and Rct up in spectra stopping at 26 Hz);
  - axis labels say that extracted values are Z' at one frequency.

Run:  python -m pytest battery_analysis/analysis/eis
"""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from battery_analysis.analysis.eis.fitting import (
    extract_impedance_at_freq, extraction_ylabel, fit_measurement, format_freq,
)
from battery_analysis.analysis.eis.io import is_eis_file, load_eis_runs
from battery_analysis.analysis.eis.models import EISMeasurement

RS, R1, TAU1, R2, TAU2 = 5.0, 30.0, 1e-5, 60.0, 1e-2


def _z(freq):
    w = 2 * np.pi * np.asarray(freq, dtype=float)
    return RS + R1 / (1 + 1j * w * TAU1) + R2 / (1 + 1j * w * TAU2)


def _spectrum(f_hi=1e6, f_lo=20.0, n=40):
    freq = np.logspace(np.log10(f_hi), np.log10(f_lo), n)
    return freq, _z(freq)


# --- readers -----------------------------------------------------------------

def _write_mpt(path, freq, Z, cycles=None):
    cols = "freq/Hz\tRe(Z)/Ohm\t-Im(Z)/Ohm\tcycle number"
    rows = [f"{f:.6e}\t{z.real:.6f}\t{-z.imag:.6f}\t{c:.1f}"
            for f, z, c in zip(freq, Z, cycles if cycles is not None else np.ones(len(freq)))]
    header = ["EC-Lab ASCII FILE", "Nb header lines : 4", "", cols]
    path.write_text("\n".join(header + rows) + "\n", encoding="latin-1")


def test_biologic_mpt_reads_back_signed(tmp_path):
    freq, Z = _spectrum()
    f = tmp_path / "ADD at 0hrs.mpt"
    _write_mpt(f, freq, Z)
    assert is_eis_file(f)
    (fr, zr, zi), = load_eis_runs(f)
    assert np.allclose(fr, freq, rtol=1e-6)
    assert np.allclose(zr, Z.real, atol=1e-5)
    assert np.allclose(zi, Z.imag, atol=1e-5)        # negative for capacitive
    assert (zi < 0).all()


def test_biologic_mpt_splits_concatenated_sweeps(tmp_path):
    freq, Z = _spectrum(n=20)
    f = tmp_path / "three_sweeps.mpt"
    _write_mpt(f, np.tile(freq, 3), np.tile(Z, 3), cycles=np.repeat([1.0, 2.0, 3.0], len(freq)))
    runs = load_eis_runs(f)
    assert len(runs) == 3
    assert all(len(r[0]) == len(freq) for r in runs)


def test_plain_txt_reads_back(tmp_path):
    freq, Z = _spectrum()
    f = tmp_path / "3.7 V.txt"
    lines = ["freq. /Hz\tZ1 /ohm\tZ2 /ohm"] + [f"{a:.6e}\t{z.real:.6f}\t{z.imag:.6f}" for a, z in zip(freq, Z)]
    f.write_text("\n".join(lines) + "\n")
    assert is_eis_file(f)
    (fr, zr, zi), = load_eis_runs(f)
    assert np.allclose(zr, Z.real, atol=1e-5)
    assert np.allclose(zi, Z.imag, atol=1e-5)


# --- extraction --------------------------------------------------------------

@pytest.mark.parametrize("target", [1e4, 1e3, 100.0])
def test_extraction_inside_range_matches_analytic(target):
    freq, Z = _spectrum(n=120)
    got = extract_impedance_at_freq(freq, Z, target)
    assert got == pytest.approx(_z(target).real, rel=0.02)


@pytest.mark.parametrize("target", [10.0, 0.1, 1e7])
def test_extraction_outside_range_is_nan(target):
    freq, Z = _spectrum(f_lo=20.0)                     # lowest point 20 Hz, highest 1 MHz
    assert np.isnan(extract_impedance_at_freq(freq, Z, target))


def test_extraction_at_range_edge_is_kept():
    freq, Z = _spectrum(f_lo=10.0)
    edge = freq.min() * 1.005                          # rounding in the instrument's list
    assert np.isfinite(extract_impedance_at_freq(freq, Z, edge * 0.995))


def test_extrapolation_only_when_asked():
    freq, Z = _spectrum(f_lo=20.0)
    assert np.isfinite(extract_impedance_at_freq(freq, Z, 0.1, allow_extrapolation=True))


def test_fit_measurement_leaves_unmeasured_params_empty(capsys):
    freq, Z = _spectrum(f_lo=26.0)                     # like Kennedy's ADD 0 h spectrum
    m = EISMeasurement("1", "0h", freq, Z.real, Z.imag, source_file=None)
    result = fit_measurement(m, use_model=False, extract_at_freq=True,
                             freq_extraction={"Rs": 1e4, "Rsei": 1e3, "Rct": 10, "W": 0.1},
                             label="ADD / 0h")
    p = result.params
    assert np.isfinite(p["Rs"]) and np.isfinite(p["Rsei"])
    assert np.isnan(p["Rct"]) and np.isnan(p["W"])
    out = capsys.readouterr().out
    assert "ADD / 0h" in out and "Rct at 10 Hz" in out and "W at 0.1 Hz" in out


# --- labels ------------------------------------------------------------------

def test_format_freq():
    assert format_freq(1e4) == "10 kHz"
    assert format_freq(1e3) == "1 kHz"
    assert format_freq(10) == "10 Hz"
    assert format_freq(0.1) == "0.1 Hz"


def test_ylabel_names_the_extraction_frequency():
    cfg = SimpleNamespace(use_model=False, extract_at_freq=True, freq_extraction={"Rsei": 1000})
    assert extraction_ylabel(cfg, "Rsei", "Rsei (Ω)") == "Rsei (Ω)\n(Z′ at 1 kHz)"
    fitted = SimpleNamespace(use_model=True, extract_at_freq=False, freq_extraction={"Rsei": 1000})
    assert extraction_ylabel(fitted, "Rsei", "Rsei (Ω)") == "Rsei (Ω)"


def test_ivium_ids_gives_every_scan_and_skips_the_empty_block(tmp_path):
    """Same layout as a real IviumSoft file: an empty first block, mixed line endings, then the scans."""
    from battery_analysis.analysis.eis.io import is_eis_file, ivium_scans, load_eis_runs

    def block(title, method, rows, ocp=()):
        text = f"QR=QR,2,x,{title},y\r\nMethod={method}\r\nstarttime=2026-12-02 9:00:40\r\nFrequencies.amp[1]=0.005\r\n"
        text += f"primary_data    \r\x003         \r\n{len(rows)}        \r\n"
        text += "".join(f"{a:.5E}  {b:.5E} {f:.5E} \r\n" for a, b, f in rows)
        text += f"3         \r\nocpdata         \r\x003         \r\n{len(ocp)}        \r\n"
        return text + "".join(f"{i + 1:.5E}  {v:.5E}  0.00000E+00 \r\n" for i, v in enumerate(ocp))

    one, two = [(1.0, -0.5, 1e5), (20.0, -9.0, 10.0)], [(1.1, -0.6, 1e5), (22.0, -8.0, 10.0)]
    f = tmp_path / "1st cha.ids"
    f.write_bytes((block("Scan 1", "LinearSweep", [(0, 0, 0)] * 3) + block("Scan 1", "Impedance", one, (1.47, 1.48))
                   + block("Scan 2", "Impedance", two, (1.46,))).encode("latin-1"))
    assert is_eis_file(f)
    runs = load_eis_runs(f)
    assert len(runs) == 2
    for run, truth in zip(runs, (one, two)):
        assert np.allclose(np.column_stack([run[1], run[2], run[0]]), truth)
    scans = ivium_scans(f)
    assert [s["title"] for s in scans] == ["Scan 1", "Scan 2"] and scans[0]["ocp_v"] == 1.48
