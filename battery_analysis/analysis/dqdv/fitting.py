"""
dQ/dV calculation — ported verbatim from calculate_dqdv /
_extract_cycle_from_csv in the original battery_analysis/dqdv.py.

Reuses cycling_common's profile-CSV reading (the "*_Cycle.csv" files
already discovered for the Cycle technique) — no new raw-file reader.
extract_cycle_profile() itself (the column-matching raw-trace reader)
now lives in cycling_common.io, shared with the Cycle/Rate
voltage-vs-capacity profile plots, which need the exact same trace with
no dQ/dV-specific smoothing on top.
"""
from __future__ import annotations

from typing import Optional

import numpy as np
from scipy.signal import savgol_filter

from battery_analysis.analysis.cycling_common.io import extract_cycle_profile, ordinal

__all__ = ["ordinal", "calculate_dqdv", "dqdv_even_voltage", "extract_cycle_dqdv"]


def calculate_dqdv(capacity, voltage, smoothing_window: int = 51):
    """
    dQ/dV from raw capacity/voltage arrays, in original measurement order
    (not sorted by voltage — sorting destroys the physical trajectory and
    creates spiking artefacts on flat plateaux). Savitzky-Golay smoothing
    then np.gradient, exactly as the original.
    """
    mask = ~(np.isnan(capacity) | np.isnan(voltage))
    cap = np.asarray(capacity)[mask]
    volt = np.asarray(voltage)[mask]
    if len(volt) == 0:
        return None, None

    win = int(smoothing_window)
    if win % 2 == 0:
        win += 1
    win = min(win, len(cap) if len(cap) % 2 == 1 else len(cap) - 1)
    if win < 5:
        return None, None

    try:
        cap_smooth = savgol_filter(cap, win, polyorder=2)
        dcap = np.gradient(cap_smooth)
        dvolt = np.gradient(volt)
        valid = np.isfinite(dcap) & np.isfinite(dvolt) & (np.abs(dvolt) > 1e-6)
        if valid.sum() < 5:
            return None, None

        dqdv = dcap[valid] / dvolt[valid]
        volt_valid = volt[valid]
        finite = np.isfinite(dqdv) & np.isfinite(volt_valid)
        if finite.sum() < 5:
            return None, None

        return volt_valid[finite], dqdv[finite]
    except Exception as e:
        print(f"dQ/dV error: {e}")
        return None, None


def dqdv_even_voltage(voltage, capacity, step_mV: float = 2.0, smoothing_mV: float = 20.0):
    """
    dQ/dV on an even voltage grid. By hand it is: how much capacity passed between
    two voltages, divided by the voltage difference.

    1. A cycler logs small steps back and forth in voltage; keep only the furthest
       voltage reached so far, so each voltage has one capacity.
    2. Read the capacity every step_mV.
    3. Slope of a parabola fitted over smoothing_mV around each point (Savitzky-Golay).

    Sign: positive while the voltage rises, negative while it falls. A wider
    smoothing_mV lowers and widens a sharp peak, so compare heights only at the same value.
    """
    v, q = np.asarray(voltage, float), np.asarray(capacity, float)
    ok = np.isfinite(v) & np.isfinite(q)
    v, q = v[ok], q[ok]
    if len(v) < 5:
        return None, None
    sign = 1.0 if v[-1] > v[0] else -1.0
    reached = np.maximum.accumulate(sign * v)
    last = np.r_[reached[1:] != reached[:-1], True]
    step = step_mV / 1e3
    grid = np.arange(np.ceil(reached[0] / step) * step, reached[-1], step)
    win = max(int(round(smoothing_mV / step_mV)) | 1, 5)
    if len(grid) < win:
        return None, None
    slope = savgol_filter(np.interp(grid, reached[last], q[last]), win, polyorder=2, deriv=1, delta=step)
    return sign * grid, sign * slope


def extract_cycle_dqdv(profile_path, cycle_num: int, mode: str, smoothing_window: int = 51):
    """
    Load one ordinal cycle's charge or discharge dQ/dV from a *_Cycle.csv
    profile file. mode: "charge" | "discharge". Cathode convention (no
    instrument-mode swap — that's an anode-only concern, same as rate.py).
    """
    voltage, capacity = extract_cycle_profile(profile_path, cycle_num, mode)
    if voltage is None:
        return None, None
    return calculate_dqdv(capacity, voltage, smoothing_window)
