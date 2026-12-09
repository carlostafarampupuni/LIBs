"""
The numbers behind an XRD pattern: background, peaks, d-spacing,
crystallite size, and which reference phase each peak belongs to.

Pure functions on numpy arrays — no database, no config objects — so each
step can be checked on its own.

    background      SNIP (statistics-sensitive non-linear iterative peak
                    clipping) on the square-root-of-intensity scale. Follows
                    broad humps (amorphous halo, sample holder) and leaves
                    the sharp Bragg peaks above it.
    peaks           scipy find_peaks on the smoothed, background-free
                    pattern; each peak is then fitted with a pseudo-Voigt
                    in a window around it for an accurate position and FWHM.
    d-spacing       Bragg's law, d = λ / (2 sin θ).
    crystallite     Scherrer, τ = K λ / (β cos θ), with β the peak FWHM
                    in radians after removing the instrument's own
                    broadening (β² = β_obs² − β_inst²).
    assignment      nearest reference peak within a 2θ tolerance.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict

import numpy as np
from scipy.ndimage import uniform_filter1d
from scipy.optimize import curve_fit
from scipy.signal import find_peaks, peak_widths, savgol_filter

# Kα1 wavelengths (Å) for the usual lab X-ray tube anodes.
ANODE_WAVELENGTH_A = {
    "cu": 1.5406, "co": 1.78897, "mo": 0.70930, "fe": 1.93604,
    "cr": 2.28970, "ag": 0.55941, "w": 0.20901,
}


def wavelength_for(anode: str | None, explicit: float | None = None,
                   from_file: float | None = None) -> tuple[float, str]:
    """λ in Å, and where it came from: the YAML wins, then the file, then the anode."""
    if explicit:
        return float(explicit), "xrd.yaml wavelength_A"
    if from_file:
        return float(from_file), "the raw file"
    key = (anode or "Cu").strip().lower()
    if key not in ANODE_WAVELENGTH_A:
        raise ValueError(f"Unknown anode {anode!r}; set wavelength_A in xrd.yaml instead "
                         f"(known anodes: {', '.join(sorted(ANODE_WAVELENGTH_A))})")
    return ANODE_WAVELENGTH_A[key], f"{key.capitalize()} Kα1"


# ---------------------------------------------------------------------------
# Smoothing and background
# ---------------------------------------------------------------------------

def smooth(y: np.ndarray, window: int) -> np.ndarray:
    """Savitzky–Golay smoothing (keeps peak heights better than a moving average).
    window <= 2 means no smoothing."""
    if window is None or window <= 2 or len(y) < 7:
        return np.asarray(y, dtype=float).copy()
    window = int(window) | 1                       # must be odd
    window = min(window, len(y) if len(y) % 2 else len(y) - 1)
    if window < 5:
        return np.asarray(y, dtype=float).copy()
    return savgol_filter(y, window, polyorder=3 if window > 5 else 2)


def snip_background(x: np.ndarray, y: np.ndarray, width_deg: float = 3.0) -> np.ndarray:
    """SNIP background. width_deg: about the widest peak you want kept (in 2θ);
    anything broader than this is treated as background."""
    y = np.asarray(y, dtype=float)
    n = len(y)
    if n < 5 or width_deg <= 0:
        return np.zeros_like(y)
    step = float(np.median(np.diff(x)))
    # Clip a moving-average copy: on raw counts SNIP follows the noise dips and
    # lands below the true background. (A moving average, unlike Savitzky–Golay,
    # never rings below zero beside a sharp peak.)
    y_in = y
    y = uniform_filter1d(y, size=max(1, int(round(0.3 / step))), mode="nearest")
    iterations = int(max(1, round(width_deg / step / 2)))
    iterations = min(iterations, n // 2 - 1) if n > 4 else 1
    # LLS operator: compresses dynamic range so small and large peaks clip alike.
    v = np.log(np.log(np.sqrt(np.clip(y, 0, None) + 1) + 1) + 1)
    for k in range(1, iterations + 1):
        left = np.empty_like(v); right = np.empty_like(v)
        left[k:] = v[:-k]; left[:k] = v[:k]
        right[:-k] = v[k:]; right[-k:] = v[-k:]
        v = np.minimum(v, (left + right) / 2)
    bg = (np.exp(np.exp(v) - 1) - 1) ** 2 - 1
    return np.minimum(np.clip(bg, 0, None), y_in)


# ---------------------------------------------------------------------------
# Peaks
# ---------------------------------------------------------------------------

def _pseudo_voigt(x, amp, center, fwhm, eta, base):
    sigma = fwhm / (2 * np.sqrt(2 * np.log(2)))
    gauss = np.exp(-((x - center) ** 2) / (2 * sigma ** 2))
    lorentz = 1 / (1 + ((x - center) / (fwhm / 2)) ** 2)
    return base + amp * (eta * lorentz + (1 - eta) * gauss)


@dataclass
class Peak:
    two_theta: float
    intensity: float          # height above background
    rel_intensity: float      # % of the strongest peak in this pattern
    fwhm_deg: float
    area: float
    d_spacing_A: float
    crystallite_nm: float | None
    fit: str                  # "pseudo-Voigt" or "half-height" (fit failed)
    phase: str = ""
    hkl: str = ""

    @property
    def assignment(self) -> str:
        return f"{self.phase} ({self.hkl})" if self.phase and self.hkl else self.phase

    def as_dict(self) -> dict:
        d = asdict(self)
        d["assignment"] = self.assignment
        return d


def d_spacing(two_theta_deg, wavelength_A: float):
    theta = np.radians(np.asarray(two_theta_deg, dtype=float) / 2)
    return wavelength_A / (2 * np.sin(theta))


def scherrer_nm(two_theta_deg: float, fwhm_deg: float, wavelength_A: float,
                k: float = 0.9, instrument_fwhm_deg: float = 0.0) -> float | None:
    """Crystallite size in nm; None if the peak is no broader than the instrument."""
    beta2 = fwhm_deg ** 2 - instrument_fwhm_deg ** 2
    if beta2 <= 0:
        return None
    beta = np.radians(np.sqrt(beta2))
    theta = np.radians(two_theta_deg / 2)
    return float(k * wavelength_A / (beta * np.cos(theta)) / 10.0)


def noise_sigma(y_raw: np.ndarray) -> float:
    """Point-to-point noise of a raw pattern (robust: peaks barely move the median)."""
    d = np.diff(np.asarray(y_raw, float))
    if len(d) < 3:
        return 0.0
    return float(1.4826 * np.median(np.abs(d - np.median(d))) / np.sqrt(2))


def find_xrd_peaks(x: np.ndarray, y_net: np.ndarray, wavelength_A: float, *,
                   min_prominence: float = 0.03, min_distance_deg: float = 0.2,
                   noise: float = 0.0, min_snr: float = 5.0, max_fwhm_deg: float | None = None,
                   max_peaks: int = 40, scherrer_k: float = 0.9,
                   instrument_fwhm_deg: float = 0.0, fit_peaks: bool = True) -> list[Peak]:
    """Peaks in a background-subtracted (and usually smoothed) pattern.

    min_prominence: fraction of the strongest peak a peak must stand out by
    (0.03 = 3 %); raise it if noise is picked up, lower it to catch small peaks.
    noise, min_snr: a peak must also stand min_snr × noise above its surroundings,
    so a pattern with no peaks (amorphous) does not return its noise as peaks.
    max_fwhm_deg: broader features are a hump, not a Bragg peak, and are dropped.
    """
    x = np.asarray(x, float); y = np.asarray(y_net, float)
    if len(x) < 10 or not np.isfinite(y).any() or np.nanmax(y) <= 0:
        return []
    step = float(np.median(np.diff(x)))
    top = float(np.nanmax(y))
    idx, props = find_peaks(y, prominence=max(min_prominence * top, min_snr * noise),
                            distance=max(1, int(round(min_distance_deg / step))))
    if len(idx) == 0:
        return []
    order = np.argsort(props["prominences"])[::-1][:max_peaks]
    idx = np.sort(idx[order])
    widths, _, left_ips, right_ips = peak_widths(y, idx, rel_height=0.5)

    peaks: list[Peak] = []
    for i, w_pts in zip(idx, widths):
        center = float(x[i]); height = float(y[i]); fwhm = float(w_pts * step)
        how = "half-height"
        if fit_peaks:
            half = max(3 * fwhm, 6 * step)
            win = (x > center - half) & (x < center + half)
            if win.sum() >= 7:
                try:
                    p0 = [height, center, max(fwhm, 2 * step), 0.5, 0.0]
                    lo = [0, center - fwhm, step / 2, 0, -0.2 * top]
                    hi = [3 * height + 1e-12, center + fwhm, 10 * max(fwhm, step), 1, 0.5 * top]
                    popt, _ = curve_fit(_pseudo_voigt, x[win], y[win], p0=p0,
                                        bounds=(lo, hi), maxfev=4000)
                    amp, c, f, _eta, base = popt
                    if abs(c - center) < max(fwhm, 2 * step) and f > 0:
                        center, height, fwhm, how = float(c), float(amp), float(f), "pseudo-Voigt"
                except (RuntimeError, ValueError):
                    pass
        if max_fwhm_deg and fwhm > max_fwhm_deg:
            continue
        # Area of the pseudo-Voigt ≈ height × FWHM × (between 1.064 G and 1.571 L); use the mean
        area = height * fwhm * 1.3
        peaks.append(Peak(
            two_theta=center, intensity=height, rel_intensity=0.0, fwhm_deg=fwhm, area=area,
            d_spacing_A=float(d_spacing(center, wavelength_A)),
            crystallite_nm=scherrer_nm(center, fwhm, wavelength_A, scherrer_k, instrument_fwhm_deg),
            fit=how,
        ))
    if not peaks:
        return []
    strongest = max(p.intensity for p in peaks) or 1.0
    for p in peaks:
        p.rel_intensity = 100.0 * p.intensity / strongest
    return peaks


# ---------------------------------------------------------------------------
# Reference matching
# ---------------------------------------------------------------------------

@dataclass
class RefPeak:
    phase: str
    two_theta: float
    hkl: str = ""
    intensity: float = 100.0


def ref_two_theta_from_d(d_A: float, wavelength_A: float) -> float | None:
    s = wavelength_A / (2 * d_A)
    if not 0 < s <= 1:
        return None
    return float(np.degrees(2 * np.arcsin(s)))


def assign_peaks(peaks: list[Peak], refs: list[RefPeak], tolerance_deg: float = 0.2) -> None:
    """Label each peak with the nearest reference peak within tolerance (in place).
    A peak with no reference near it stays unassigned."""
    if not refs:
        return
    ref_x = np.array([r.two_theta for r in refs])
    for p in peaks:
        j = int(np.argmin(np.abs(ref_x - p.two_theta)))
        if abs(ref_x[j] - p.two_theta) <= tolerance_deg:
            p.phase, p.hkl = refs[j].phase, refs[j].hkl


def phase_summary(peaks: list[Peak]) -> dict[str, dict]:
    """Per phase: number of matched peaks and share of total peak area (a rough,
    uncalibrated indicator of how much of each phase is there — not a Rietveld fraction)."""
    total = sum(p.area for p in peaks) or 1.0
    out: dict[str, dict] = {}
    for p in peaks:
        name = p.phase or "unassigned"
        s = out.setdefault(name, {"n_peaks": 0, "area_share_pct": 0.0})
        s["n_peaks"] += 1
        s["area_share_pct"] += 100.0 * p.area / total
    return out


def process_pattern(x, y, wavelength_A: float, *, two_theta_range=None, smoothing_window: int = 7,
                    background: str = "snip", background_width_deg: float = 3.0,
                    **peak_kwargs) -> dict:
    """Run the full chain on one pattern. Returns arrays (x, raw, smooth, background,
    net) and the list of peaks."""
    x = np.asarray(x, float); y = np.asarray(y, float)
    if two_theta_range:
        lo, hi = two_theta_range
        keep = (x >= lo) & (x <= hi)
        x, y = x[keep], y[keep]
    ys = smooth(y, smoothing_window)
    bg = snip_background(x, ys, background_width_deg) if background == "snip" else np.zeros_like(ys)
    net = ys - bg
    peak_kwargs.setdefault("noise", noise_sigma(y))
    if background == "snip":
        peak_kwargs.setdefault("max_fwhm_deg", background_width_deg)
    peaks = find_xrd_peaks(x, net, wavelength_A, **peak_kwargs)
    return {"x": x, "raw": y, "smooth": ys, "background": bg, "net": net, "peaks": peaks}
