"""
Rate capability of a cathode ‖ Li-metal coin cell, simulated with PyBaMM and
fitted to measured data.

The model
---------
PyBaMM's half-cell option ({"working electrode": "positive"}): a porous
cathode against a lithium-metal counter electrode, SPMe physics by default
(DFN on request), plus a lumped "contact resistance" in series. Geometry is
a coin cell (default 14 mm disc); everything else starts from a published
parameter set:

    NMC  -> Xu2019 (NMC532 ‖ Li half cell, as published)
    LFP  -> Xu2019 cell + Prada2013 LiFePO4 cathode and electrolyte
    LMR  -> treated as NMC, with a warning: LMR's activation and voltage
            hysteresis are not in any PyBaMM parameter set

Calibration and fit
-------------------
1. Loading: the cathode thickness is scaled so the simulated capacity at
   the lowest C-rate equals the measured one. (Capacity scales linearly with
   thickness, so one correction is enough.)
2. Fit: two numbers are fitted to the measured capacity at every C-rate:
     R_series  lumped series resistance [Ohm]: Li-metal interface, SEI,
               contacts. This is where a better or worse anode shows up.
     D_factor  multiplier on the cathode's solid diffusivity.
   Both are fitted in log space with scipy's least_squares.

Assumptions you should know before quoting a number: each C-rate is
simulated as a discharge from fully charged (the measured protocol may
charge at a different rate), the counter electrode's own kinetics come from
Xu2019, and R_series lumps every resistance the model does not resolve.
"""
from __future__ import annotations

import math
import warnings
from dataclasses import dataclass, field

import numpy as np


def _update(values, new: dict) -> None:
    """Add or replace parameters. PyBaMM before 26.x needs check_already_exists=False; newer rejects it."""
    try:
        values.update(new, check_already_exists=False)
    except TypeError:
        values.update(new)

LFP_THEORETICAL_MAH_G = 170.0
CHEMISTRIES = ("NMC", "LFP", "LMR")

_PRADA_KEYS = (
    "Electrolyte conductivity [S.m-1]", "Electrolyte diffusivity [m2.s-1]",
    "Initial concentration in electrolyte [mol.m-3]", "Cation transference number",
    "Separator porosity", "Separator thickness [m]",
)


@dataclass
class HalfCell:
    chemistry: str = "LFP"
    diameter_mm: float = 14.0
    v_min: float = 2.5
    v_max: float = 3.8
    model: str = "SPMe"                     # or "DFN"
    overrides: dict = field(default_factory=dict)   # any PyBaMM parameter by name

    def parameter_values(self, thickness_factor=1.0, r_series=0.0, d_factor=1.0):
        import pybamm

        chem = self.chemistry.upper()
        if chem not in CHEMISTRIES:
            raise ValueError(f"chemistry must be one of {CHEMISTRIES}, not {self.chemistry!r}")
        if chem == "LMR":
            warnings.warn("LMR is modelled with NMC parameters: activation and hysteresis are not included.")
        pv = pybamm.ParameterValues("Xu2019")
        if chem == "LFP":
            pr = pybamm.ParameterValues("Prada2013")
            for k in pr.keys():
                if "ositive" in k or k in _PRADA_KEYS:
                    _update(pv, {k: pr[k]})
        area = math.pi * (self.diameter_mm / 2000.0) ** 2
        side = math.sqrt(area)
        _update(pv, {
            "Electrode height [m]": side, "Electrode width [m]": side,
            "Lower voltage cut-off [V]": self.v_min, "Upper voltage cut-off [V]": self.v_max,
            "Open-circuit voltage at 0% SOC [V]": self.v_min, "Open-circuit voltage at 100% SOC [V]": self.v_max,
            "Contact resistance [Ohm]": r_series,
        })
        _update(pv, dict(self.overrides))
        pv.update({
            "Positive electrode thickness [m]": pv["Positive electrode thickness [m]"] * thickness_factor,
            "Positive particle diffusivity [m2.s-1]": _scale(pv["Positive particle diffusivity [m2.s-1]"], d_factor),
        })
        # start fully lithiated-out (charged): 2 % of max concentration in the cathode
        cmax = pv["Maximum concentration in positive electrode [mol.m-3]"]
        pv.update({"Initial concentration in positive electrode [mol.m-3]": 0.02 * cmax})
        return pv

    def build_model(self):
        import pybamm

        opts = {"working electrode": "positive", "contact resistance": "true"}
        cls = pybamm.lithium_ion.DFN if self.model.upper() == "DFN" else pybamm.lithium_ion.SPMe
        return cls(opts)


def _scale(value, factor):
    """Multiply a PyBaMM parameter that may be a number or a function."""
    if factor == 1.0:
        return value
    if callable(value):
        return lambda *args: value(*args) * factor
    return value * factor


def discharge_capacity_mah(cell: HalfCell, current_a: float, pv=None) -> float:
    """Capacity (mAh) of one constant-current discharge from charged to v_min."""
    import pybamm

    pv = pv or cell.parameter_values()
    cap_ah = pv["Nominal cell capacity [A.h]"] * 3.0       # generous upper bound on capacity
    hours = max(cap_ah / max(current_a, 1e-12), 0.05)
    exp = pybamm.Experiment([f"Discharge at {current_a:.6g} A for {hours:.6g} hours or until {cell.v_min} V"])
    try:
        sol = pybamm.Simulation(cell.build_model(), parameter_values=pv, experiment=exp).solve()
        return float(sol["Discharge capacity [A.h]"].entries[-1] * 1000.0)
    except Exception:
        return 0.0          # the cell cannot deliver this current at all: zero capacity, like 10C on a bad anode


def rate_curve(cell: HalfCell, currents_a, thickness_factor=1.0, r_series=0.0, d_factor=1.0) -> np.ndarray:
    pv = cell.parameter_values(thickness_factor, r_series, d_factor)
    return np.array([discharge_capacity_mah(cell, i, pv) for i in currents_a])


@dataclass
class RateFit:
    c_rates: np.ndarray
    measured_mah_g: np.ndarray
    simulated_mah_g: np.ndarray
    r_series_ohm: float
    d_factor: float
    thickness_factor: float
    rmse_mah_g: float
    ok: bool
    message: str = ""


def fit_rate_capability(cell: HalfCell, c_rates, measured_mah_g, active_mass_g: float,
                        c_rate_basis_mah_g: float = LFP_THEORETICAL_MAH_G,
                        fit_diffusivity: bool = True, max_evals: int = 60) -> RateFit:
    """
    c_rates / measured_mah_g: one value per C-rate (use the median of repeated cycles).
    active_mass_g and c_rate_basis_mah_g turn a C-rate into a current the way the
    cycler did: I(1C) = basis × mass.
    """
    from scipy.optimize import least_squares

    c = np.asarray(c_rates, float)
    q = np.asarray(measured_mah_g, float)
    order = np.argsort(c)
    c, q = c[order], q[order]
    one_c_a = c_rate_basis_mah_g * active_mass_g / 1000.0
    currents = c * one_c_a

    # 1. loading: match capacity at the lowest C-rate with no added resistance
    q_low_model = rate_curve(cell, currents[:1])[0] / active_mass_g
    if q_low_model <= 0:
        return RateFit(c, q, np.zeros_like(q), np.nan, np.nan, np.nan, np.nan, False,
                       "the model gave no capacity at the lowest C-rate")
    tf = q[0] / q_low_model

    # 2. fit R_series (and D_factor) to every C-rate
    def residuals(x):
        r = 10 ** x[0]
        d = 10 ** x[1] if fit_diffusivity else 1.0
        sim = rate_curve(cell, currents, tf, r, d) / active_mass_g
        return (sim - q) / max(q.max(), 1e-9)

    lo = [-2.0] + ([-3.0] if fit_diffusivity else [])
    hi = [3.5] + ([2.0] if fit_diffusivity else [])
    # coarse grid first, so the local fit starts near the right answer
    grid = [(r, d) for r in np.linspace(-1, 3, 9) for d in (np.linspace(-2, 1, 4) if fit_diffusivity else [0.0])]
    scores = [float(np.sum(residuals([r, d][: len(lo)]) ** 2)) for r, d in grid]
    x0 = list(grid[int(np.argmin(scores))][: len(lo)])
    try:
        res = least_squares(residuals, x0, bounds=(lo, hi), diff_step=0.05, max_nfev=max_evals)
        x, ok, msg = res.x, bool(res.success), res.message
    except Exception as e:      # never let one bad cell stop a whole project
        x, ok, msg = np.array(x0), False, f"fit failed: {e}"
    r, d = 10 ** x[0], (10 ** x[1] if fit_diffusivity else 1.0)
    sim = rate_curve(cell, currents, tf, r, d) / active_mass_g
    rmse = float(np.sqrt(np.mean((sim - q) ** 2)))
    return RateFit(c, q, sim, float(r), float(d), float(tf), rmse, ok, str(msg))
