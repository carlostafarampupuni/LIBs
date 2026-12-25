"""
Metal plating on a bare or coated current collector (anode-free cells):
what share of the measured plating overpotential can kinetics explain?

PyBaMM's plating model (O'Kane et al. 2020/2022, parameter set OKane2022)
uses Butler–Volmer kinetics with

    j0 = F · k · c_e                 (exchange-current density, A/m²)
    j  = j0 · [exp(α_p·f·η) − exp(−(1−α_p)·f·η)],   f = F/RT

This module takes those expressions and PyBaMM's own α_p, and inverts them:
from the measured plating plateau overpotential η at the measured current
density j, it returns the rate constant k that PyBaMM would need.

How to read the result
----------------------
- k between about 1e-11 and 1e-5 m/s: the overpotential is plausibly
  kinetic. Lower k = harder plating (bare foil); higher k = easier (seeded or
  coated foil). Compare samples on this number.
- k below 1e-11 m/s: no realistic plating kinetics give that much
  overpotential. The excess is resistance (SEI, electrolyte decomposition,
  poor contact) — usually alongside a low Coulombic efficiency.

What this is not: nucleation physics (critical radius, island growth,
dendrites). The measured plateau already includes the Na or Li counter
electrode and ohmic drop, so k is an *apparent* value for the whole cell.

For full simulations of a plate–strip cycle, see build_anode_free_model()
(a plating-dominated DFN; workaround documented in its docstring).
"""
from __future__ import annotations

import math

import numpy as np


def _update(values, new: dict) -> None:
    """Add or replace parameters. PyBaMM before 26.x needs check_already_exists=False; newer rejects it."""
    try:
        values.update(new, check_already_exists=False)
    except TypeError:
        values.update(new)

F = 96485.33212
R = 8.314462618

NA_MOLAR_MASS = 22.99e-3      # kg/mol
NA_DENSITY = 971.0            # kg/m³
KINETIC_K_MIN = 1e-11         # m/s; below this the overpotential is not kinetic


def okane_alpha() -> float:
    """PyBaMM's plating transfer coefficient (OKane2022); 0.65 if PyBaMM is absent."""
    try:
        import pybamm
        return float(pybamm.ParameterValues("OKane2022")["Lithium plating transfer coefficient"])
    except Exception:
        return 0.65


def rate_constant_from_overpotential(eta_v: float, j_ma_cm2: float, c_e_mol_l: float = 1.0,
                                     temperature_k: float = 298.15, alpha: float | None = None) -> float:
    """Apparent plating rate constant k [m/s] from |overpotential| [V] at current density [mA/cm²]."""
    eta = abs(float(eta_v))
    if not np.isfinite(eta) or eta <= 0 or j_ma_cm2 <= 0:
        return float("nan")
    a = okane_alpha() if alpha is None else alpha
    f = F / (R * temperature_k)
    j = j_ma_cm2 * 10.0                                # mA/cm² -> A/m²
    c_e = c_e_mol_l * 1000.0                           # mol/L -> mol/m³
    with np.errstate(over="ignore"):
        bracket = math.exp(min(a * f * eta, 700)) - math.exp(-(1 - a) * f * eta)
    return j / (F * c_e * bracket)


def overpotential_from_rate_constant(k: float, j_ma_cm2: float, c_e_mol_l: float = 1.0,
                                     temperature_k: float = 298.15, alpha: float | None = None) -> float:
    """Forward model: |η| [V] that PyBaMM's kinetics need to plate at j with rate constant k."""
    from scipy.optimize import brentq

    a = okane_alpha() if alpha is None else alpha
    f = F / (R * temperature_k)
    j = j_ma_cm2 * 10.0
    j0 = F * k * c_e_mol_l * 1000.0
    g = lambda eta: j0 * (math.exp(a * f * eta) - math.exp(-(1 - a) * f * eta)) - j
    return brentq(g, 0.0, 5.0)


def classify(k: float) -> str:
    if not np.isfinite(k):
        return "no data"
    return "kinetic" if k >= KINETIC_K_MIN else "resistive (beyond kinetics)"


def build_anode_free_model(area_m2: float, plating_rate_constant_m_s: float | None = None,
                           negative_electrode_thickness_m: float = 2.0e-6, host_fraction: float = 0.01,
                           plating_option: str = "partially reversible", sodium: bool = True):
    """
    A plating-dominated DFN for anode-free cells (from the 5_Patterning AFSB study).
    PyBaMM has no anode-free template: this keeps a ~2 µm, nearly empty negative
    electrode so almost all capacity must plate. With sodium=True the plated metal's
    partial molar volume is Na's. Kinetics stay OKane2022 (Li) unless you pass k.
    Returns (model, parameter_values).
    """
    import pybamm

    model = pybamm.lithium_ion.DFN({"lithium plating": plating_option})
    pv = pybamm.ParameterValues("OKane2022")
    side = area_m2 ** 0.5
    upd = {
        "Negative electrode thickness [m]": negative_electrode_thickness_m,
        "Initial concentration in negative electrode [mol.m-3]":
            host_fraction * pv["Maximum concentration in negative electrode [mol.m-3]"],
        "Initial plated lithium concentration [mol.m-3]": 0.0,
        "Lower voltage cut-off [V]": 0.0, "Upper voltage cut-off [V]": 5.0,
        "Electrode height [m]": side, "Electrode width [m]": side,
    }
    if plating_rate_constant_m_s is not None:
        upd["Lithium plating kinetic rate constant [m.s-1]"] = plating_rate_constant_m_s
    if sodium:
        upd["Lithium metal partial molar volume [m3.mol-1]"] = NA_MOLAR_MASS / NA_DENSITY
    _update(pv, upd)
    return model, pv
