"""
One electrode against lithium metal, simulated with PyBaMM (DFN model).

Everything about the cell comes from notebooks/pybamm.yaml. "Charge" here means
putting lithium INTO the electrode. In a half cell that lowers the voltage, so
PyBaMM itself calls it "discharge"; the translation happens only in this file.

    e = Electrode(settings, data_root)
    e.filling(2)                      # how full (%) after charging at 2C, no hold
    e.filling(2, particle_um=2)       # the same with 2 um particles
    e.charge(e.cc(2, hold=True))      # time, filling, voltage, ...
    e.impedance(filled=0.5)           # frequencies and ohm cm2

Any of these can be changed per call: reaction, diffusion, electrolyte, foil
(multipliers), loading (mg/cm2), density (g/cm3), particle_um, temperature (C).
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

F, RG, T_REF = 96485.33, 8.314, 298.15


@dataclass
class Run:
    """One simulated charge."""
    time_min: np.ndarray
    filling: np.ndarray          # % of full capacity
    voltage: np.ndarray
    salt_min: float              # lowest electrolyte concentration, mol/m3
    radius: np.ndarray           # position in the particle, 0 centre to 1 surface
    particle: np.ndarray         # filling at each position when the charge stops, %


class Electrode:
    def __init__(self, s: dict, data_root: Path):
        self.s, self.data_root = s, Path(data_root)
        self.capacity = float(s["capacity_mah_g"])
        self.c_max = self.capacity * 3.6 * s["material_density_g_cm3"] * 1e6 / F      # mol/m3
        self.v_stop, self.v_full = float(s["v_charge"]), float(s["v_discharge"])
        curves = pd.read_csv(self.data_root / s["voltage_curves"])
        self.curves = {k: g for k, g in curves.groupby("curve")}
        self._cache: dict = {}

    # ── the cell ────────────────────────────────────────────────────
    def geometry(self, loading=None, density=None):
        """loading (mg/cm2), thickness (m), active volume fraction, porosity."""
        s = self.s
        loading, density = loading or s["loading_mg_cm2"], density or s["electrode_density_g_cm3"]
        w = s["active_mass_fraction"]
        active = density * w / s["material_density_g_cm3"]
        pores = 1 - active - density * (1 - w) / s["binder_carbon_density_g_cm3"]
        if pores <= 0.05:
            raise ValueError(f"Electrode density {density} g/cm3 leaves no pores: check the densities in pybamm.yaml")
        return loading, loading / w / density * 1e-5, active, pores

    def ocp(self, curve: str):
        import pybamm
        d = self.curves[curve]
        x, v = d["capacity_mah_g"].to_numpy() / self.capacity, d["voltage_V"].to_numpy()
        if curve == "discharge":                              # starts full, ends empty
            x, v = 1 - x[::-1], v[::-1]
        return lambda sto: pybamm.Interpolant(x, v, sto, name=f"ocp_{curve}", interpolator="linear", extrapolate=True)

    def parameters(self, reaction=1, diffusion=1, electrolyte=1, foil=1, loading=None, density=None,
                   particle_um=None, temperature=25, filled=0.004, curve="charge"):
        import pybamm
        s = self.s
        loading, thickness, active, pores = self.geometry(loading, density)
        p = pybamm.ParameterValues(s.get("electrolyte_set", "Xu2019"))
        d_e, kappa = p["Electrolyte diffusivity [m2.s-1]"], p["Electrolyte conductivity [S.m-1]"]
        j_li = p["Exchange-current density for lithium metal electrode [A.m-2]"]

        def warm(kj_mol):                                     # Arrhenius, 1 at 25 C
            return float(np.exp(-kj_mol * 1e3 / RG * (1 / (temperature + 273.15) - 1 / T_REF)))
        k = float(s["reaction_rate_constant"]) * reaction * warm(s["reaction_activation_kj_mol"])
        fast_e = electrolyte * warm(s["electrolyte_activation_kj_mol"])
        fast_d = diffusion * warm(s.get("diffusion_activation_kj_mol", 0))
        p.update({
            "Positive electrode thickness [m]": thickness,
            "Positive particle radius [m]": (particle_um or s["particle_diameter_um"]) / 2 * 1e-6,
            "Positive electrode active material volume fraction": active,
            "Positive electrode porosity": pores,
            "Separator thickness [m]": s["separator_thickness_um"] * 1e-6,
            "Separator porosity": s["separator_porosity"],
            "Maximum concentration in positive electrode [mol.m-3]": self.c_max,
            "Positive particle diffusivity [m2.s-1]": float(s["diffusivity_m2_s"]) * fast_d,
            "Positive electrode exchange-current density [A.m-2]":
                lambda ce, cs, cm, T: F * k * pybamm.sqrt(ce) * pybamm.sqrt(cs) * pybamm.sqrt(cm - cs),
            "Positive electrode conductivity [S.m-1]": float(s.get("electrode_conductivity_s_m", 10)),
            "Electrolyte diffusivity [m2.s-1]": lambda c, T: fast_e * d_e(c, T_REF),
            "Electrolyte conductivity [S.m-1]": lambda c, T: fast_e * kappa(c, T_REF),
            "Exchange-current density for lithium metal electrode [A.m-2]": lambda ce, cl, T: foil * j_li(ce, cl, T),
            "Electrode height [m]": 0.01, "Electrode width [m]": 0.01,                    # 1 cm2
            "Nominal cell capacity [A.h]": self.capacity * loading * 1e-6,
            "Lower voltage cut-off [V]": self.v_stop - 0.1, "Upper voltage cut-off [V]": self.v_full + 1,
            "Positive electrode OCP [V]": self.ocp(curve),
            "Initial concentration in positive electrode [mol.m-3]": filled * self.c_max,
        })
        return p

    # ── charging recipes ────────────────────────────────────────────
    def cc(self, rate, hold=False, stop=None):
        """Constant current, with or without a voltage hold at the end."""
        stop = self.v_stop if stop is None else stop
        steps = [f"Discharge at {rate}C until {stop} V"]
        return steps + ([f"Hold at {stop} V until {self.s['hold_until']}"] if hold else [])

    def stepped(self, rates, stop=None):
        return [x for r in rates for x in self.cc(r, stop=stop)]

    # ── simulations ─────────────────────────────────────────────────
    def _solve(self, steps, **change):
        import pybamm
        pybamm.set_logging_level("ERROR")
        p = self.parameters(**change)
        model = pybamm.lithium_ion.DFN({"working electrode": "positive"})
        sol = pybamm.Simulation(model, parameter_values=p, experiment=pybamm.Experiment([tuple(steps)])).solve(calc_esoh=False)
        return sol, p

    def charge(self, steps, **change) -> Run:
        key = (tuple(steps), tuple(sorted(change.items())))
        if key not in self._cache:
            sol, p = self._solve(steps, **change)
            q = sol["Discharge capacity [A.h]"].entries / p["Nominal cell capacity [A.h]"] * 100
            c = sol["Positive particle concentration [mol.m-3]"].entries[..., -1].mean(axis=1) / self.c_max * 100
            self._cache[key] = Run(sol["Time [min]"].entries, q, sol["Voltage [V]"].entries,
                                   float(sol["Electrolyte concentration [mol.m-3]"].entries.min()),
                                   np.linspace(0, 1, len(c)), c)
        return self._cache[key]

    def particle_history(self, steps, minutes, **change):
        """
        Inside the particle over time: (radius 0-1, filling % at each radius and time, total filling %).
        If the steps end before the last of `minutes`, the cell rests until then.
        """
        key = ("history", tuple(steps), tuple(minutes), tuple(sorted(change.items())))
        if key not in self._cache:
            end = float(self.charge(steps, **change).time_min[-1])
            wait = max(minutes) - end
            sol, p = self._solve(list(steps) + ([f"Rest for {wait:.3f} minutes"] if wait > 0.05 else []), **change)
            t = sol["Time [min]"].entries
            c = sol["Positive particle concentration [mol.m-3]"].entries.mean(axis=1) / self.c_max * 100
            q = sol["Discharge capacity [A.h]"].entries / p["Nominal cell capacity [A.h]"] * 100
            c = np.array([[np.interp(m, t, row) for m in minutes] for row in c])
            self._cache[key] = (np.linspace(0, 1, len(c)), c, np.interp(minutes, t, q))
        return self._cache[key]

    def filling(self, rate, hold=False, stop=None, **change) -> float:
        """How full (%) the electrode is when a charge at this C-rate stops."""
        return float(self.charge(self.cc(rate, hold, stop), **change).filling.max())

    def discharge_after(self, rate, hold=False, discharge_rate=None, **change) -> float:
        """Discharge capacity (% of full) after charging at `rate`. discharge_rate=None: the same rate."""
        key = ("discharge", rate, hold, discharge_rate, tuple(sorted(change.items())))
        if key not in self._cache:
            start = min(0.004 + self.filling(rate, hold, **change) / 100, 0.996)
            sol, p = self._solve([f"Charge at {discharge_rate or rate}C until {self.v_full} V"], filled=start,
                                 curve="discharge", **change)
            q = sol["Discharge capacity [A.h]"].entries / p["Nominal cell capacity [A.h]"] * 100
            self._cache[key] = float(q.max() - q.min())
        return self._cache[key]

    def impedance(self, filled=0.5, frequencies=None, **change):
        """Frequencies (Hz) and complex impedance (ohm cm2) at one filling (0 to 1)."""
        import pybamm
        pybamm.set_logging_level("ERROR")
        f = np.logspace(5, -2, 60) if frequencies is None else np.asarray(frequencies, float)
        model = pybamm.lithium_ion.DFN({"working electrode": "positive", "surface form": "differential"})
        sol = pybamm.EISSimulation(model, parameter_values=self.parameters(filled=filled, **change)).solve(f)
        return f, np.asarray(sol.impedance)

    def exchange_current(self) -> float:
        """Exchange-current density (A/m2) at half filling and 1 M: compare it with published values."""
        return F * float(self.s["reaction_rate_constant"]) * np.sqrt(1000) * 0.5 * self.c_max


def fit_speeds(predict, measured, bounds=(0.03, 100.0)):
    """
    Find the reaction and diffusion multipliers that best match measured values (%).
    predict(reaction=, diffusion=) must return an array like `measured`.
    Starts from two places, so it does not stop at the borrowed values by accident.
    Returns the multipliers, the misfit (RMSE, points), how strongly the two trade off
    (correlation, -1 to 1) and whether a value ran into the limits of the search.
    """
    from scipy.optimize import least_squares
    measured, lo, hi, shift = np.asarray(measured, float), *np.log(bounds), 10.0

    def residual(x):                              # shifted logs: a relative step of 1% is a 10% change in speed
        try:
            r = predict(reaction=float(np.exp(x[0] - shift)), diffusion=float(np.exp(x[1] - shift))) - measured
        except Exception as err:                  # PyBaMM cannot solve some extreme speeds: step back from them
            if type(err).__name__ != "SolverError":
                raise
            failed.append(x)
            return np.full(len(measured), 100.0)
        return np.nan_to_num(r, nan=100.0)
    best, failed = None, []
    for start in ((1, 1), (10, 10)):
        r = least_squares(residual, np.log(start) + shift, bounds=(lo + shift, hi + shift), diff_step=0.01, max_nfev=10)
        best = r if best is None or r.cost < best.cost else best
    a, b = best.jac.T
    size = np.sqrt((a @ a) * (b @ b))
    k, d = np.exp(best.x - shift)
    edge = [n for n, v in (("reaction", k), ("diffusion", d)) if v < bounds[0] * 1.05 or v > bounds[1] / 1.05]
    return {"reaction": float(k), "diffusion": float(d), "rmse": float(np.sqrt(np.mean(best.fun ** 2))),
            "correlation": float(-(a @ b) / size) if size > 0 else np.nan, "at_limit": ", ".join(edge),
            "unsolved": len(failed)}
