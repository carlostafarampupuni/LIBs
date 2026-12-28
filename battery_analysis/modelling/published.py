"""
A published silicon | NCA full cell rebuilt in PyBaMM, to check the method.

Durdel et al., Batteries 9 (2023) 558 (CC BY 4.0): values from Table A2 and Fig. 1.
The measured curves were recovered from the line drawings of Figs. 4-6
(Data/Durdel_2023). Their rate constants were fitted by the authors at 1C.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

F, CN, CP, AREA = 96485.33, 322067, 46400, 1e-4
ONE_C = 36.1 * AREA                                   # A, from 3.61 mAh/cm2


class Durdel2023:
    def __init__(self, folder: Path):
        self.folder = Path(folder)
        self.ocp = pd.read_csv(self.folder / "durdel_ocp.csv")
        self.rate = pd.read_csv(self.folder / "durdel_measured_rate.csv")
        self.voltage = pd.read_csv(self.folder / "durdel_measured_voltage.csv")

    def _curve(self, name):
        import pybamm
        d = self.ocp[self.ocp.curve == name]
        return lambda s: pybamm.Interpolant(d.stoichiometry.values, d.V.values, s, name=name,
                                            interpolator="linear", extrapolate=True)

    def parameters(self, charging: bool, separator_um=520):
        import pybamm

        def d_e(c_e, T):
            c = c_e / 1000
            return 1e-4 * 10 ** (-4.43 - 54 / (T - (229 + 5 * c)) - 0.22 * c)

        def kappa(c_e, T):
            c = c_e / 1000
            return 0.05358 * c * (-10.5 + 0.668 * c + 0.494 * c**2 + 0.0740 * T - 0.0178 * c * T - 8.86e-4 * c**2 * T
                                  - 6.96e-5 * T**2 + 2.8e-5 * c * T**2) ** 2

        def tdf(c_e, T):
            c = c_e / 1000
            return (0.601 - 0.24 * pybamm.sqrt(c) + 0.982 * (1 - 0.0052 * (T - 293.15)) * c**1.5) / (1 - 0.38)

        def j0(k):
            return lambda c_e, c_s, c_max, T: F * k * pybamm.sqrt(c_e) * pybamm.sqrt(c_s) * pybamm.sqrt(c_max - c_s)

        def brug(macmullin, eps):
            return np.log(macmullin) / (-np.log(eps))
        xn, xp = (0.0396, 0.7954) if charging else (0.3068, 0.1396)          # starting filling
        p = pybamm.ParameterValues("Chen2020")                               # only fills entries the paper does not use
        p.update({
            "Negative electrode thickness [m]": 46e-6, "Separator thickness [m]": separator_um * 1e-6,
            "Positive electrode thickness [m]": 68e-6,
            "Negative particle radius [m]": 2.25e-6, "Positive particle radius [m]": 3.0755e-6,
            "Negative electrode active material volume fraction": 0.32,
            "Positive electrode active material volume fraction": 0.61,
            "Negative electrode porosity": 0.50, "Separator porosity": 0.55, "Positive electrode porosity": 0.32,
            "Negative electrode Bruggeman coefficient (electrolyte)": brug(5.385, 0.50),
            "Separator Bruggeman coefficient (electrolyte)": brug(1.29, 0.55),
            "Positive electrode Bruggeman coefficient (electrolyte)": brug(7.333, 0.32),
            "Negative electrode Bruggeman coefficient (electrode)": 0,
            "Positive electrode Bruggeman coefficient (electrode)": 0,
            "Maximum concentration in negative electrode [mol.m-3]": CN,
            "Maximum concentration in positive electrode [mol.m-3]": CP,
            "Initial concentration in negative electrode [mol.m-3]": xn * CN,
            "Initial concentration in positive electrode [mol.m-3]": xp * CP,
            "Negative particle diffusivity [m2.s-1]": 2e-15, "Positive particle diffusivity [m2.s-1]": 1e-14,
            "Negative electrode conductivity [S.m-1]": 33 / 5.385, "Positive electrode conductivity [S.m-1]": 1 / 7.333,
            "Negative electrode exchange-current density [A.m-2]": j0(5.78e-12),
            "Positive electrode exchange-current density [A.m-2]": j0(1.64e-10),
            "Negative electrode OCP [V]": self._curve("si_lith" if charging else "si_delith"),
            "Positive electrode OCP [V]": self._curve("nca_charge" if charging else "nca_discharge"),
            "Negative electrode OCP entropic change [V.K-1]": 0, "Positive electrode OCP entropic change [V.K-1]": 0,
            "Electrolyte diffusivity [m2.s-1]": d_e, "Electrolyte conductivity [S.m-1]": kappa,
            "Thermodynamic factor": tdf, "Cation transference number": 0.38,
            "Initial concentration in electrolyte [mol.m-3]": 1000.0,
            "Electrode height [m]": 0.01, "Electrode width [m]": 0.01,
            "Ambient temperature [K]": 298.15, "Initial temperature [K]": 298.15,
            "Lower voltage cut-off [V]": 2.0, "Upper voltage cut-off [V]": 5.0,
            "Nominal cell capacity [A.h]": ONE_C,
        })
        return p

    def run(self, rate: float, charging=True, separator_um=520):
        """Capacity (A.h) and voltage of one constant-current run, stopping at 4.2 V (charge) or 2.8 V."""
        import pybamm
        pybamm.set_logging_level("ERROR")
        p = self.parameters(charging, separator_um)
        p.update({"Current function [A]": (-rate if charging else rate) * ONE_C})
        m = pybamm.lithium_ion.DFN()
        v = m.variables["Voltage [V]"]
        m.events.append(pybamm.Event("stop", 4.2 - v if charging else v - 2.8))
        sol = pybamm.Simulation(m, parameter_values=p,
                                var_pts={"x_n": 20, "x_s": 30, "x_p": 20, "r_n": 30, "r_p": 20}).solve([0, 1.3 * 3600 / rate])
        return np.abs(sol["Discharge capacity [A.h]"].entries), sol["Voltage [V]"].entries
