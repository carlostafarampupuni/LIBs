"""
Which step limits fast charging of an alloy anode? A PyBaMM DFN half cell
(studied electrode against an ideal Li counter electrode), lithiated at constant
current. Every number comes from the `anode_limits` section of model.yaml.

NOT fitted to data: the silicon voltage curve and exchange-current density are
published values (Chen2020_composite), and swelling and the inactive matrix of a
Si alloy are not modelled.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

F = 96485.0
STEPS = {  # step -> parameters made faster together
    "Faster travel": ["Electrolyte diffusivity [m2.s-1]", "Electrolyte conductivity [S.m-1]"],
    "Faster crossing": ["Positive electrode exchange-current density [A.m-2]"],
    "Faster spreading": ["Positive particle diffusivity [m2.s-1]"],
}
CHANGES = {  # keys allowed under `cases:` in model.yaml
    "diffusivity": "Positive particle diffusivity [m2.s-1]",
    "reaction": "Positive electrode exchange-current density [A.m-2]",
}


def _times(value, k):
    return (lambda *a: k * value(*a)) if callable(value) else k * value


class AlloyHalfCell:
    def __init__(self, sec: dict):
        import pybamm
        from pybamm.input.parameters.lithium_ion.Chen2020_composite import (
            silicon_ocp_lithiation_Mark2016 as si_ocp,
            silicon_LGM50_electrolyte_exchange_current_density_Chen2020 as si_i0)
        self.pybamm = pybamm
        q = float(sec["capacity_mah_g"])
        rho = float(sec["material_density_g_cm3"])
        self.loading = float(sec["loading_mg_cm2"])          # alloy only
        dens = float(sec["electrode_density_g_cm3"])
        wa, wc, wb = (float(x) / 100 for x in sec.get("ratio_active_carbon_binder", [80, 10, 10]))
        thickness = (self.loading / wa) * 1e-3 / dens * 1e-2
        eps = dens * wa / rho
        porosity = 1 - dens * (wa / rho + wc / 1.9 + wb / 1.5)
        if not 0 < porosity < 1:
            raise ValueError(f"porosity {porosity:.2f}: check densities and ratio in model.yaml")
        c_max = q * 3.6 * rho * 1e6 / F
        self.area = np.pi * (float(sec.get("diameter_mm", 14)) / 2000) ** 2
        self.nominal = self.area * thickness * eps * c_max * F / 3600
        self.thickness, self.porosity = thickness, porosity
        self.v_min = float(sec.get("v_min", 0.005))
        self.model = pybamm.lithium_ion.DFN(options={"working electrode": "positive"})
        p = pybamm.ParameterValues("Xu2019")
        li_i0 = p["Exchange-current density for lithium metal electrode [A.m-2]"]
        p.update({
            "Positive electrode thickness [m]": thickness,
            "Positive electrode porosity": porosity,
            "Positive electrode active material volume fraction": eps,
            "Positive particle radius [m]": float(sec["particle_radius_um"]) * 1e-6,
            "Positive particle diffusivity [m2.s-1]": float(sec["diffusivity_m2_s"]),
            "Maximum concentration in positive electrode [mol.m-3]": c_max,
            "Initial concentration in positive electrode [mol.m-3]": 0.01 * c_max,
            "Positive electrode OCP [V]": si_ocp,
            "Positive electrode exchange-current density [A.m-2]": si_i0,
            "Positive electrode conductivity [S.m-1]": float(sec.get("conductivity_S_m", 10.0)),
            "Positive electrode OCP entropic change [V.K-1]": 0.0,
            "Exchange-current density for lithium metal electrode [A.m-2]": _times(li_i0, 1000),
            "Electrode height [m]": self.area ** 0.5, "Electrode width [m]": self.area ** 0.5,
            "Nominal cell capacity [A.h]": self.nominal,
            "Lower voltage cut-off [V]": self.v_min, "Upper voltage cut-off [V]": 2.5,
        })
        self.params = p

    def run(self, rate, changes=()):
        p = self.params.copy()
        for name, k in changes:
            p.update({name: _times(p[name], k)})
        p.update({"Current function [A]": rate * self.nominal})
        return self.pybamm.Simulation(self.model, parameter_values=p).solve([0, 1.3 * 3600 / rate])

    def mah_g(self, ah):
        return ah * 1000 / (self.loading * 1e-3 * self.area * 1e4)

    def capacity(self, sol):
        return float(self.mah_g(sol["Discharge capacity [A.h]"].entries[-1]))


def _rate_label(r):
    return f"C/{1 / r:g}" if r < 0.5 else f"{r:g}C"


def run_anode(sec: dict, paths, log=print):
    """Returns (rate table, limit-test table) and saves two figures."""
    import matplotlib.pyplot as plt
    from battery_analysis.discovery import DEFAULT_PALETTE as PALETTE
    from battery_analysis.plotting.style import (BAR, PROFILE_LINE, apply_style, fig_sizes,
                                                  format_axes, legend_style)
    apply_style()
    name = sec.get("name", "anode")
    safe = "".join(c if c.isalnum() or c in "-_." else "_" for c in str(name))
    cell = AlloyHalfCell(sec)
    log(f"  anode/{name}: {cell.thickness * 1e6:.1f} um, porosity {cell.porosity:.2f}, "
        f"{cell.nominal * 1000:.2f} mAh")
    reference = cell.capacity(cell.run(float(sec.get("reference_rate", 0.05))))
    rates = [float(r) for r in sec.get("c_rates", [0.1, 0.5, 1, 2, 4, 6])]
    curves = {r: cell.run(r) for r in rates}
    table = pd.DataFrame([{"name": name, "c_rate": r, "capacity_mah_g": cell.capacity(s),
                           "percent_of_reference": 100 * cell.capacity(s) / reference}
                          for r, s in curves.items()])
    for _, row in table.iterrows():
        log(f"    {_rate_label(row.c_rate)}: {row.capacity_mah_g:.0f} mAh/g = {row.percent_of_reference:.0f}%")

    test_rate = float(sec.get("test_rate", 2))
    factor = float(sec.get("faster_factor", 10))
    cases = sec.get("cases") or {"Published values": {}}
    rows = []
    for case, mods in cases.items():
        base = [(CHANGES[k], float(v)) for k, v in (mods or {}).items()]
        results = {"As built": cell.capacity(cell.run(test_rate, base))}
        for step, names in STEPS.items():
            results[step] = cell.capacity(cell.run(test_rate, base + [(n, factor) for n in names]))
        for step, q in results.items():
            rows.append({"name": name, "case": case, "step": step, "c_rate": test_rate,
                         "percent_of_reference": 100 * q / reference})
        log(f"    [{test_rate:g}C, {case}] " +
            ", ".join(f"{s}: {100 * q / reference:.0f}%" for s, q in results.items()))
    limits = pd.DataFrame(rows)

    paths.figures.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=fig_sizes["medium"], layout="constrained")
    for i, (r, s) in enumerate(curves.items()):
        ax.plot(cell.mah_g(s["Discharge capacity [A.h]"].entries), s["Voltage [V]"].entries,
                color=PALETTE[i % len(PALETTE)], label=_rate_label(r), **PROFILE_LINE)
    xmax = int(np.ceil(reference / 200.0) * 200)
    format_axes(ax, xlim=(0, xmax), ylim=(0, 0.8), xtick_step=200, ytick_step=0.2)
    ax.set(xlabel="Lithiation capacity (mAh/g)", ylabel="Voltage vs Li (V)")
    ax.legend(ncols=2, loc="upper right", **legend_style)
    fig.savefig(paths.figures / f"{safe}_rate_curves.svg")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=fig_sizes["medium"], layout="constrained")
    x = np.arange(len(cases))
    for i, step in enumerate(["As built", *STEPS]):
        ax.bar(x + (i - 1.5) * 0.2, limits[limits.step == step]["percent_of_reference"].to_numpy(), 0.2,
               color=PALETTE[i], label=step, edgecolor=BAR["edgecolor"], linewidth=0.65)
    format_axes(ax, ylim=(0, 150), ytick_step=50)
    ax.set_xticks(x, [c.replace(", ", "\n") for c in cases])
    ax.set_ylabel(f"Capacity at {test_rate:g}C (% of reference)")
    ax.legend(ncols=2, loc="upper left", **legend_style)
    fig.savefig(paths.figures / f"{safe}_limit_test.svg")
    plt.close(fig)
    return table, limits
