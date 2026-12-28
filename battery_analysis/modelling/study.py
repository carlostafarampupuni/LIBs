"""
Everything notebooks/pybamm.ipynb runs. Settings: notebooks/pybamm.yaml.

    project = Project("..")
    m = project.pybamm()          # reads pybamm.yaml
    m.rate()                      # one question: simulate, draw, save, print the answer

Each question returns its table, saves <figures>/PyBaMM/<name>.svg and
<exports>/PyBaMM/<name>.csv, and prints one sentence computed from the numbers.
Fonts, sizes and line widths come from plotting/style.py, like every other figure.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from battery_analysis.modelling.electrode import RG, T_REF, F, Electrode, fit_speeds


class PybammStudy:
    def __init__(self, project, filename: str = "pybamm.yaml"):
        import yaml
        path = project.yaml_dir / filename
        if not path.exists():
            raise FileNotFoundError(f"No {filename} in {project.yaml_dir}")
        self.cfg = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        self.project, c = project, project.config
        self.data_root = c.resolve(c.paths.data_root)
        self.figures = c.resolve(c.paths.figures_root) / "PyBaMM"
        self.exports = c.resolve(c.paths.exports_root) / "PyBaMM"
        self.name = self.cfg.get("name", "Electrode")
        self.electrode = Electrode(self.cfg["electrode"], self.data_root)
        self.rates = [float(r) for r in self.cfg["c_rates"]]
        self.at = float(self.cfg.get("fast_rate", 2))
        self.findings: dict[str, str] = {}

    # ── drawing and saving, the same for every question ─────────────
    def _colours(self):
        from battery_analysis.discovery import DEFAULT_PALETTE
        return self.cfg.get("colours") or DEFAULT_PALETTE

    def _plot(self, name):
        return (self.cfg.get("plots") or {}).get(name) or {}

    def _axes(self, name, figsize="medium"):
        import matplotlib.pyplot as plt
        from battery_analysis.plotting.style import apply_style, fig_sizes
        apply_style()
        size = self._plot(name).get("figsize", figsize)
        fig, ax = plt.subplots(figsize=fig_sizes[size] if isinstance(size, str) else tuple(size))
        fig.patch.set_alpha(0)
        return fig, ax

    def _finish(self, name, fig, ax, table, finding, *, xlabel, ylabel, xlim=None, ylim=None, xtick_step=None,
                ytick_step=None, rates=False, xticks=None, legend="best", index=True):
        from battery_analysis.plotting.style import SAVE_DPI, finish_figure, format_axes, legend_style
        p = self._plot(name)
        lim = lambda k, d: tuple(p[k]) if p.get(k) else d
        xlim, ylim = lim("xlim", xlim), lim("ylim", ylim)
        ticks = {}
        if rates:
            ax.set_xscale("log")
            ticks = {"xticks": self.rates}
        format_axes(ax, xlim, ylim, xtick_step=p.get("xtick_step", xtick_step),
                    ytick_step=p.get("ytick_step", ytick_step), **ticks)
        if rates:
            ax.set_xticks(self.rates, [f"{r:g}" for r in self.rates])
            ax.minorticks_off()
        if xticks:
            ax.set_xticks(range(len(xticks)), xticks, fontsize=legend_style["fontsize"])
        ax.set_xlabel(xlabel), ax.set_ylabel(ylabel)
        if legend and ax.get_legend_handles_labels()[0]:
            ax.legend(loc=p.get("legend_loc", legend), **legend_style)
        fig.tight_layout()
        self.figures.mkdir(parents=True, exist_ok=True)
        self.exports.mkdir(parents=True, exist_ok=True)
        fig.savefig(self.figures / f"{name}.svg", dpi=SAVE_DPI, bbox_inches="tight", transparent=True)
        table.to_csv(self.exports / f"{name}.csv", index=index)
        finish_figure(fig)
        self.findings[name] = finding
        print(finding)
        return table

    def _lines(self, name, table, finding, *, markers=True, **kw):
        from battery_analysis.plotting.style import PROFILE_LINE
        fig, ax = self._axes(name)
        for c, col in zip(self._colours(), table.columns):
            ax.plot(table.index, table[col], "o-" if markers else "-", ms=4, color=c, label=str(col), clip_on=False, **PROFILE_LINE)
        return self._finish(name, fig, ax, table, finding, **kw)

    _PCT = dict(ylim=(0, 100), ytick_step=25)

    # ── 0. what goes in ─────────────────────────────────────────────
    def inputs(self) -> pd.DataFrame:
        """The electrode the model builds, and a sanity check of the reaction speed."""
        e = self.electrode
        load, thick, active, pores = e.geometry()
        j0 = e.exchange_current()
        rows = {"Capacity (mAh/g)": e.capacity, "Loading (mg/cm2)": load, "Thickness (um)": thick * 1e6,
                "Active volume (%)": active * 100, "Pores (%)": pores * 100,
                "Current at 1C (mA/cm2)": e.capacity * load / 1000, "Exchange current (A/m2)": j0}
        ref = self.cfg.get("reaction_check_ohm_cm2")
        if ref:
            rows["Exchange current, published check (A/m2)"] = RG * T_REF / F / float(ref) * 1e4
        t = pd.DataFrame({self.name: rows}).round(2)
        self.exports.mkdir(parents=True, exist_ok=True)
        t.to_csv(self.exports / "inputs.csv")
        return t

    # ── 1. does the method work? ────────────────────────────────────
    def published_cell(self) -> pd.DataFrame:
        """Rebuild a published cell and compare with its measured rate test."""
        from battery_analysis.modelling.published import Durdel2023
        from battery_analysis.plotting.style import PROFILE_LINE, SCATTER
        s = self.cfg["published_cell"]
        cell = Durdel2023(self.data_root / s["folder"])
        m = cell.rate[cell.rate.C_rate <= float(s.get("max_c_rate", 5)) + 1e-9]
        full = cell.run(float(m.C_rate.iloc[0]))[0].max()
        out = pd.DataFrame({"measured": m.meas_chg.to_numpy() * 100}, index=m.C_rate.round(2))
        out.index.name = "C-rate"
        for um in s.get("separators_um", [520]):
            out[f"model, {um} um separator"] = [cell.run(float(r), separator_um=um)[0].max() / full * 100 for r in m.C_rate]
        fig, ax = self._axes("published_cell")
        colours = self._colours()
        for i, col in enumerate(out.columns[1:]):
            ax.plot(out.index, out[col], color=colours[1 + i], label=col[0].upper() + col[1:].replace(" um", " \u00b5m"), **PROFILE_LINE)
        ax.scatter(out.index, out["measured"], s=SCATTER["marker_size"], color="black", zorder=5, clip_on=False, label="Measured")
        ax.set_xscale("log")
        first = out.columns[1]
        gap = (out[first] - out["measured"]).abs()
        finding = f"The model follows the published charge test within {gap.max():.0f} points of capacity up to {out.index.max():g}C."
        ax.set_xticks([0.1, 1, 5], ["0.1", "1", "5"])
        ax.minorticks_off()
        return self._finish("published_cell", fig, ax, out.round(1), finding, xlabel="C-rate", ylabel="Charge capacity (%)",
                            legend="lower left", **self._PCT)

    # ── 2. your data ────────────────────────────────────────────────
    def measured_rate(self) -> pd.DataFrame:
        """One capacity per C-rate (mean, and lowest/highest), from a CSV in Data or from the LIBs database."""
        s = self.cfg["data"]["rate"]
        if s.get("batch"):
            repo, pid = self.project.repo, self.project.project_id
            ex = repo.list_rate_experiments(pid, batch_name=s["batch"])
            if s.get("sample"):
                ex = ex[ex["sample"] == s["sample"]]
            if ex.empty:
                raise ValueError(f"No rate data for batch {s['batch']!r} in the database: import it with rate.ipynb first.")
            col, plan, parts = f"capacity_{s.get('mode', 'discharge')}", s["c_rates_by_cycle"], []
            for i in ex["experiment_id"]:
                d = repo.load_rate_points(int(i))
                d = d[d["rate_cycle_index"].between(0, len(plan) - 1)]
                parts.append(pd.DataFrame({"c": [plan[int(k)] for k in d["rate_cycle_index"]], "q": d[col],
                                           "cycle": d["rate_cycle_index"]}))
            d = pd.concat(parts)
        else:
            d = pd.read_csv(self.data_root / s["file"])
            d = d.rename(columns={s.get("c_rate_column", "c_rate"): "c", s.get("capacity_column", "capacity_mah_g"): "q"})
            d["cycle"] = d["cycle"] if "cycle" in d else range(len(d))
        d = d[~d["cycle"].isin(s.get("skip_cycles") or [])].dropna(subset=["c", "q"])
        if d.empty:
            raise ValueError("The rate data is empty after skip_cycles and c_rates_by_cycle: check data: in pybamm.yaml")
        return d.groupby("c")["q"].agg(["mean", "min", "max"])

    def compare_rate(self, fit: bool = False) -> pd.DataFrame:
        """Your rate test against the model, with the borrowed speeds and (fit=True) with fitted ones."""
        from battery_analysis.plotting.style import PROFILE_LINE, SCATTER
        s, e = self.cfg["data"]["rate"], self.electrode
        meas = self.measured_rate()
        rates, mode, holds = [float(r) for r in meas.index], s.get("mode", "discharge"), s.get("hold", "both")
        slow = s.get("charge_rate")                      # discharge tests: a fixed slow charge, if there was one

        def predict(hold, **speeds):
            if mode == "charge":
                q = [e.filling(r, hold, **speeds) for r in rates]
            elif slow:
                q = [e.discharge_after(float(slow), hold, r, **speeds) for r in rates]
            else:
                q = [e.discharge_after(r, hold, **speeds) for r in rates]
            return np.array(q) / q[0] * 100
        ref = meas["mean"].iloc[0]
        out = pd.DataFrame({"measured": meas["mean"] / ref * 100})
        out.index.name = "C-rate"
        fits = {}
        for hold in ([False, True] if holds == "both" else [bool(holds)]):
            tag = "with hold" if hold else "no hold"
            out[f"model, {tag}"] = predict(hold)
            if fit:
                fits[tag] = fit_speeds(lambda **k: predict(hold, **k), out["measured"])
                out[f"fitted, {tag}"] = predict(hold, reaction=fits[tag]["reaction"], diffusion=fits[tag]["diffusion"])
        fig, ax = self._axes("compare_rate")
        colours, tags = self._colours(), []
        for col in out.columns[1:]:
            kind, tag = col.split(", ")
            tags += [tag] if tag not in tags else []
            ax.plot(out.index, out[col], "--" if kind == "fitted" else "-", color=colours[1 + tags.index(tag)],
                    label=col.capitalize(), **PROFILE_LINE)
        ax.errorbar(out.index, out["measured"], yerr=[(meas["mean"] - meas["min"]) / ref * 100, (meas["max"] - meas["mean"]) / ref * 100],
                    fmt="o", ms=SCATTER["marker_size"] ** 0.5, color="black", lw=0.8, capsize=2, label="Measured", zorder=5, clip_on=False)
        ax.set_xscale("log")
        ax.set_xticks(rates, [f"{r:g}" for r in rates])
        ax.minorticks_off()
        said = []
        for tag in tags:
            miss = float(np.sqrt(((out[f"model, {tag}"] - out["measured"]) ** 2).mean()))
            text = f"{tag}: the borrowed speeds miss by {miss:.0f} points"
            if fit:
                f = fits[tag]
                text += (f"; best fit is reaction x{f['reaction']:.2g}, diffusion x{f['diffusion']:.2g} (miss {f['rmse']:.0f}), "
                         f"trade-off {f['correlation']:+.2f}")
                if f["at_limit"]:
                    text += f", {f['at_limit']} ran to the edge of the search, so read it as 'at least' or 'at most'"
            said.append(text)
        finding = "Model against data. " + ". ".join(said) + "."
        if fit:
            finding += " A trade-off near -1 means this test alone cannot separate the two speeds."
            self.exports.mkdir(parents=True, exist_ok=True)
            pd.DataFrame(fits).T.to_csv(self.exports / "compare_rate_fit.csv")
        return self._finish("compare_rate", fig, ax, out.round(1), finding, xlabel="C-rate",
                            ylabel=f"{mode.capitalize()} capacity (%)", legend="lower left", **self._PCT)

    def compare_impedance(self) -> pd.DataFrame:
        """Your EIS spectrum (ohm cm2) on top of the model's."""
        from battery_analysis.plotting.style import EIS_LINE, EIS_SCATTER
        s = (self.cfg.get("data") or {}).get("eis")
        if not s:
            print("No EIS data yet. Add data: eis: in pybamm.yaml (a CSV, or a batch from the LIBs database).")
            return pd.DataFrame()
        if s.get("batch"):
            repo, pid = self.project.repo, self.project.project_id
            lst = repo.list_eis_measurements(pid, sheet_name=s.get("sheet"), batch_name=s["batch"])
            if s.get("sample"):
                lst = lst[lst["sample"] == s["sample"]]
            if lst.empty:
                raise ValueError(f"No EIS data for batch {s['batch']!r}: import it with eis.ipynb first.")
            d = repo.load_eis_spectrum(int(lst["measurement_id"].iloc[0]))
        else:
            d = pd.read_csv(self.data_root / s["file"])
        z = (d["z_real"].to_numpy() - 1j * d["z_imag"].abs().to_numpy()) * float(s["area_cm2"])
        _, zm = self.electrode.impedance(float(s.get("filled", 0.5)), d["freq"].to_numpy())
        out = pd.DataFrame({"freq_hz": d["freq"], "measured_re": z.real, "measured_im": z.imag, "model_re": zm.real, "model_im": zm.imag})
        fig, ax = self._axes("compare_impedance", figsize="small")
        ax.scatter(z.real, -z.imag, s=EIS_SCATTER["marker_size"], color="black", alpha=EIS_SCATTER["alpha"], edgecolors="none", label="Measured")
        ax.plot(zm.real, -zm.imag, color=self._colours()[1], label="Model", **EIS_LINE)
        top = float(np.ceil(max(z.real.max(), zm.real.max()) / 50) * 50)
        ax.set_aspect("equal")
        w = lambda x: x.real.max() - x.real.min()
        finding = f"The measured curve spans {w(z):.0f} ohm cm2 and the model {w(zm):.0f}. The model has no SEI or contact resistance."
        return self._finish("compare_impedance", fig, ax, out, finding, xlabel="Z' (\u03a9 cm$^2$)", ylabel="-Z'' (\u03a9 cm$^2$)",
                            xlim=(0, top), ylim=(0, top), legend="upper left", index=False)

    # ── 3. the seven questions ──────────────────────────────────────
    def rate(self) -> pd.DataFrame:
        """1. How full does it get at each C-rate, with and without a hold?"""
        e = self.electrode
        t = pd.DataFrame({"No hold": [e.filling(r) for r in self.rates],
                          "With hold": [e.filling(r, hold=True) for r in self.rates]}, index=pd.Index(self.rates, name="C-rate"))
        r = max(self.rates)
        return self._lines("1_rate", t.round(1), f"At {r:g}C it fills to {t.loc[r, 'No hold']:.0f}% without a hold and "
                           f"{t.loc[r, 'With hold']:.0f}% with one.", xlabel="C-rate", ylabel="Filling (%)", rates=True,
                           legend="lower left", **self._PCT)

    def limits(self) -> pd.DataFrame:
        """2. Make one process faster at a time: which one limits charging?"""
        from battery_analysis.plotting.style import BAR
        x = float(self.cfg.get("speed_up", 10))
        cases = {"As built": {}, "Electrolyte": {"electrolyte": x}, "Diffusion": {"diffusion": x}, "Reaction": {"reaction": x}}
        t = pd.DataFrame({"filling_pct": {k: self.electrode.filling(self.at, **v) for k, v in cases.items()}})
        fig, ax = self._axes("2_limits")
        ax.bar(range(4), t["filling_pct"], 0.6, color=list(self._colours())[:4], edgecolor=BAR["edgecolor"], linewidth=0.65)
        labels = ["As built"] + [f"{k}\n{x:g}x" for k in list(cases)[1:]]
        gain = (t["filling_pct"] - t["filling_pct"].iloc[0]).iloc[1:]
        finding = f"At {self.at:g}C the {gain.idxmax().lower()} limits most: {x:g} times faster adds {gain.max():.0f} points."
        out = self._finish("2_limits", fig, ax, t.round(1), finding, xlabel="", ylabel=f"Filling at {self.at:g}C (%)", legend=None, xticks=labels, **self._PCT)
        return out

    def thickness(self) -> pd.DataFrame:
        """3. Thicker electrodes, and how much of the loss belongs to the lithium foil."""
        e, loads = self.electrode, self.cfg["loadings_mg_cm2"]
        cases = {"As built": {}, "Ideal foil": {"foil": 100}, "Ideal foil and electrolyte": {"foil": 100, "electrolyte": 10}}
        t = pd.DataFrame({k: [e.filling(self.at, loading=l, **v) for l in loads] for k, v in cases.items()},
                         index=pd.Index(loads, name="loading_mg_cm2"))
        a, f = t["As built"], t["Ideal foil"]
        finding = (f"From {loads[0]:g} to {loads[-1]:g} mg/cm2 the filling at {self.at:g}C falls {a.iloc[0] - a.iloc[-1]:.0f} points; "
                   f"with an ideal foil it falls {f.iloc[0] - f.iloc[-1]:.0f}.")
        return self._lines("3_thickness", t.round(1), finding, xlabel="Loading (mg cm$^{-2}$)", ylabel=f"Filling at {self.at:g}C (%)",
                           xlim=(0, float(np.floor(max(loads))) + 1), xtick_step=1, legend="upper right", **self._PCT)

    def particle_size(self) -> pd.DataFrame:
        """4. Smaller and larger particles."""
        sizes = self.cfg["particles_um"]
        t = pd.DataFrame({f"{d:g} \u00b5m": [self.electrode.filling(r, particle_um=d) for r in self.rates] for d in sizes},
                         index=pd.Index(self.rates, name="C-rate"))
        near = min(self.rates, key=lambda r: abs(r - self.at))
        finding = f"At {near:g}C: " + ", ".join(f"{c} fills to {t.loc[near, c]:.0f}%" for c in t) + "."
        return self._lines("4_particle_size", t.round(1), finding, xlabel="C-rate", ylabel="Filling (%)", rates=True, legend="lower left", **self._PCT)

    def impedance(self) -> pd.DataFrame:
        """5. Slow one process down: which part of the EIS curve moves?"""
        from battery_analysis.plotting.style import EIS_LINE
        cases = {"As built": {}, "Reaction 3x slower": {"reaction": 1 / 3}, "Diffusion 10x slower": {"diffusion": 0.1},
                 "Electrolyte 3x slower": {"electrolyte": 1 / 3}}
        fig, ax = self._axes("5_impedance", figsize="small")
        rows, wide = [], {}
        for i, (k, v) in enumerate(cases.items()):
            f, z = self.electrode.impedance(float(self.cfg.get("eis_filling", 0.5)), **v)
            ax.plot(z.real, -z.imag, "--" if "Diffusion" in k else "-", color=self._colours()[i], label=k, **EIS_LINE)
            rows.append(pd.DataFrame({"case": k, "freq_hz": f, "z_re_ohm_cm2": z.real, "z_im_ohm_cm2": z.imag}))
            wide[k] = z.real.max() - z.real.min()
        ax.set_aspect("equal")
        most = max(list(wide)[1:], key=lambda k: abs(wide[k] - wide["As built"]))
        finding = f"The curve is {wide['As built']:.0f} ohm cm2 wide. '{most}' changes it most, to {wide[most]:.0f}."
        top = float(np.ceil(max(wide.values()) * 1.1 / 50) * 50)
        self._finish("5_impedance", fig, ax, pd.concat(rows), finding, xlabel="Z' (\u03a9 cm$^2$)", ylabel="-Z'' (\u03a9 cm$^2$)",
                     xlim=(0, top), ylim=(0, top), xtick_step=top / 3, ytick_step=top / 3, legend="upper left", index=False)
        return pd.DataFrame({"width_ohm_cm2": wide}).round(0)

    def temperature(self) -> pd.DataFrame:
        """6. Colder and warmer cells."""
        temps = self.cfg["temperatures_c"]
        t = pd.DataFrame({f"{c:g} \u00b0C": [self.electrode.filling(r, temperature=c) for r in self.rates] for c in temps},
                         index=pd.Index(self.rates, name="C-rate"))
        near = min(self.rates, key=lambda r: abs(r - self.at))
        finding = f"At {near:g}C: " + ", ".join(f"{t.loc[near, c]:.0f}% at {c}" for c in t) + "."
        return self._lines("6_temperature", t.round(1), finding, xlabel="C-rate", ylabel="Filling (%)", rates=True, legend="lower left", **self._PCT)

    def recipes(self) -> pd.DataFrame:
        """7. Different ways to charge, compared over time."""
        from battery_analysis.plotting.style import PROFILE_LINE
        e, rows, curves = self.electrode, {}, []
        minutes = float(self.cfg.get("recipe_minutes", 30))
        fig, ax = self._axes("7_recipes")
        for c, r in zip(self._colours(), self.cfg["recipes"]):
            run = e.charge(e.stepped(r["c_rates"], r.get("stop_v")))
            ax.plot(run.time_min, run.filling, color=c, label=r["name"], **PROFILE_LINE)
            rows[r["name"]] = {f"filled after {minutes:g} min (%)": np.interp(minutes, run.time_min, run.filling),
                               "final (%)": run.filling.max(), "ends at (min)": run.time_min[-1]}
            curves.append(pd.DataFrame({"recipe": r["name"], "time_min": run.time_min, "filling_pct": run.filling}))
        t = pd.DataFrame(rows).T
        best = t.iloc[:, 0].idxmax()
        self._finish("7_recipes", fig, ax, pd.concat(curves), f"After {minutes:g} minutes '{best}' has put in the most: {t.iloc[:, 0].max():.0f}%.",
                     xlabel="Time (min)", ylabel="Filling (%)", xlim=(0, 2 * minutes), xtick_step=minutes / 2, legend="lower right", index=False, **self._PCT)
        return t.round(0)

    def map(self) -> pd.DataFrame:
        """8. Every pair of reaction and diffusion speeds: where could our material be?"""
        from matplotlib.colors import LinearSegmentedColormap
        f = np.logspace(-0.5, 1.5, int(self.cfg.get("map_points", 7)))
        g = np.array([[self.electrode.filling(self.at, reaction=k, diffusion=d) for k in f] for d in f])
        fig, ax = self._axes("8_map", figsize="small")
        im = ax.contourf(f, f, g, levels=np.arange(0, 101, 10), cmap=LinearSegmentedColormap.from_list("li", ["#F2F4F8", self._colours()[2]]))
        cs = ax.contour(f, f, g, levels=[50, 80], colors="black", linewidths=0.6)
        ax.clabel(cs, fmt="%d %%", fontsize=7)
        ax.plot(1, 1, "*", ms=9, color=self._colours()[1], mec="black", mew=0.4)
        ax.set_xscale("log"), ax.set_yscale("log")
        fig.colorbar(im, ax=ax, label=f"Filling at {self.at:g}C (%)", ticks=[0, 25, 50, 75, 100])
        ax.minorticks_off()
        ax.set_xticks([1, 10], ["1", "10"]), ax.set_yticks([1, 10], ["1", "10"])
        t = pd.DataFrame(g.round(1), index=pd.Index(f.round(2), name="diffusion"), columns=f.round(2))
        finding = f"Depending on the two speeds, filling at {self.at:g}C could be {g.min():.0f} to {g.max():.0f}%. The star is the borrowed silicon."
        return self._finish("8_map", fig, ax, t, finding, xlabel="Reaction speed (times)", ylabel="Diffusion speed (times)", legend=None)

    def report(self) -> pd.DataFrame:
        """The sentences printed so far, saved as one table."""
        t = pd.DataFrame({"finding": self.findings})
        self.exports.mkdir(parents=True, exist_ok=True)
        t.to_csv(self.exports / "findings.csv")
        with pd.option_context("display.max_colwidth", None):
            print(f"Figures: {self.figures}\nTables:  {self.exports}")
        return t
