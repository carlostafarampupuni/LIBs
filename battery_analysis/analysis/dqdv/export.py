"""dQ/dV to one Excel file for a collaborator: Read me, Peaks, and one sheet of curves per sample."""
from __future__ import annotations

from openpyxl import Workbook
from openpyxl.styles import Font

from battery_analysis.analysis.cycling_common.wonatech_wrd import find_wrd_cells
from .importer import smoothing_for


def export_dqdv_to_excel(config, dqdv_cfg, repo, project_id: int, filename=None, batch_name=None):
    bold, anode = Font(name="Arial", bold=True), dqdv_cfg.electrode_type == "anode"
    words = {"charge": "lithiation", "discharge": "delithiation"} if anode else {"charge": "charge", "discharge": "discharge"}
    data_dir = config.resolve(config.paths.data_root) / dqdv_cfg.data_subfolder
    wrd = {c["path"].name: c for c in find_wrd_cells(data_dir, dqdv_cfg.wrd_files)} if dqdv_cfg.wrd_files else {}

    book = Workbook()
    info, peaks = book.active, book.create_sheet("Peaks")
    info.title = "Read me"
    if wrd:
        for line in (
            ["How it was calculated"],
            ["dQ/dV = capacity passed between two voltages / the voltage difference."],
            ["Only the constant-current part is used. The voltage hold is left out, because dV = 0 there."],
            [f"Voltage grid: {dqdv_cfg.voltage_step_mV:g} mV. Smoothing: " + ", ".join(
                f"{smoothing_for(dqdv_cfg, m):g} mV ({words[m]})" for m in dqdv_cfg.modes) + "."],
            ["Smoothing lowers a sharp peak. Compare heights only between curves with the same smoothing."],
            ["Negative = voltage falling" + (" (lithiation)" if anode else "") + ". Positive = voltage rising" + (" (delithiation)." if anode else ".")],
            [], ["Cell", "Raw file", "Mass used (mg)", "Mass comes from"]):
            info.append(line)
        for name, c in wrd.items():
            info.append([c["sample"], name, round(c["mass"] * 1e3, 4),
                         "typed into the cycler, please check" if c["mass_from_file"] else "active_mass_g in dqdv.yaml"])
        info.append([])
        info.append(["If the real active mass is different: new dQ/dV = this dQ/dV x (mass used / real mass). Voltages do not change."])
        info["A1"].font = bold
        for cell in info[8]:
            cell.font = bold
        info.column_dimensions["A"].width = 16
        info.column_dimensions["B"].width = 36
        info.column_dimensions["C"].width = info.column_dimensions["D"].width = 34

    peaks.append(["Cell", "Cycle", "Step", "Current (mA)", "Peak voltage (V)", "Peak height (mAh/g/V)"])
    for cell in peaks[1]:
        cell.font = bold
    for letter in "ABCDEF":
        peaks.column_dimensions[letter].width = 60 if letter == "E" else 22
    for _, row in repo.list_dqdv_experiments(project_id, batch_name=batch_name).iterrows():
        eid, sheet = int(row["experiment_id"]), book.create_sheet(str(row["sample"])[:31])
        source, col = wrd.get(row["source_folder"]), 1
        for _, cm in repo.list_dqdv_cycles(eid).iterrows():
            cycle, mode = int(cm["cycle_number"]), cm["mode"]
            current = source["wrd"].cc_profile(cycle, mode, 1.0, dqdv_cfg.electrode_type)[2] if source else None
            for _, p in repo.load_dqdv_peaks(eid, cycle, mode).iterrows():
                peaks.append([row["sample"], cycle, words[mode], round(current, 3) if current else None,
                              round(p["voltage"], 3), round(p["intensity"])])
            if repo.load_dqdv_peaks(eid, cycle, mode).empty:
                peaks.append([row["sample"], cycle, words[mode], round(current, 3) if current else None,
                              "no separate peak: still rising at the voltage limit", None])
            curve = repo.load_dqdv_curve(eid, cycle, mode)
            # three header rows: long name, unit, comment (paste straight into Origin)
            for k, head in enumerate((("Voltage", "V", f"Cycle {cycle} {words[mode]}"),
                                      ("dQ/dV", "mAh/g/V", f"Cycle {cycle} {words[mode]}"))):
                for r, text in enumerate(head, 1):
                    sheet.cell(r, col + k, text).font = bold
                sheet.column_dimensions[sheet.cell(1, col + k).column_letter].width = 21
            for r, (v, d) in enumerate(zip(curve["voltage"], curve["dqdv"]), 4):
                sheet.cell(r, col, round(float(v), 4))
                sheet.cell(r, col + 1, round(float(d), 2))
            col += 2
        done = {(int(r["cycle_number"]), r["mode"]) for _, r in repo.list_dqdv_cycles(eid).iterrows()}
        for cycle in dqdv_cfg.cycles if source else []:
            for mode in dqdv_cfg.modes:
                v, _, current = source["wrd"].cc_profile(cycle, mode, 1.0, dqdv_cfg.electrode_type)
                if v is not None and (cycle, mode) not in done:
                    peaks.append([row["sample"], cycle, words[mode], round(current, 3),
                                  f"no curve: voltage limit reached after {len(v)} points, the rest is the hold", None])
        sheet.freeze_panes = "A4"
    out = config.resolve(config.paths.exports_root)
    out.mkdir(parents=True, exist_ok=True)
    path = out / (filename or f"dQdV_{batch_name or 'export'}.xlsx")
    book.save(path)
    print(f"✅  {path}")
    return path
