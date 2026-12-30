"""
Which element can a peak be? Core-level binding energies of the elements (Li to Bi), offline.

    lines_near(190.5)                 every core level within 4 eV
    overlaps("B1s", ["C","O","F","P"])   lines of other elements that fall inside a region
    shared_signal(...)                is a region just a second line of another element?

core_levels.csv holds element positions, good to a few eV. It says which ELEMENT, not which
compound: the compounds (LiF, Li2CO3 ...) are the `regions:` of xps.yaml, with their windows.
"""
from __future__ import annotations

import re
from functools import lru_cache
from pathlib import Path
from typing import Iterable, List, Optional, Sequence

import numpy as np
import pandas as pd

_SHIFT = 8.0          # eV: chemistry can move a line up by about this much, rarely down by more than 3


@lru_cache(maxsize=1)
def core_levels() -> pd.DataFrame:
    return pd.read_csv(Path(__file__).with_name("core_levels.csv"), comment="#")


def split_region(region: str):
    """'P2p' -> ('P', '2p')."""
    m = re.match(r"([A-Z][a-z]?)\s*(\d[spdf])", region)
    if not m:
        raise ValueError(f"{region!r} is not an element and a line, e.g. 'P2p'")
    return m.group(1), m.group(2)


def lines_near(be: float, tol: float = 4.0, elements: Optional[Iterable[str]] = None) -> pd.DataFrame:
    """Every core level within `tol` eV of `be`, nearest first. main=True: the element's usual line."""
    t = core_levels()
    t = t[(t["be_ev"] - be).abs() <= tol]
    if elements is not None:
        t = t[t["element"].isin(list(elements))]
    t = t.assign(difference_ev=(be - t["be_ev"]).round(1), main=t["main"].astype(bool))
    return t.sort_values("difference_ev", key=abs).drop(columns="z").reset_index(drop=True)


def overlaps(region: str, elements: Sequence[str], fit_range=None) -> pd.DataFrame:
    """Lines of the OTHER `elements` in the sample that fall inside this region."""
    own, line = split_region(region)
    t = core_levels()
    if fit_range is None:
        be = float(t[(t["element"] == own) & t["line"].str.startswith(line)]["be_ev"].min())
        fit_range = (be - 3, be + _SHIFT)
    lo, hi = min(fit_range), max(fit_range)
    t = t[t["element"].isin(set(elements) - {own}) & (t["be_ev"] >= lo - _SHIFT / 2) & (t["be_ev"] <= hi)]
    return t.drop(columns="z").reset_index(drop=True)


def shared_signal(area: Sequence[float], other_area: Sequence[float], tolerance: float = 0.15) -> tuple:
    """
    Areas of one region and of another element's line, one value per sample. A second line of the same
    element keeps a constant area ratio in every sample. Returns (ratio, spread, constant?).
    """
    a, b = np.asarray(area, float), np.asarray(other_area, float)
    ok = np.isfinite(a) & np.isfinite(b) & (b > 0)
    if ok.sum() < 3:
        return float("nan"), float("nan"), False
    ratio = a[ok] / b[ok]
    spread = float(ratio.std(ddof=1) / ratio.mean())
    return float(ratio.mean()), spread, spread <= tolerance


def warnings_for(outcomes) -> List[str]:
    """Plain-language overlap warnings for a set of XPS fits (used by project.fit_xps)."""
    fitted = [o for o in outcomes if o.fitted]
    regions = list(dict.fromkeys(o.region for o in fitted))
    elements = []
    for r in regions:
        try:
            elements.append(split_region(r)[0])
        except ValueError:
            pass
    area = {(o.sample, o.region): o.total_area for o in fitted}
    out = []
    for region in regions:
        try:
            own, _ = split_region(region)
            hits = overlaps(region, elements)
        except ValueError:
            continue
        for element, rows in hits.groupby("element"):
            other = next((r for r in regions if split_region(r)[0] == element), None)
            if other is None:
                continue
            text = f"{region}: {element} {rows.iloc[0]['line']} falls here too (about {rows.iloc[0]['be_ev']:.0f} eV)."
            samples = [o.sample for o in fitted if o.region == region and (o.sample, other) in area]
            ratio, spread, constant = shared_signal([area[s, region] for s in samples], [area[s, other] for s in samples])
            if constant:
                text += (f" Its area is {ratio:.2f} times {other} in every sample (spread {spread * 100:.0f} %), "
                         f"so it may be {element}, not {own}. Check before naming it {own}.")
            out.append(text)
    return out
