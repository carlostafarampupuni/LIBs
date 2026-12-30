"""
A cut-open sphere coloured by what is inside it, the way COMSOL draws a particle.
Only numpy: every pixel looks along its line of sight for the first solid point.
The model is spherical, so the colour depends on the distance from the centre alone.
"""
from __future__ import annotations

import numpy as np


# Same colours in every schematic (also used in Blender)
SILICON, LITHIUM = "#A3A9B2", "#7B2FBE"


def filling_colours(name="lithium"):
    """Colour scale for filling: 'lithium' (grey silicon to purple) or any matplotlib name, e.g. 'turbo'."""
    from matplotlib import colormaps
    from matplotlib.colors import LinearSegmentedColormap
    return LinearSegmentedColormap.from_list("lithium", [SILICON, LITHIUM]) if name == "lithium" else colormaps[name]


def cut_sphere(radius, value, cmap, vmin=0.0, vmax=100.0, pixels=420, smooth=3) -> np.ndarray:
    """
    RGBA picture of a unit sphere with one eighth cut away.
    radius (0 centre to 1 surface) and value: the profile; cmap: a matplotlib colormap.
    """
    n = pixels * smooth
    view = np.array([1.0, 0.72, 0.62])
    view /= np.linalg.norm(view)                                  # from the sphere towards the eye
    right = np.cross([0, 0, 1.0], view)
    right /= np.linalg.norm(right)
    up = np.cross(view, right)
    a, b = np.meshgrid(np.linspace(-1.02, 1.02, n), np.linspace(1.02, -1.02, n))
    rho2 = a ** 2 + b ** 2
    inside = rho2 < 1
    front = np.sqrt(np.clip(1 - rho2, 0, None))
    base = a[..., None] * right + b[..., None] * up
    p = base + front[..., None] * view                            # first touch of the full sphere
    normal = p.copy()
    cut = inside & (p > 0).all(axis=-1)                           # that point is in the removed eighth
    depth = np.full((n, n), -np.inf)
    for axis in range(3):                                         # look on to the three cut faces
        t = -base[..., axis] / view[axis]
        q = base + t[..., None] * view
        others = [k for k in range(3) if k != axis]
        hit = cut & (q[..., others] >= -1e-9).all(axis=-1) & ((q ** 2).sum(axis=-1) <= 1) & (t > depth) & (t <= front)
        depth[hit], p[hit] = t[hit], q[hit]
        normal[hit] = np.eye(3)[axis]
    r = np.where(cut, np.sqrt((p ** 2).sum(axis=-1)), 1.0)
    colour = cmap((np.interp(r, radius, value) - vmin) / (vmax - vmin))[..., :3]
    light = np.array([0.55, 0.25, 0.80])
    light /= np.linalg.norm(light)
    shade = np.where(cut, 0.93 + 0.07 * (normal @ light), 0.62 + 0.38 * np.clip(normal @ light, 0, 1))
    out = np.dstack([np.clip(colour * shade[..., None], 0, 1), inside.astype(float)])
    out[..., :3] *= out[..., 3:]                                  # average with the edge weighted by coverage
    out = out.reshape(pixels, smooth, pixels, smooth, 4).mean(axis=(1, 3))
    out[..., :3] /= np.maximum(out[..., 3:], 1e-9)
    return np.clip(out, 0, 1)
