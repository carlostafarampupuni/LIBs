"""
Self-tests for the PyBaMM models, with KNOWN answers.
Run:  python -m battery_analysis.modelling.test_modelling   (or pytest)
The half-cell test runs PyBaMM (about a minute); it is skipped without PyBaMM.
"""
import math

import numpy as np

from battery_analysis.modelling.plating import (
    KINETIC_K_MIN, classify, overpotential_from_rate_constant, rate_constant_from_overpotential)


def test_plating_inversion_round_trip():
    for k in (1e-10, 1e-8, 1e-6):
        eta = overpotential_from_rate_constant(k, 1.0, alpha=0.65)
        k_back = rate_constant_from_overpotential(eta, 1.0, alpha=0.65)
        assert math.isclose(k, k_back, rel_tol=1e-6)


def test_more_overpotential_means_slower_kinetics():
    k_small = rate_constant_from_overpotential(0.10, 1.0, alpha=0.65)
    k_large = rate_constant_from_overpotential(0.01, 1.0, alpha=0.65)
    assert k_small < k_large


def test_huge_overpotential_is_resistive():
    k = rate_constant_from_overpotential(1.0, 1.0, alpha=0.65)
    assert k < KINETIC_K_MIN and classify(k) == "resistive (beyond kinetics)"
    assert classify(float("nan")) == "no data"


def test_halfcell_fit_recovers_known_resistance():
    try:
        import pybamm  # noqa: F401
    except ImportError:
        print("    (PyBaMM not installed: skipped)")
        return
    from battery_analysis.modelling.halfcell import HalfCell, fit_rate_capability, rate_curve

    cell = HalfCell("LFP")
    mass, basis = 0.0032, 170.0
    c = np.array([0.1, 1, 3, 5, 10])
    truth = rate_curve(cell, c * basis * mass / 1000, thickness_factor=0.12, r_series=80.0) / mass
    f = fit_rate_capability(cell, c, truth, mass, basis, fit_diffusivity=False)
    assert f.rmse_mah_g < 2.0, f.rmse_mah_g
    assert 40 < f.r_series_ohm < 160, f.r_series_ohm          # within a factor of 2 of the true 80 Ω


def test_fit_speeds_recovers_known_speeds():
    """Known answer: data made with reaction x4 and diffusion x2 must give those numbers back."""
    from battery_analysis.modelling.electrode import fit_speeds
    c = np.array([0.2, 0.5, 1, 2, 5])

    def fake(reaction, diffusion):
        return 100 * np.exp(-c / (10 * diffusion) - 0.3 * np.sqrt(c) / reaction)
    f = fit_speeds(fake, fake(4, 2))
    assert math.isclose(f["reaction"], 4, rel_tol=0.05) and math.isclose(f["diffusion"], 2, rel_tol=0.05), f


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok ", name)
