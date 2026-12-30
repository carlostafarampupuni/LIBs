"""dqdv_even_voltage: area = capacity, right sign, peak in the right place, also with voltage jitter."""
import numpy as np

from battery_analysis.analysis.dqdv.analyzer import find_peaks
from battery_analysis.analysis.dqdv.fitting import dqdv_even_voltage


def _curve(falling=False):
    v = np.linspace(0.05, 1.0, 900)
    q = 900 / (1 + np.exp(-(v - 0.45) / 0.02)) + 100 * v            # a step of 900 mAh/g at 0.45 V
    v = v + np.random.default_rng(0).normal(0, 2e-4, len(v))        # the cycler's jitter
    return (v[::-1], q[-1] - q[::-1]) if falling else (v, q)


def test_area_is_the_capacity():
    v, q = _curve()
    x, y = dqdv_even_voltage(v, q)
    area = float(np.sum((y[1:] + y[:-1]) / 2 * np.diff(x)))
    assert abs(area - (q[-1] - q[0])) < 0.01 * q[-1]


def test_sign_and_peak_position():
    for falling, mode in ((False, "discharge"), (True, "charge")):   # anode: charge = lithiation
        x, y = dqdv_even_voltage(*_curve(falling))
        assert (y.max() > 0) != falling
        peaks = find_peaks(x, y, mode, electrode_type="anode")
        assert abs(max(peaks, key=lambda p: p.intensity).voltage - 0.45) < 0.005


def test_too_few_points():
    assert dqdv_even_voltage([0.34, 0.17, 0.07, 0.01], [0, 1, 2, 3]) == (None, None)
