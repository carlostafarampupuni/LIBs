"""Known answers for the element lookup and the overlap check."""
import numpy as np

from battery_analysis.analysis.xps.library import core_levels, lines_near, overlaps, shared_signal


def test_main_lines_are_where_they_should_be():
    t = core_levels().set_index(["element", "line"])["be_ev"]
    for key, be in {("C", "1s"): 284.2, ("O", "1s"): 543.1, ("P", "2s"): 189.0, ("P", "2p3/2"): 135.0, ("B", "1s"): 188.0}.items():
        assert abs(t[key] - be) < 0.2


def test_phosphorus_is_found_under_boron():
    assert {"B", "P"} <= set(lines_near(190.5)["element"])
    assert set(overlaps("B1s", ["C", "O", "F", "P", "S", "B"])["element"]) == {"P"}
    assert overlaps("F1s", ["C", "O", "F", "P", "S"]).empty


def test_constant_ratio_means_the_same_element():
    p = np.array([5584.0, 9610.0, 3210.0, 4680.0, 4870.0])
    assert shared_signal(0.7 * p, p)[2]
    assert not shared_signal([100, 5000, 40, 3000, 900], p)[2]
