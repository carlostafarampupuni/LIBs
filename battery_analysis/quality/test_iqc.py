"""
Self-tests for incoming inspection, on batches with KNOWN bad cells.
Run:  python -m battery_analysis.quality.test_iqc   (or pytest)
"""
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from battery_analysis.quality import Metric, Spec, inspect, load_spec, write_report
from battery_analysis.quality.iqc import capability, robust_z


def batch(n=50, seed=1):
    rng = np.random.default_rng(seed)
    return pd.DataFrame({
        "cell_id": [f"C{i:03d}" for i in range(1, n + 1)],
        "capacity_ah": rng.normal(5.00, 0.02, n),
        "resistance_mohm": rng.normal(20.0, 0.3, n),
    })


SPEC = Spec(id_column="cell_id", metrics=[
    Metric("capacity_ah", "Capacity", "Ah", nominal=5.0, min=4.85),
    Metric("resistance_mohm", "Resistance", "mΩ", max=25.0),
])


def test_good_batch_passes():
    res = inspect(batch(), SPEC)
    assert res.counts["FAIL"] == 0
    assert res.counts["PASS"] >= 48                    # normal noise: at most a stray suspect


def test_out_of_spec_cell_fails():
    df = batch()
    df.loc[7, "capacity_ah"] = 4.70                    # below the 4.85 Ah datasheet minimum
    res = inspect(df, SPEC)
    row = res.cells.set_index("cell_id").loc["C008"]
    assert row["verdict"] == "FAIL" and "below spec min" in row["reasons"]


def test_in_spec_outlier_is_suspect():
    df = batch()
    df.loc[3, "resistance_mohm"] = 23.5                # inside the 25 mΩ limit, far from the batch
    res = inspect(df, SPEC)
    row = res.cells.set_index("cell_id").loc["C004"]
    assert row["verdict"] == "SUSPECT" and "unusually high" in row["reasons"]


def test_one_bad_cell_cannot_hide_itself():
    v = pd.Series(list(np.random.default_rng(2).normal(1.0, 0.01, 20)) + [100.0])
    plain = (v.iloc[-1] - v.mean()) / v.std()
    assert plain < 4.5                                 # the bad cell inflates the spread of a plain z
    assert robust_z(v).iloc[-1] > 100                  # the robust z is not fooled
    assert robust_z(pd.Series([1.0] * 20 + [100.0])).iloc[-1] > 3.5   # MAD = 0 fallback still flags it


def test_tiny_differences_are_not_flagged():
    df = pd.DataFrame({"cell_id": [f"C{i}" for i in range(10)],
                       "ce": [0.9950] * 9 + [0.9952]})           # 0.02 % apart: noise, not a defect
    assert (inspect(df).cells["verdict"] == "PASS").all()


def test_capability():
    v = pd.Series(np.random.default_rng(0).normal(10, 1, 20000))
    cp, cpk = capability(v, 7, 13)                     # ±3σ wide, centred: Cp = Cpk = 1
    assert abs(cp - 1.0) < 0.03 and abs(cpk - 1.0) < 0.05
    _, cpk_one_sided = capability(v, None, 13)
    assert abs(cpk_one_sided - 1.0) < 0.05


def test_without_spec_checks_every_numeric_column():
    df = batch()
    df.loc[0, "capacity_ah"] = 5.5
    res = inspect(df)
    assert set(res.summary["metric"]) == {"capacity_ah", "resistance_mohm"}
    assert res.cells.loc[0, "verdict"] == "SUSPECT"


def test_missing_value_fails_when_spec_given():
    df = batch()
    df.loc[2, "resistance_mohm"] = np.nan
    assert inspect(df, SPEC).cells.loc[2, "verdict"] == "FAIL"


def test_spec_file_and_report():
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        (tmp / "iqc.yaml").write_text(
            "id_column: cell_id\nmetrics:\n  capacity_ah: {label: Capacity, unit: Ah, min: 4.85}\n")
        df = batch()
        df.loc[1, "capacity_ah"] = 4.0
        res = inspect(df, load_spec(tmp / "iqc.yaml"))
        paths = write_report(res, tmp / "out")
        text = paths["report"].read_text(encoding="utf-8")
        assert "1 fail" in text and "C002" in text
        assert paths["figure:capacity_ah"].exists()


def test_unknown_column_is_explained():
    try:
        inspect(batch(), Spec(metrics=[Metric("ocv_v")]))
    except KeyError as e:
        assert "ocv_v" in str(e)
    else:
        raise AssertionError("expected a KeyError")


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok ", name)
