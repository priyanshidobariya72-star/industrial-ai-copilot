import numpy as np
import pandas as pd
import pytest

from industrial_ai.data.features import (
    add_rolling,
    fit_scaler,
    informative_sensors,
    last_windows,
    scale,
    train_windows,
)
from industrial_ai.data.load import DATA_DIR, SENSOR_COLS, load_train


def _frame(n_per_unit=(4, 3)):
    rows = [(u, c) for u, n in enumerate(n_per_unit, 1) for c in range(1, n + 1)]
    df = pd.DataFrame(rows, columns=["unit", "cycle"])
    df["a"] = np.arange(len(df), dtype=float)
    df["rul"] = df.groupby("unit")["cycle"].transform("max") - df["cycle"]
    return df


def test_informative_sensors_drops_constant_and_two_valued():
    df = pd.DataFrame({c: [1.0, 1.0, 1.0] for c in SENSOR_COLS})
    df["s2"] = [1.0, 2.0, 3.0]
    df["s6"] = [1.0, 1.0, 2.0]
    assert informative_sensors(df) == ["s2"]


def test_scaler_uses_train_statistics_only():
    train = pd.DataFrame({"a": [0.0, 10.0]})
    test = pd.DataFrame({"a": [5.0, 20.0]})
    scaled = scale(test, fit_scaler(train, ["a"]), ["a"])
    assert scaled["a"].tolist() == [0.5, 2.0]  # test max did not change the scale
    assert test["a"].tolist() == [5.0, 20.0]  # input untouched


def test_rolling_is_causal_and_per_engine():
    out = add_rolling(_frame(), ["a"], window=2)
    assert out["a_mean"].tolist() == [0.0, 0.5, 1.5, 2.5, 4.0, 4.5, 5.5]  # unit 2 restarts at its own first row
    assert out["a_std"].iloc[0] == 0.0 and out["a_std"].iloc[4] == 0.0
    assert not out.filter(like="_std").isna().any().any()


def test_train_windows_shape_and_labels():
    x, y = train_windows(_frame(), ["a"], window=3)
    assert x.shape == (3, 3, 1)  # unit 1: 2 windows, unit 2: 1 window
    assert y.tolist() == [1.0, 0.0, 0.0]
    assert x[0, :, 0].tolist() == [0.0, 1.0, 2.0]


def test_last_windows_pads_short_engines():
    x, y, units = last_windows(_frame(), ["a"], window=4)
    assert units.tolist() == [1, 2] and y.tolist() == [0.0, 0.0]
    assert x[0, :, 0].tolist() == [0.0, 1.0, 2.0, 3.0]
    assert x[1, :, 0].tolist() == [4.0, 4.0, 5.0, 6.0]  # first cycle repeated


@pytest.mark.skipif(not (DATA_DIR / "train_FD001.txt").exists(), reason="C-MAPSS data not downloaded")
def test_fd001_selects_14_sensors():
    assert informative_sensors(load_train("FD001")) == [
        "s2", "s3", "s4", "s7", "s8", "s9", "s11", "s12", "s13", "s14", "s15", "s17", "s20", "s21",
    ]
