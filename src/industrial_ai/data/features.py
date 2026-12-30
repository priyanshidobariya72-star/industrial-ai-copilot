"""Feature engineering for C-MAPSS: sensor selection, scaling, rolling stats, LSTM windows."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler

from industrial_ai.data.load import SENSOR_COLS, load_test, load_train

PROCESSED_DIR = Path(__file__).resolve().parents[3] / "data" / "processed"

ROLLING_WINDOW = 5  # cycles; sensor noise is high relative to the trend (see EDA)
SEQUENCE_WINDOW = 30  # cycles per LSTM input


def informative_sensors(train: pd.DataFrame) -> list[str]:
    """Sensors with more than two distinct values in train.

    On FD001 this drops s1, s5, s6, s10, s16, s18, s19 (see EDA). The settings are
    left out because FD001 has one operating condition; FD002/FD004 need them.
    """
    return [c for c in SENSOR_COLS if train[c].nunique() > 2]


def fit_scaler(train: pd.DataFrame, cols: list[str]) -> MinMaxScaler:
    """Min-max scaler fitted on train only; never fit on test."""
    return MinMaxScaler().fit(train[cols])


def scale(df: pd.DataFrame, scaler: MinMaxScaler, cols: list[str]) -> pd.DataFrame:
    """Copy of df with `cols` scaled. Test values may fall outside [0, 1]."""
    out = df.copy()
    out[cols] = scaler.transform(df[cols])
    return out


def scaler_params(scaler: MinMaxScaler, cols: list[str]) -> dict[str, list]:
    """What serving needs to repeat `scale`: scaled = raw * scale + min."""
    return {"cols": cols, "scale": scaler.scale_.tolist(), "min": scaler.min_.tolist()}


def add_rolling(df: pd.DataFrame, cols: list[str], window: int = ROLLING_WINDOW) -> pd.DataFrame:
    """Add `<col>_mean` / `<col>_std` over the last `window` cycles of the same engine.

    Causal (only past and current cycles). The first cycles use the shorter history
    available; std of a single point is 0.
    """
    df = df.sort_values(["unit", "cycle"])
    roll = df.groupby("unit")[cols].rolling(window, min_periods=1)
    mean = roll.mean().reset_index(level=0, drop=True).add_suffix("_mean")
    std = roll.std().reset_index(level=0, drop=True).fillna(0.0).add_suffix("_std")
    return pd.concat([df, mean, std], axis=1)


def train_windows(df: pd.DataFrame, cols: list[str], window: int = SEQUENCE_WINDOW) -> tuple[np.ndarray, np.ndarray]:
    """Every full sliding window per engine: X (n, window, len(cols)), y = RUL at the window's last cycle."""
    xs, ys = [], []
    for _, g in df.sort_values(["unit", "cycle"]).groupby("unit"):
        values, rul = g[cols].to_numpy(np.float32), g["rul"].to_numpy(np.float32)
        for end in range(window, len(g) + 1):
            xs.append(values[end - window : end])
            ys.append(rul[end - 1])
    return np.stack(xs), np.array(ys)


def pad_window(values: np.ndarray, window: int) -> np.ndarray:
    """The last `window` rows; shorter histories are left-padded by repeating the first row."""
    values = values[-window:]
    return np.vstack([np.repeat(values[:1], window - len(values), axis=0), values])


def last_windows(
    df: pd.DataFrame, cols: list[str], window: int = SEQUENCE_WINDOW
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The final window of each engine (the test-time input): X, y, units.

    Engines shorter than `window` are left-padded by repeating their first cycle.
    """
    xs, ys, units = [], [], []
    for unit, g in df.sort_values(["unit", "cycle"]).groupby("unit"):
        xs.append(pad_window(g[cols].to_numpy(np.float32), window))
        ys.append(g["rul"].iloc[-1])
        units.append(unit)
    return np.stack(xs), np.array(ys, dtype=np.float32), np.array(units)


def build_dataset(dataset: str = "FD001", out_dir: Path = PROCESSED_DIR) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load, select, scale and add rolling features; write `<dataset>_{train,test}.parquet` and `<dataset>_scaler.json`."""
    train, test = load_train(dataset), load_test(dataset)
    cols = informative_sensors(train)
    scaler = fit_scaler(train, cols)
    train, test = (add_rolling(scale(d, scaler, cols), cols) for d in (train, test))
    keep = ["unit", "cycle", "rul", *cols, *[f"{c}_{s}" for c in cols for s in ("mean", "std")]]
    train, test = train[keep], test[keep]
    out_dir.mkdir(parents=True, exist_ok=True)
    train.to_parquet(out_dir / f"{dataset}_train.parquet", index=False)
    test.to_parquet(out_dir / f"{dataset}_test.parquet", index=False)
    (out_dir / f"{dataset}_scaler.json").write_text(json.dumps(scaler_params(scaler, cols)))
    return train, test


if __name__ == "__main__":
    tr, te = build_dataset()
    print(f"FD001 train {tr.shape}, test {te.shape} -> {PROCESSED_DIR}")
