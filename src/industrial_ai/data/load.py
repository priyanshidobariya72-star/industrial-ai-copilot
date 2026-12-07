"""Load NASA C-MAPSS turbofan data and attach Remaining Useful Life (RUL) labels."""

from pathlib import Path

import pandas as pd

DATA_DIR = Path(__file__).resolve().parents[3] / "data" / "raw" / "cmapss"

SETTING_COLS = [f"setting_{i}" for i in range(1, 4)]
# 26 columns = unit + cycle + 3 settings + 21 sensors. The NASA readme's last
# entry, "26) sensor measurement 26", is a typo: column 26 is sensor 21.
SENSOR_COLS = [f"s{i}" for i in range(1, 22)]
COLUMNS = ["unit", "cycle", *SETTING_COLS, *SENSOR_COLS]

# Piecewise-linear RUL target: engines run healthy before degrading, so early-life
# RUL can't be read from the sensors; labels are clipped to a flat plateau. 125 is
# the common literature value (Heimes 2008 used ~130; Zheng et al. 2017 and
# Li et al. 2018 use 125), kept for comparable scores. It is a tunable
# hyperparameter (typically 115-140). load_test caps test labels too by default,
# which matches standard reporting; pass cap=None for raw RUL.
RUL_CAP = 125


def read_split(dataset: str = "FD001", split: str = "train", data_dir: Path = DATA_DIR) -> pd.DataFrame:
    """Read train_/test_<dataset>.txt as a DataFrame with named columns."""
    if split not in ("train", "test"):
        raise ValueError(f"split must be 'train' or 'test', got {split!r}")
    df = pd.read_csv(data_dir / f"{split}_{dataset}.txt", sep=r"\s+", header=None)
    if df.shape[1] != len(COLUMNS):
        raise ValueError(f"expected {len(COLUMNS)} columns, got {df.shape[1]}")
    df.columns = COLUMNS
    return df.astype({"unit": int, "cycle": int})


def add_rul(df: pd.DataFrame, end_rul: pd.Series | None = None, cap: int | None = RUL_CAP) -> pd.DataFrame:
    """Add an `rul` column: cycles remaining until failure for each row.

    end_rul gives the true RUL at each unit's last recorded cycle, indexed by unit
    (test set). Without it, the last cycle is the failure (train set, RUL 0).
    """
    last_cycle = df.groupby("unit")["cycle"].transform("max")
    rul = last_cycle - df["cycle"]
    if end_rul is not None:
        rul = rul + df["unit"].map(end_rul)
        if rul.isna().any():
            raise ValueError("end_rul is missing units present in df")
    if cap is not None:
        rul = rul.clip(upper=cap)
    return df.assign(rul=rul.astype(int))


def load_train(dataset: str = "FD001", cap: int | None = RUL_CAP, data_dir: Path = DATA_DIR) -> pd.DataFrame:
    """Training trajectories (run to failure) with RUL labels."""
    return add_rul(read_split(dataset, "train", data_dir), cap=cap)


def load_test(dataset: str = "FD001", cap: int | None = RUL_CAP, data_dir: Path = DATA_DIR) -> pd.DataFrame:
    """Test trajectories (cut before failure) with RUL labels from RUL_<dataset>.txt."""
    df = read_split(dataset, "test", data_dir)
    end_rul = pd.read_csv(data_dir / f"RUL_{dataset}.txt", header=None).iloc[:, 0]
    end_rul.index = range(1, len(end_rul) + 1)  # line i holds the RUL of unit i
    return add_rul(df, end_rul=end_rul, cap=cap)
