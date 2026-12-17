import pandas as pd
import pytest

from industrial_ai.data.load import COLUMNS, DATA_DIR, add_rul, load_test, load_train


def test_add_rul_train_counts_down_to_zero():
    df = pd.DataFrame({"unit": [1, 1, 1, 2, 2], "cycle": [1, 2, 3, 1, 2]})
    assert add_rul(df, cap=None)["rul"].tolist() == [2, 1, 0, 1, 0]


def test_add_rul_uses_end_rul_and_cap():
    df = pd.DataFrame({"unit": [1, 1, 2], "cycle": [1, 2, 1]})
    end_rul = pd.Series({1: 10, 2: 200})
    assert add_rul(df, end_rul=end_rul, cap=125)["rul"].tolist() == [11, 10, 125]


def test_add_rul_rejects_missing_units():
    df = pd.DataFrame({"unit": [1, 2], "cycle": [1, 1]})
    with pytest.raises(ValueError):
        add_rul(df, end_rul=pd.Series({1: 5}))


# The raw data is not in git: these run only where it has been downloaded.
needs_data = pytest.mark.skipif(not (DATA_DIR / "train_FD001.txt").exists(), reason="C-MAPSS data not downloaded")


@needs_data
def test_load_train_fd001():
    df = load_train("FD001")
    assert list(df.columns) == [*COLUMNS, "rul"]
    assert df["unit"].nunique() == 100
    assert df["rul"].between(0, 125).all()
    assert (df.groupby("unit")["rul"].min() == 0).all()


@needs_data
def test_load_test_matches_rul_file():
    df = load_test("FD001", cap=None)
    expected = pd.read_csv(DATA_DIR / "RUL_FD001.txt", header=None).iloc[:, 0].tolist()
    last = df.loc[df.groupby("unit")["cycle"].idxmax()].sort_values("unit")
    assert last["rul"].tolist() == expected
