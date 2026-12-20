import lightgbm as lgb
import numpy as np
import pandas as pd
import pytest
import shap

from industrial_ai.models.explain import explain_engine
from industrial_ai.models.train_lgbm import cross_validate, last_cycle, nasa_score, rmse


def test_rmse():
    assert rmse([0, 0], [3, 4]) == pytest.approx(np.sqrt(12.5))


def test_nasa_score_is_asymmetric_and_zero_when_exact():
    assert nasa_score([50], [50]) == 0
    assert nasa_score([50], [60]) == pytest.approx(np.exp(1) - 1)  # late
    assert nasa_score([50], [40]) == pytest.approx(np.exp(10 / 13) - 1)  # early
    assert nasa_score([50], [60]) > nasa_score([50], [40])


def _frame(n_units=10, n_cycles=30):
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"unit": np.repeat(np.arange(1, n_units + 1), n_cycles), "cycle": np.tile(np.arange(1, n_cycles + 1), n_units)})
    df["rul"] = n_cycles - df["cycle"]
    df["a"] = df["rul"] + rng.normal(0, 1, len(df))
    df["b"] = rng.normal(size=len(df))
    return df


def test_last_cycle_one_row_per_engine():
    out = last_cycle(_frame().sample(frac=1, random_state=1))
    assert len(out) == 10 and (out["cycle"] == 30).all()


def test_cross_validate_reports_finite_scores():
    scores = cross_validate(_frame(), ["a", "b"], {"n_estimators": 20, "verbose": -1})
    assert np.isfinite(list(scores.values())).all()


def test_explain_engine_ranks_by_abs_shap():
    df = _frame()
    model = lgb.LGBMRegressor(n_estimators=30, verbose=-1).fit(df[["a", "b"]], df["rul"])
    out = explain_engine(shap.TreeExplainer(model.booster_), df[["a", "b"]].iloc[[5]], top_k=2)
    assert out["feature"].iloc[0] == "a"
    assert abs(out["shap"].iloc[0]) >= abs(out["shap"].iloc[1])
    with pytest.raises(ValueError):
        explain_engine(shap.TreeExplainer(model.booster_), df[["a", "b"]].iloc[:2])
