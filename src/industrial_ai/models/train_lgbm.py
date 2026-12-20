"""LightGBM RUL baseline: engine-grouped CV, FD001 test evaluation, MLflow logging."""

from pathlib import Path

import lightgbm as lgb
import mlflow
import mlflow.lightgbm
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

from industrial_ai.data.features import PROCESSED_DIR

ROOT = Path(__file__).resolve().parents[3]
MODEL_DIR = ROOT / "models"
MLFLOW_DB = ROOT / "mlflow.db"

PARAMS = {
    "n_estimators": 500,
    "learning_rate": 0.03,
    "num_leaves": 31,
    "min_child_samples": 50,
    "subsample": 0.8,
    "subsample_freq": 1,
    "colsample_bytree": 0.8,
    "random_state": 42,
    "verbose": -1,
}
CV_FOLDS = 5


def feature_cols(df: pd.DataFrame) -> list[str]:
    """Model inputs: everything except identifiers and the target."""
    return [c for c in df.columns if c not in ("unit", "cycle", "rul")]


def last_cycle(df: pd.DataFrame) -> pd.DataFrame:
    """One row per engine: its final recorded cycle (the test-time prediction point)."""
    return df.sort_values(["unit", "cycle"]).groupby("unit").tail(1)


def rmse(y_true, y_pred) -> float:
    return float(np.sqrt(np.mean((np.asarray(y_pred) - np.asarray(y_true)) ** 2)))


def nasa_score(y_true, y_pred) -> float:
    """PHM08 asymmetric score (lower is better); late predictions (d > 0) cost more."""
    d = np.asarray(y_pred, dtype=float) - np.asarray(y_true, dtype=float)
    return float(np.sum(np.where(d < 0, np.exp(-d / 13) - 1, np.exp(d / 10) - 1)))


def cross_validate(train: pd.DataFrame, cols: list[str], params: dict = PARAMS) -> dict[str, float]:
    """Grouped K-fold by engine (rows of one engine never straddle folds).

    Scored on every row of the held-out engines, so it measures fit across the
    whole life; the test metric (last cycle only) is the one to compare with papers.
    """
    scores = []
    for tr, va in GroupKFold(CV_FOLDS).split(train, groups=train["unit"]):
        model = lgb.LGBMRegressor(**params).fit(train.iloc[tr][cols], train.iloc[tr]["rul"])
        scores.append(rmse(train.iloc[va]["rul"], model.predict(train.iloc[va][cols])))
    return {"cv_rmse_mean": float(np.mean(scores)), "cv_rmse_std": float(np.std(scores))}


def main(dataset: str = "FD001") -> dict[str, float]:
    train = pd.read_parquet(PROCESSED_DIR / f"{dataset}_train.parquet")
    test = last_cycle(pd.read_parquet(PROCESSED_DIR / f"{dataset}_test.parquet"))
    cols = feature_cols(train)

    mlflow.set_tracking_uri(f"sqlite:///{MLFLOW_DB.as_posix()}")
    mlflow.set_experiment("rul-lgbm-baseline")
    with mlflow.start_run(run_name=dataset):
        mlflow.log_params({**PARAMS, "dataset": dataset, "n_features": len(cols), "cv_folds": CV_FOLDS})
        metrics = cross_validate(train, cols)

        model = lgb.LGBMRegressor(**PARAMS).fit(train[cols], train["rul"])
        pred = model.predict(test[cols])
        metrics |= {"test_rmse": rmse(test["rul"], pred), "test_nasa_score": nasa_score(test["rul"], pred)}
        mlflow.log_metrics(metrics)
        mlflow.lightgbm.log_model(model, name="model")

        MODEL_DIR.mkdir(exist_ok=True)
        model.booster_.save_model(str(MODEL_DIR / f"lgbm_{dataset}.txt"))
    return metrics


if __name__ == "__main__":
    for name, value in main().items():
        print(f"{name}: {value:.3f}")
