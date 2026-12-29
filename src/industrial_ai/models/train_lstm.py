"""LSTM RUL model: sliding windows of scaled sensors, early stopping on held-out engines."""

import copy

import mlflow
import numpy as np
import pandas as pd
import torch
from torch import nn

from industrial_ai.data.features import PROCESSED_DIR, SEQUENCE_WINDOW, last_windows, train_windows
from industrial_ai.data.load import RUL_CAP, SENSOR_COLS
from industrial_ai.models.train_lgbm import MLFLOW_DB, MODEL_DIR, nasa_score, rmse

PARAMS = {
    "window": SEQUENCE_WINDOW,
    "hidden_size": 64,
    "num_layers": 2,
    "dropout": 0.2,
    "learning_rate": 1e-3,
    "batch_size": 256,
    "max_epochs": 60,
    "patience": 8,
    "val_fraction": 0.2,
    "seed": 42,
}


class RulLSTM(nn.Module):
    """Stacked LSTM; the last time step feeds a linear head. Output is RUL / RUL_CAP."""

    def __init__(self, n_features: int, hidden_size: int, num_layers: int, dropout: float):
        super().__init__()
        self.lstm = nn.LSTM(n_features, hidden_size, num_layers, batch_first=True, dropout=dropout)
        self.head = nn.Linear(hidden_size, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.lstm(x)
        return self.head(out[:, -1]).squeeze(-1)


def sensor_cols(df: pd.DataFrame) -> list[str]:
    """The scaled raw sensors; the LSTM learns its own temporal features, so no rolling columns."""
    return [c for c in df.columns if c in SENSOR_COLS]


def split_units(units: np.ndarray, val_fraction: float, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Random split of engine ids (windows of one engine never straddle the split)."""
    shuffled = np.random.default_rng(seed).permutation(np.unique(units))
    n_val = max(1, round(len(shuffled) * val_fraction))
    return shuffled[n_val:], shuffled[:n_val]


def predict(model: RulLSTM, X: np.ndarray, device: torch.device) -> np.ndarray:
    """RUL in cycles, clipped to the label range."""
    model.eval()
    with torch.no_grad():
        out = model(torch.from_numpy(X).to(device)).cpu().numpy()
    return np.clip(out * RUL_CAP, 0, RUL_CAP)


def fit(X: np.ndarray, y: np.ndarray, X_val: np.ndarray, y_val: np.ndarray, params: dict, device: torch.device):
    """Train with Adam + MSE; return the best-validation-RMSE model and its epoch history."""
    torch.manual_seed(params["seed"])
    model = RulLSTM(X.shape[2], params["hidden_size"], params["num_layers"], params["dropout"]).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=params["learning_rate"])
    X_t, y_t = torch.from_numpy(X).to(device), torch.from_numpy(y / RUL_CAP).to(device)
    gen = torch.Generator().manual_seed(params["seed"])
    best, best_state, stale, history = np.inf, None, 0, []
    for epoch in range(params["max_epochs"]):
        model.train()
        total = 0.0
        for idx in torch.randperm(len(X_t), generator=gen).split(params["batch_size"]):
            opt.zero_grad()
            loss = nn.functional.mse_loss(model(X_t[idx]), y_t[idx])
            loss.backward()
            opt.step()
            total += loss.item() * len(idx)
        val = rmse(y_val, predict(model, X_val, device))
        history.append({"train_rmse": float(np.sqrt(total / len(X_t)) * RUL_CAP), "val_rmse": val})
        if val < best:
            best, best_state, stale = val, copy.deepcopy(model.state_dict()), 0
        else:
            stale += 1
            if stale >= params["patience"]:
                break
    model.load_state_dict(best_state)
    return model, history


def main(dataset: str = "FD001") -> dict[str, float]:
    train = pd.read_parquet(PROCESSED_DIR / f"{dataset}_train.parquet")
    test = pd.read_parquet(PROCESSED_DIR / f"{dataset}_test.parquet")
    cols = sensor_cols(train)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    fit_units, val_units = split_units(train["unit"].unique(), PARAMS["val_fraction"], PARAMS["seed"])
    X, y = train_windows(train[train["unit"].isin(fit_units)], cols, PARAMS["window"])
    X_val, y_val = train_windows(train[train["unit"].isin(val_units)], cols, PARAMS["window"])
    X_test, y_test, _ = last_windows(test, cols, PARAMS["window"])

    mlflow.set_tracking_uri(f"sqlite:///{MLFLOW_DB.as_posix()}")
    mlflow.set_experiment("rul-lstm")
    with mlflow.start_run(run_name=dataset):
        mlflow.log_params({**PARAMS, "dataset": dataset, "n_features": len(cols), "device": device.type})
        model, history = fit(X, y, X_val, y_val, PARAMS, device)
        for step, h in enumerate(history):
            mlflow.log_metrics(h, step=step)

        pred = predict(model, X_test, device)
        metrics = {
            "best_val_rmse": min(h["val_rmse"] for h in history),
            "epochs_run": float(len(history)),
            "test_rmse": rmse(y_test, pred),
            "test_nasa_score": nasa_score(y_test, pred),
        }
        mlflow.log_metrics(metrics)

        MODEL_DIR.mkdir(exist_ok=True)
        torch.save(model.state_dict(), MODEL_DIR / f"lstm_{dataset}.pt")
    return metrics


if __name__ == "__main__":
    for name, value in main().items():
        print(f"{name}: {value:.3f}")
