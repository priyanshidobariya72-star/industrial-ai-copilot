"""LSTM RUL network, inference and checkpoint loading (no training dependencies)."""

from pathlib import Path

import numpy as np
import torch
from torch import nn

from industrial_ai.data.load import RUL_CAP


class RulLSTM(nn.Module):
    """Stacked LSTM; the last time step feeds a linear head. Output is RUL / RUL_CAP."""

    def __init__(self, n_features: int, hidden_size: int, num_layers: int, dropout: float):
        super().__init__()
        self.lstm = nn.LSTM(n_features, hidden_size, num_layers, batch_first=True, dropout=dropout)
        self.head = nn.Linear(hidden_size, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.lstm(x)
        return self.head(out[:, -1]).squeeze(-1)


def predict(model: RulLSTM, X: np.ndarray, device: torch.device) -> np.ndarray:
    """RUL in cycles, clipped to the label range."""
    model.eval()
    with torch.no_grad():
        out = model(torch.from_numpy(X).to(device)).cpu().numpy()
    return np.clip(out * RUL_CAP, 0, RUL_CAP)


def load_checkpoint(path: Path) -> tuple[RulLSTM, dict]:
    """The trained model (CPU) and its checkpoint: sensor names, scaling values and window."""
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    model = RulLSTM(len(ckpt["scaler"]["cols"]), ckpt["hidden_size"], ckpt["num_layers"], ckpt["dropout"])
    model.load_state_dict(ckpt["state_dict"])
    return model.eval(), ckpt
