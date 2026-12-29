import numpy as np
import pytest
import torch

from industrial_ai.data.load import RUL_CAP
from industrial_ai.models.train_lstm import PARAMS, RulLSTM, fit, predict, split_units

CPU = torch.device("cpu")


def test_split_units_disjoint_deterministic_and_complete():
    units = np.repeat(np.arange(1, 11), 3)
    fit_u, val_u = split_units(units, 0.2, seed=0)
    assert len(val_u) == 2 and not set(fit_u) & set(val_u)
    assert set(fit_u) | set(val_u) == set(range(1, 11))
    assert np.array_equal(val_u, split_units(units, 0.2, seed=0)[1])


def test_model_output_shape():
    out = RulLSTM(4, 8, 2, 0.0)(torch.zeros(5, 30, 4))
    assert out.shape == (5,)


def test_predict_is_clipped_to_label_range():
    model = RulLSTM(2, 4, 1, 0.0)
    with torch.no_grad():
        model.head.bias.fill_(100.0)
    assert (predict(model, np.zeros((3, 5, 2), np.float32), CPU) == RUL_CAP).all()


def test_fit_learns_a_simple_signal_and_restores_best():
    rng = np.random.default_rng(0)
    y = rng.uniform(0, RUL_CAP, 300).astype(np.float32)
    X = np.repeat((y / RUL_CAP)[:, None, None], 5, axis=1) + rng.normal(0, 0.01, (300, 5, 1)).astype(np.float32)
    params = {**PARAMS, "hidden_size": 8, "num_layers": 1, "dropout": 0.0, "max_epochs": 30, "learning_rate": 1e-2, "batch_size": 32}
    model, history = fit(X[:240], y[:240], X[240:], y[240:], params, CPU)
    best = min(h["val_rmse"] for h in history)
    assert best < 0.5 * y.std()
    assert predict(model, X[240:], CPU).shape == (60,)
    assert np.sqrt(np.mean((predict(model, X[240:], CPU) - y[240:]) ** 2)) == pytest.approx(best, rel=1e-4)
