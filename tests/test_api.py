import numpy as np
import pandas as pd
import pytest
import torch
from fastapi.testclient import TestClient

from industrial_ai.api.main import create_app
from industrial_ai.data.features import fit_scaler, last_windows, scale, scaler_params
from industrial_ai.models.lstm import RulLSTM, predict

COLS = ["s2", "s3"]
WINDOW = 5


@pytest.fixture(scope="module")
def service(tmp_path_factory):
    rng = np.random.default_rng(0)
    raw = pd.DataFrame(rng.uniform([600, 1500], [650, 1600], (40, 2)), columns=COLS)
    raw = raw.assign(unit=1, cycle=np.arange(1, 41), rul=0)
    scaler = fit_scaler(raw, COLS)
    torch.manual_seed(0)
    model = RulLSTM(2, 4, 1, 0.0)
    with torch.no_grad():
        model.head.bias.fill_(0.5)  # keeps outputs inside the clip range
    path = tmp_path_factory.mktemp("model") / "lstm.pt"
    torch.save(
        {"state_dict": model.state_dict(), "scaler": scaler_params(scaler, COLS), "window": WINDOW,
         "hidden_size": 4, "num_layers": 1, "dropout": 0.0},
        path,
    )
    return TestClient(create_app(path)), model, raw, scaler


@pytest.mark.parametrize("cycles", [3, WINDOW, 40])
def test_matches_offline_pipeline(service, cycles):
    client, model, raw, scaler = service
    history = raw.head(cycles)
    x, _, _ = last_windows(scale(history, scaler, COLS), COLS, WINDOW)
    body = client.post("/predict", json={"readings": history[COLS].to_dict("records")}).json()
    assert body["rul_cycles"] == pytest.approx(float(predict(model, x, torch.device("cpu"))[0]), rel=1e-6)
    assert body["cycles_used"] == min(cycles, WINDOW) and body["padded"] == (cycles < WINDOW)


@pytest.mark.parametrize(
    "payload",
    [
        '{"readings": []}',
        '{"readings": [{"s2": 600}]}',
        '{"readings": [{"s2": 600, "s3": "high"}]}',
        '{"readings": [{"s2": NaN, "s3": 1500}]}',
        '{"readings": [{"s2": Infinity, "s3": 1500}]}',
        '{"readings": [{"s2": 1e300, "s3": 1500}]}',
        '{}',
    ],
)
def test_rejects_bad_input(service, payload):
    response = service[0].post("/predict", content=payload, headers={"content-type": "application/json"})
    assert response.status_code == 422
