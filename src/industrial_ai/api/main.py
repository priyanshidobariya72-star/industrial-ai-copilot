"""FastAPI service: Remaining Useful Life of one engine from its raw sensor history.

Run: uvicorn --factory industrial_ai.api.main:create_app
"""

from pathlib import Path
from typing import Annotated

import numpy as np
import torch
from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from industrial_ai.data.features import pad_window
from industrial_ai.data.load import RUL_CAP
from industrial_ai.models.lstm import load_checkpoint, predict

MODEL_PATH = Path(__file__).resolve().parents[3] / "models" / "lstm_FD001.pt"
MAX_CYCLES = 10_000  # bounds request size; C-MAPSS engines run a few hundred cycles

Reading = dict[str, Annotated[float, Field(allow_inf_nan=False)]]


class PredictRequest(BaseModel):
    readings: list[Reading] = Field(
        min_length=1,
        max_length=MAX_CYCLES,
        description="Raw sensor values, one object per cycle, oldest first. Extra keys are ignored.",
    )


class PredictResponse(BaseModel):
    rul_cycles: float = Field(description="Predicted cycles until failure, at most rul_cap.")
    rul_cap: int
    cycles_used: int
    padded: bool = Field(description="True if the history was shorter than the model window.")


def create_app(model_path: Path = MODEL_PATH) -> FastAPI:
    """Load the model once; fails at startup if the checkpoint is missing."""
    model, ckpt = load_checkpoint(model_path)
    cols, window = ckpt["scaler"]["cols"], ckpt["window"]
    scale, offset = np.array(ckpt["scaler"]["scale"]), np.array(ckpt["scaler"]["min"])
    app = FastAPI(title="Industrial AI Maintenance Copilot")

    @app.exception_handler(RequestValidationError)
    def invalid_request(_: Request, exc: RequestValidationError) -> JSONResponse:
        # The default handler echoes the input, which cannot be serialised if it holds NaN/inf.
        return JSONResponse(status_code=422, content={"detail": [
            {"loc": list(e["loc"]), "msg": e["msg"]} for e in exc.errors()[:20]
        ]})

    @app.post("/predict")
    def predict_rul(request: PredictRequest) -> PredictResponse:
        recent = request.readings[-window:]
        for i, reading in enumerate(recent, len(request.readings) - len(recent)):
            if missing := [c for c in cols if c not in reading]:
                raise HTTPException(422, f"readings[{i}] is missing sensors: {', '.join(missing)}")
        raw = np.array([[r[c] for c in cols] for r in recent])
        with np.errstate(over="ignore"):
            x = pad_window((raw * scale + offset).astype(np.float32), window)
        if not np.isfinite(x).all():
            raise HTTPException(422, "sensor values are out of range")
        rul = predict(model, x[None], torch.device("cpu"))[0]
        if not np.isfinite(rul):
            raise HTTPException(422, "sensor values are out of range")
        return PredictResponse(
            rul_cycles=float(rul), rul_cap=RUL_CAP, cycles_used=len(recent), padded=len(recent) < window
        )

    return app
