# Industrial AI Maintenance Copilot

> Predicts machine failures from sensor data and explains them to technicians in German and English with a RAG-based AI assistant.

<!-- Add a demo GIF / screenshot here -->

**Live demo:** _coming soon_ · **Video walkthrough:** _coming soon_

## Problem
Unplanned downtime in manufacturing and aviation is costly. Technicians need to know **which machine will fail, when, and what to do about it**.

## Solution
| Component | What it does |
|---|---|
| Remaining Useful Life (RUL) model | Predicts cycles until failure (LightGBM baseline, then LSTM) |
| Explainability | SHAP shows which sensors drive each prediction |
| Maintenance Copilot | RAG over maintenance manuals; answers in DE/EN |
| API | FastAPI service for predictions |
| Monitoring | Data drift detection with Evidently |

## Architecture
<!-- Add architecture diagram (docs/architecture.png) -->

## Results
| Model | RMSE (FD001) | Notes |
|---|---|---|
| LightGBM baseline | 17.48 (NASA score 809) | Last-cycle test RMSE; 5-fold grouped CV RMSE 18.66 ± 0.57 |
| LSTM | 13.23 (NASA score 276) | 2-layer LSTM, 30-cycle windows; val RMSE 13.79 on held-out engines |

## Tech stack
Python · PyTorch · LightGBM · SHAP · LangChain · ChromaDB · MLflow · FastAPI · Streamlit · Docker · GitHub Actions

## Data
NASA C-MAPSS Turbofan Engine Degradation Simulation dataset (NASA Prognostics Center of Excellence).

## Run locally
```bash
py -3.12 -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## Prediction API
Build the data and train the model once, then start the service:
```bash
pip install -e .
python -m industrial_ai.data.features
python -m industrial_ai.models.train_lstm
uvicorn --factory industrial_ai.api.main:create_app
```
`POST /predict` takes one engine's raw readings, one object per cycle, oldest first, each with sensors s2, s3, s4, s7, s8, s9, s11, s12, s13, s14, s15, s17, s20 and s21. It returns the predicted RUL in cycles (capped at 125). The model uses the last 30 cycles and pads shorter histories. Interactive docs are at `/docs`.

The service is trained on FD001 only and has no authentication; do not expose it publicly as is.

## Responsible AI
Model card and EU AI Act risk classification: see `docs/`.

## Project structure
```
data/            raw and processed data (not committed)
notebooks/       exploration
src/industrial_ai/
  data/          loading and feature engineering
  models/        training and evaluation
  rag/           maintenance copilot
  api/           FastAPI service
app/             Streamlit demo
tests/           pytest tests
docs/            model card, architecture
```
