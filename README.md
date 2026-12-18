# Air Quality Deep Learning Prediction

Next-hour PM2.5 prediction for Lahore, Islamabad, Rawalpindi, Sialkot and Karachi
with an LSTM (PyTorch) and MLflow experiment tracking.

**Final result (test split):** MAE 2.630 µg/m³, RMSE 4.583 µg/m³, R² 0.981, lower
error than both the persistence baseline and the Project 2 linear regression.

## Quick start (works on any laptop)

Requirements: Python 3.10 to 3.13 and Git. Clone into a **short folder path** (for
example `C:\aq`), because long paths break the PyTorch install on Windows. Then, from
the project root (the folder containing `requirements.txt`):

```
python -m venv C:\aqenv
C:\aqenv\Scripts\Activate.ps1          # Linux/Mac: source <env>/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements-dev.txt
python -m src.data.prepare
python -m pytest -q
python -m src.model                     # should print torch.Size([4, 1])
python -m src.evaluate --checkpoint checkpoints/selected.pt
```

The last command reproduces the final test results from the saved model and needs no
MLflow history. Always run `python -m src...` from the project root.

## Project structure

| Path | Description |
|---|---|
| `src/data/` | Data preparation and sequences (Member 1) |
| `src/model.py`, `src/train.py` | LSTM model and training with MLflow logging (Member 2) |
| `src/run_experiments.py`, `src/evaluate.py` | Experiments and final evaluation (Member 3) |
| `app/` | FastAPI service and web dashboard (Member 4) |
| `checkpoints/selected.pt` | Final selected model |
| `checkpoints/selected_weights.npz` | Same weights, used by the live app without PyTorch |
| `data/processed/scaler.json` | Scaler for converting predictions back to µg/m³ |
| `reports/` | Plots, comparison report and MLflow screenshots |
| `docs/DATASET.md` | Dataset columns, decisions and handover notes |
| `docs/EXPERIMENTS.md` | MLflow screenshots and experiment evidence |

## Data (Member 1)

Each sample is the previous 24 hours with 16 features, and the target is the PM2.5 of
the next hour. The data is split chronologically into train (130,778 samples),
validation (21,300) and test (38,090). The scaler is fitted on training data only. See
`docs/DATASET.md` for details.

## Model and training (Member 2)

An LSTM reads 24 hours of features, shape `(batch, 24, 16)`, and outputs the
standardised next-hour PM2.5, shape `(batch, 1)`. Training uses Adam (learning rate
0.001), MSE loss, batch size 256, gradient clipping 1.0, early stopping with patience
5, and seed 42. The best epoch by validation loss is saved. The test split is never
used during training. Every run is logged to the MLflow experiment `air-quality-lstm`.

```
python -m src.train --run-name baseline-lstm     # train one model
mlflow ui                                        # dashboard at http://127.0.0.1:5000
```

Every training run overwrites `checkpoints/best.pt`, so use `checkpoints/selected.pt`
for the final model:

```python
from src.model import load_checkpoint
model, config = load_checkpoint("checkpoints/selected.pt")
```

## Experiments and evaluation (Member 3)

`python -m src.run_experiments` trains nine models, changing one setting at a time from
the baseline (hidden size 64, 2 layers, dropout 0.2, learning rate 0.001), with 15
epochs per run (about two hours on a laptop CPU). Validation results, sorted by RMSE:

| Run | Changed setting | Val MAE | Val RMSE |
|---|---|---|---|
| `exp-hidden-128` | hidden size 128 | **3.003** | **5.218** |
| `exp-lr-2e-3` | learning rate 0.002 | 3.088 | 5.305 |
| `exp-dropout-0.1` | dropout 0.1 | 3.155 | 5.408 |
| `exp-baseline` | none | 3.206 | 5.468 |
| `exp-layers-1` | 1 LSTM layer | 3.150 | 5.472 |
| `exp-layers-3` | 3 LSTM layers | 3.222 | 5.525 |
| `exp-lr-5e-4` | learning rate 0.0005 | 3.392 | 5.701 |
| `exp-hidden-32` | hidden size 32 | 3.408 | 5.812 |
| `exp-dropout-0.3` | dropout 0.3 | 3.443 | 5.859 |

**Selected model:** `exp-hidden-128` (hidden size 128, 2 layers, dropout 0.2, learning
rate 0.001), chosen by validation RMSE only. A larger hidden size and a higher learning
rate helped, a smaller hidden size and heavier dropout hurt, and the number of layers
made little difference. Each setting was run once with one seed, so differences of
about 0.1 may be noise. MLflow screenshots are in `docs/EXPERIMENTS.md`.

`python -m src.evaluate` tests the selected model once on the test split and writes the
plots and report to `reports/` (`--checkpoint checkpoints/selected.pt` works without
MLflow history).

### Test results and comparison with Project 2

Same test period and metrics for all models (µg/m³):

| Model | MAE | MSE | RMSE | R² |
|---|---|---|---|---|
| Persistence (last value) | 4.420 | 51.84 | 7.200 | - |
| Project 2 Linear Regression | 3.350 | 33.06 | 5.750 | 0.970 |
| **Project 3 LSTM** | **2.630** | **21.01** | **4.583** | **0.981** |

![Actual vs predicted PM2.5](reports/actual_vs_predicted.png)

The LSTM beats the Project 2 linear regression on every metric: MAE is about 21% lower,
RMSE about 20% lower and MSE about 36% lower. The gain probably comes from using the
full 24-hour history and non-linear patterns, which was not tested separately. R² is
high for every model because PM2.5 changes slowly from hour to hour. The test error is
lower than the validation error because the test period varies less, not because of
leakage, since the test split was used only once.

## API, integration and deployment (Member 4)

**Deployed app:** https://air-quality-deep-learning-predictio.vercel.app/

The app is a FastAPI service with a web dashboard (Dashboard, Compare cities, Model
performance). It gets the last 24 hours of readings live from Open-Meteo and predicts
the next-hour PM2.5. The LSTM runs with numpy (`app/numpy_model.py`, weights in
`checkpoints/selected_weights.npz`) so the app fits on Vercel without PyTorch. A test
checks that its output matches the PyTorch model.

Run locally:

```
pip install -r requirements-dev.txt
python -m uvicorn app.main:app --reload
```

Then open http://127.0.0.1:8000 (API docs at `/docs`).

API:

| Endpoint | Use |
|---|---|
| GET `/api/health` | Checks that the model is loaded |
| GET `/api/forecast/{city}` | Live next-hour prediction, last 24 hours and backtest. Cities: Lahore, Islamabad, Rawalpindi, Sialkot, Karachi |
| POST `/api/predict` | Prediction from your own 24 hourly readings (timestamp, pm2_5, pm10, carbon_monoxide, nitrogen_dioxide, sulphur_dioxide, ozone) |

Deployment (Vercel): push to GitHub, import the repository in Vercel (FastAPI preset),
deploy. `requirements.txt` holds only what the live app needs. Training tools are in
`requirements-dev.txt`.

Tests: `python -m pytest -q` runs 18 tests (data, valid and invalid API input, model
loading, end-to-end forecast, numpy vs PyTorch). All pass.

Limitations of the app: data comes from Open-Meteo CAMS model estimates, not ground
sensors. The app needs internet, and the first request on Vercel can be slow. The
category shown for an hourly value is approximate, because US AQI bands are defined for
24-hour averages.

## Known limitations

- Each experiment was run once with one random seed.
- Islamabad and Rawalpindi have nearly identical data, so they are not independent.
- MLflow records (`mlruns/`, `mlflow.db`) are local and not in the repository.
- The model predicts one hour ahead and needs the previous 24 hours as input.
