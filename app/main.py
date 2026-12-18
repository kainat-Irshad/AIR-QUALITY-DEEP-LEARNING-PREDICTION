import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel

from src.data.config import CITIES, POLLUTANTS, ROOT
from src.data.preprocessing import inverse_target, load_scaler, make_inference_window
from app.numpy_model import NumpyLSTM

COORDS = {"Lahore": (31.5204, 74.3587), "Islamabad": (33.6844, 73.0479),
          "Rawalpindi": (33.5651, 73.0169), "Sialkot": (32.4945, 74.5229),
          "Karachi": (24.8607, 67.0011)}
URL = "https://air-quality-api.open-meteo.com/v1/air-quality"

app = FastAPI(title="AirCast Pakistan")
model = NumpyLSTM(ROOT / "checkpoints" / "selected_weights.npz")
scaler = load_scaler()
_cache = {}


def predict(history, city):
    y = model(make_inference_window(history, city, scaler)).ravel()
    return float(inverse_target(y, scaler)[0])


def fetch_history(city, max_age=600):
    """Completed hours only (Pakistan time). Cached for 10 minutes."""
    hit = _cache.get(city)
    if hit and time.time() - hit[0] < max_age:
        return hit[1]
    lat, lon = COORDS[city]
    r = httpx.get(URL, timeout=15, params={
        "latitude": lat, "longitude": lon, "hourly": ",".join(POLLUTANTS),
        "past_days": 3, "forecast_days": 1, "timezone": "Asia/Karachi"})
    r.raise_for_status()
    df = pd.DataFrame(r.json()["hourly"]).rename(columns={"time": "timestamp"})
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    now = pd.Timestamp.now(tz="Asia/Karachi").tz_localize(None)
    df = df[df["timestamp"] <= now].reset_index(drop=True)
    _cache[city] = (time.time(), df)
    return df


def warm(city):
    try:
        fetch_history(city, max_age=0)
    except Exception as e:  # keep running; the request path reports errors
        print(f"Could not preload {city}: {e}")


def keep_warm():
    """Download all cities together, and again before the cache expires."""
    while True:
        with ThreadPoolExecutor(len(CITIES)) as pool:
            list(pool.map(warm, CITIES))
        time.sleep(540)


@app.on_event("startup")
def start_preload():
    if os.environ.get("VERCEL"):  # serverless: no background threads
        return
    threading.Thread(target=keep_warm, daemon=True).start()


def num(v):
    return None if pd.isna(v) else round(float(v), 1)


@app.get("/")
def home():
    return FileResponse(Path(__file__).parent / "static" / "index.html")


@app.get("/api/health")
def health():
    return {"status": "ok", "model_loaded": True, "hidden_size": model.hidden_size}


@app.get("/api/forecast/{city}")
def forecast(city: str, fresh: bool = False):
    city = city.title()
    if city not in CITIES:
        raise HTTPException(404, f"City must be one of {CITIES}")
    try:
        df = fetch_history(city, 0) if fresh else fetch_history(city)
        value = predict(df, city)
    except (httpx.HTTPError, KeyError):
        raise HTTPException(502, "Could not get data from Open-Meteo. Try again shortly.")
    except ValueError as e:
        raise HTTPException(503, f"Live data is not usable: {e}")
    backtest = []
    for i in range(max(24, len(df) - 24), len(df)):
        try:
            p = predict(df.iloc[i - 24:i], city)
        except ValueError:
            continue
        backtest.append({"actual": num(df["pm2_5"].iloc[i]), "predicted": round(p, 1)})
    last = df.tail(24)
    return {
        "city": city, "prediction": round(value, 1),
        "target_time": (df["timestamp"].iloc[-1] + pd.Timedelta("1h")).isoformat(),
        "data_time": df["timestamp"].iloc[-1].isoformat(),
        "history": [{"time": row["timestamp"].isoformat(),
                     **{p: num(row[p]) for p in POLLUTANTS}} for _, row in last.iterrows()],
        "backtest": backtest,
    }


class Reading(BaseModel):
    timestamp: str
    pm2_5: float | None
    pm10: float | None
    carbon_monoxide: float | None
    nitrogen_dioxide: float | None
    sulphur_dioxide: float | None
    ozone: float | None


class PredictRequest(BaseModel):
    city: str
    readings: list[Reading]


@app.post("/api/predict")
def predict_manual(req: PredictRequest):
    try:
        history = pd.DataFrame([r.model_dump() for r in req.readings],
                               columns=list(Reading.model_fields))
        return {"prediction": round(predict(history, req.city), 1), "unit": "µg/m³"}
    except ValueError as e:
        raise HTTPException(422, str(e))
