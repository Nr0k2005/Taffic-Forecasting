import time
from pathlib import Path
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field, model_validator
from app import model

STATIC_DIR = Path(__file__).resolve().parent / 'static'
app = FastAPI(title='I-94 Traffic Volume Forecaster')


class Conditions(BaseModel):
    temp_c: float | None = Field(None, ge=-40, le=45)
    rain_1h: float | None = Field(None, ge=0, le=100)
    snow_1h: float | None = Field(None, ge=0, le=5)
    clouds_all: float | None = Field(None, ge=0, le=100)
    is_holiday: int | None = Field(None, ge=0, le=1)


class PredictRequest(BaseModel):
    datetime: str = Field(..., description='Last known hour, e.g. 2018-05-14 08:00')
    horizon: int = Field(1, ge=1, le=24)
    conditions: Conditions | None = None


class HourlyPoint(BaseModel):
    date_time: str | None = None
    temp_c: float | None = Field(None, ge=-60, le=60)
    temp: float | None = Field(None, ge=200, le=340)
    rain_1h: float = Field(0.0, ge=0, le=500)
    snow_1h: float = Field(0.0, ge=0, le=50)
    clouds_all: float = Field(0.0, ge=0, le=100)
    traffic_volume: float = Field(..., ge=0, le=20000)
    is_holiday: int = Field(0, ge=0, le=1)

    @model_validator(mode='after')
    def check_temp(self):
        if self.temp_c is None and self.temp is None:
            raise ValueError('ต้องระบุ temp_c (°C) หรือ temp (Kelvin)')
        return self


class CustomPredictRequest(BaseModel):
    datetime: str = Field(..., description='Last known hour, e.g. 2026-12-10 00:00')
    horizon: int = Field(1, ge=1, le=24)
    history: list[HourlyPoint]
    conditions: Conditions | None = None


class CsvPredictRequest(BaseModel):
    csv_text: str = Field(..., description='Raw CSV content matching notebook preprocessing schema')
    datetime: str | None = Field(None, description='Optional target origin YYYY-MM-DD HH:MM (defaults to latest row)')
    horizon: int = Field(1, ge=1, le=24)
    conditions: Conditions | None = None


@app.get('/')
def home():
    return FileResponse(STATIC_DIR / 'index.html')


@app.get('/health')
def health():
    return {'status': 'ok', 'model': model.MODEL_PATH.name, 'dataset': model.DATA_PATH.name}


@app.get('/info')
def info():
    return {
        'model': model.MODEL_PATH.name,
        'model_type': 'GRU',
        'dataset': model.DATA_PATH.name,
        'window': model.WINDOW,
        'n_features': model.N_FEATURES,
        'features': model.COLS,
        'first_origin': model.ORIGINS[0].strftime('%Y-%m-%d %H:%M'),
        'last_origin': model.ORIGINS[-1].strftime('%Y-%m-%d %H:%M'),
    }


@app.get('/metrics')
def metrics():
    return model.METRICS


@app.post('/predict')
def predict(req: PredictRequest):
    try:
        ts = pd.Timestamp(req.datetime)
    except ValueError:
        raise HTTPException(status_code=400, detail='รูปแบบวันเวลาไม่ถูกต้อง ใช้ YYYY-MM-DD HH:MM')
    cond = req.conditions.model_dump(exclude_none=True) if req.conditions else None
    start = time.time()
    try:
        result = model.forecast(ts, req.horizon, cond)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    result['time_ms'] = round((time.time() - start) * 1000)
    return result


@app.post('/predict/custom')
def predict_custom(req: CustomPredictRequest):
    try:
        ts = pd.Timestamp(req.datetime).floor('h')
    except ValueError:
        raise HTTPException(status_code=400, detail='รูปแบบวันเวลาไม่ถูกต้อง ใช้ YYYY-MM-DD HH:MM')
    cond = req.conditions.model_dump(exclude_none=True) if req.conditions else None
    history_rows = [row.model_dump(exclude_none=True) for row in req.history]
    start = time.time()
    try:
        result = model.forecast_custom(ts, history_rows, req.horizon, cond)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    result['time_ms'] = round((time.time() - start) * 1000)
    return result


@app.post('/predict/csv')
def predict_csv(req: CsvPredictRequest):
    ts = None
    if req.datetime and req.datetime.strip():
        try:
            ts = pd.Timestamp(req.datetime).floor('h')
        except ValueError:
            raise HTTPException(status_code=400, detail='รูปแบบวันเวลาไม่ถูกต้อง ใช้ YYYY-MM-DD HH:MM')
    cond = req.conditions.model_dump(exclude_none=True) if req.conditions else None
    start = time.time()
    try:
        result = model.forecast_csv(req.csv_text, ts, req.horizon, cond)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    result['time_ms'] = round((time.time() - start) * 1000)
    return result
