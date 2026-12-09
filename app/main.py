import time
from pathlib import Path
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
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

@app.get('/')
def home():
    return FileResponse(STATIC_DIR / 'index.html')

@app.get('/health')
def health():
    return {'status': 'ok', 'model': model.MODEL_PATH.name}

@app.get('/info')
def info():
    return {'model': model.MODEL_PATH.name, 'window': model.WINDOW, 'features': model.COLS,
            'first_origin': model.ORIGINS[0].strftime('%Y-%m-%d %H:%M'),
            'last_origin': model.ORIGINS[-1].strftime('%Y-%m-%d %H:%M')}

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
