import json
from pathlib import Path
import numpy as np
import pandas as pd
from tensorflow import keras

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / 'models' / 'custom_model.keras'

# Load everything once when the service starts
net = keras.models.load_model(MODEL_PATH, compile=False)
WINDOW, N_FEATURES = net.input_shape[1:3]                      # (6, 6)
_sc = json.loads((BASE_DIR / 'models' / 'scaler.json').read_text())
COLS = _sc['columns']
MIN, MAX = np.array(_sc['min']), np.array(_sc['max'])
T = COLS.index('traffic_volume')
DF = pd.read_csv(BASE_DIR / 'data' / 'test_series.csv', index_col=0, parse_dates=True)
RAW, VALID = DF[COLS].to_numpy(float), DF['valid'].to_numpy(bool)
print('Model loaded : %s, input %s, output %s' % (MODEL_PATH.name, net.input_shape, net.output_shape))

def scale(a):
    return (a - MIN) / (MAX - MIN)

def to_vehicles(v):
    return v * (MAX[T] - MIN[T]) + MIN[T]

def _step(window):
    # The LSTM uses return_sequences=True, so the output is (batch, WINDOW, 1).
    # The forecast is the value at the LAST time step.
    return float(net(window[None].astype('float32'), training=False).numpy()[0, -1, 0])

# Valid forecast origins: WINDOW consecutive trusted hours + a trusted next hour
ORIGIN_OK = np.array([i >= WINDOW - 1 and i + 1 < len(DF) and VALID[i - WINDOW + 1:i + 2].all()
                      for i in range(len(DF))])
ORIGINS = DF.index[ORIGIN_OK]

def _metrics():
    idx = np.where(ORIGIN_OK)[0]
    X = np.stack([scale(RAW[i - WINDOW + 1:i + 1]) for i in idx]).astype('float32')
    y = RAW[idx + 1, T]
    preds = {'model': to_vehicles(net.predict(X, verbose=0)[:, -1, 0]),
             'naive': RAW[idx, T],
             'moving_avg': np.array([RAW[i - WINDOW + 1:i + 1, T].mean() for i in idx])}
    out = {'n': int(len(idx))}
    for k, p in preds.items():
        e = p - y
        out[k] = {'mae': round(float(np.abs(e).mean()), 1), 'rmse': round(float(np.sqrt((e ** 2).mean())), 1),
                  'mape': round(float(np.abs(e / y).mean() * 100), 2)}
    return out

METRICS = _metrics()

def forecast(ts, horizon, cond=None):
    if ts not in DF.index or not ORIGIN_OK[DF.index.get_loc(ts)]:
        raise ValueError('ช่วงเวลานี้อยู่นอกชุดทดสอบ หรือข้อมูล %d ชั่วโมงก่อนหน้าไม่ต่อเนื่อง' % WINDOW)
    i = DF.index.get_loc(ts)
    win = scale(RAW[i - WINDOW + 1:i + 1])
    future = RAW[i].copy()                                      # default: hold the last observed conditions
    for k, v in (cond or {}).items():
        future[COLS.index(k)] = v
    ma = float(RAW[i - WINDOW + 1:i + 1, T].mean())
    rows = []
    for h in range(1, horizon + 1):
        p = _step(win)                                          # recursive: feed the prediction back in
        row = scale(future)
        row[T] = p
        win = np.vstack([win[1:], row])
        j = i + h
        actual = float(RAW[j, T]) if j < len(DF) and VALID[i + 1:j + 1].all() else None
        rows.append({'time': (ts + pd.Timedelta(hours=h)).strftime('%Y-%m-%d %H:%M'),
                     'model': round(max(float(to_vehicles(p)), 0), 1), 'naive': round(float(RAW[i, T]), 1),
                     'moving_avg': round(ma, 1), 'actual': actual})
    hist = [{'time': t.strftime('%Y-%m-%d %H:%M'), 'traffic': round(float(v), 1)}
            for t, v in zip(DF.index[i - WINDOW + 1:i + 1], RAW[i - WINDOW + 1:i + 1, T])]
    return {'history': hist, 'forecast': rows,
            'conditions': {c: float(future[COLS.index(c)]) for c in COLS if c != 'traffic_volume'}}
