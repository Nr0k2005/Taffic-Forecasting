import io
import json
import os
import tempfile
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from tensorflow import keras

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / 'models' / 'modelGRU_2.keras'
DATA_PATH = BASE_DIR / 'data' / 'newtest.csv'
MAX_GAP = 6


def _strip_unsupported_keys(obj):
    if isinstance(obj, dict):
        obj.pop('input_axes', None)
        obj.pop('output_axes', None)
        obj.pop('quantization_config', None)
        for v in obj.values():
            _strip_unsupported_keys(v)
    elif isinstance(obj, list):
        for item in obj:
            _strip_unsupported_keys(item)


def _load_model_compat(path: Path):
    """Load a .keras model, stripping newer Keras 3.15+ config keys if needed."""
    try:
        return keras.models.load_model(path, compile=False)
    except TypeError:
        with tempfile.TemporaryDirectory() as td:
            tmp_path = os.path.join(td, path.name)
            with zipfile.ZipFile(path, 'r') as zin, zipfile.ZipFile(tmp_path, 'w') as zout:
                for item in zin.infolist():
                    data = zin.read(item.filename)
                    if item.filename == 'config.json':
                        cfg = json.loads(data.decode('utf-8'))
                        _strip_unsupported_keys(cfg)
                        data = json.dumps(cfg).encode('utf-8')
                    zout.writestr(item, data)
            return keras.models.load_model(tmp_path, compile=False)


# Load model, scaler, and test dataset once when the service starts
net = _load_model_compat(MODEL_PATH)
WINDOW, N_FEATURES = net.input_shape[1:3]  # (24, 13)

_sc = json.loads((BASE_DIR / 'models' / 'scaler.json').read_text(encoding='utf-8'))
NUM_COLS = _sc['columns']
TIME_COLS = ['is_weekend', 'hour_sin', 'hour_cos', 'dow_sin', 'dow_cos', 'month_sin', 'month_cos']
COLS = NUM_COLS + TIME_COLS

MIN = np.array(_sc['min'], dtype=float)
MAX = np.array(_sc['max'], dtype=float)
RANGE = MAX - MIN
T_NUM = NUM_COLS.index('traffic_volume')
T = COLS.index('traffic_volume')

# data/newtest.csv already stores MinMax-scaled NUM_COLS alongside engineered TIME_COLS
DF = pd.read_csv(DATA_PATH, index_col='date_time', parse_dates=True)
SCALED_TEST = DF[COLS].to_numpy(dtype=float)
RAW_NUM_TEST = DF[NUM_COLS].to_numpy(dtype=float) * RANGE + MIN
HAS_NA = np.isnan(SCALED_TEST).any(axis=1)

print('Model loaded : %s, input %s, output %s' % (MODEL_PATH.name, net.input_shape, net.output_shape))


def scale_num(a):
    return (np.asarray(a, dtype=float) - MIN) / RANGE


def unscale_num(a):
    return np.asarray(a, dtype=float) * RANGE + MIN


def to_vehicles(v):
    return np.asarray(v, dtype=float) * RANGE[T_NUM] + MIN[T_NUM]


def time_features_for(index: pd.DatetimeIndex) -> np.ndarray:
    """Compute cyclical time features matching PBL2_fixed.ipynb."""
    hour = index.hour.to_numpy(dtype=float)
    dow = index.dayofweek.to_numpy(dtype=float)
    month = index.month.to_numpy(dtype=float)
    is_weekend = (dow >= 5).astype(float)
    return np.column_stack([
        is_weekend,
        np.sin(2 * np.pi * hour / 24.0),
        np.cos(2 * np.pi * hour / 24.0),
        np.sin(2 * np.pi * dow / 7.0),
        np.cos(2 * np.pi * dow / 7.0),
        np.sin(2 * np.pi * month / 12.0),
        np.cos(2 * np.pi * month / 12.0),
    ])


def _predict_batch(X: np.ndarray) -> np.ndarray:
    out = net.predict(X.astype('float32'), verbose=0)
    return out[:, -1, 0] if out.ndim == 3 else out[:, 0]


def _step(window: np.ndarray) -> float:
    out = net(window[None].astype('float32'), training=False).numpy()
    return float(out[0, -1, 0] if out.ndim == 3 else out[0, 0])


# Valid forecast origins: WINDOW consecutive non-NaN hours + a non-NaN next hour
ORIGIN_OK = np.array([
    i >= WINDOW - 1 and i + 1 < len(DF) and not HAS_NA[i - WINDOW + 1:i + 2].any()
    for i in range(len(DF))
])
ORIGINS = DF.index[ORIGIN_OK]


def _metrics():
    idx = np.where(ORIGIN_OK)[0]
    X = np.stack([SCALED_TEST[i - WINDOW + 1:i + 1] for i in idx]).astype('float32')
    y = RAW_NUM_TEST[idx + 1, T_NUM]
    preds = {
        'model': to_vehicles(_predict_batch(X)),
        'naive': RAW_NUM_TEST[idx, T_NUM],
        'moving_avg': np.array([RAW_NUM_TEST[i - WINDOW + 1:i + 1, T_NUM].mean() for i in idx]),
    }
    nz = y > 0
    out = {'n': int(len(idx))}
    for k, p in preds.items():
        e = p - y
        out[k] = {
            'mae': round(float(np.abs(e).mean()), 1),
            'rmse': round(float(np.sqrt((e ** 2).mean())), 1),
            'mape': round(float((np.abs(e[nz]) / y[nz]).mean() * 100), 2),
        }
    return out


METRICS = _metrics()


def _run_forecast(
    ts: pd.Timestamp,
    win_scaled: np.ndarray,
    hist_raw_tv: np.ndarray,
    last_raw_num: np.ndarray,
    horizon: int,
    cond: dict | None = None,
    actuals: list[float | None] | None = None,
):
    future_num = last_raw_num.copy()
    for k, v in (cond or {}).items():
        if k in NUM_COLS:
            future_num[NUM_COLS.index(k)] = v

    ma = float(np.mean(hist_raw_tv))
    naive_val = round(float(hist_raw_tv[-1]), 1)
    win = win_scaled.copy()
    rows = []

    for h in range(1, horizon + 1):
        p_scaled = _step(win)
        next_ts = ts + pd.Timedelta(hours=h)

        # Build next step feature vector: scaled future conditions + predicted traffic + time features at next_ts
        next_num_scaled = scale_num(future_num)
        next_num_scaled[T_NUM] = p_scaled
        next_time = time_features_for(pd.DatetimeIndex([next_ts]))[0]
        next_row = np.concatenate([next_num_scaled, next_time])
        win = np.vstack([win[1:], next_row])

        actual = actuals[h - 1] if actuals is not None else None
        rows.append({
            'time': next_ts.strftime('%Y-%m-%d %H:%M'),
            'model': round(max(float(to_vehicles(p_scaled)), 0.0), 1),
            'naive': naive_val,
            'moving_avg': round(ma, 1),
            'actual': round(float(actual), 1) if actual is not None else None,
        })

    hist_times = pd.date_range(end=ts, periods=WINDOW, freq='h')
    hist = [
        {'time': t.strftime('%Y-%m-%d %H:%M'), 'traffic': round(float(v), 1)}
        for t, v in zip(hist_times, hist_raw_tv)
    ]
    return {
        'history': hist,
        'forecast': rows,
        'conditions': {c: round(float(future_num[NUM_COLS.index(c)]), 3) for c in NUM_COLS if c != 'traffic_volume'},
    }


def forecast(ts: pd.Timestamp, horizon: int, cond: dict | None = None):
    if ts not in DF.index or not ORIGIN_OK[DF.index.get_loc(ts)]:
        raise ValueError('ช่วงเวลานี้อยู่นอกชุดทดสอบ หรือข้อมูล %d ชั่วโมงก่อนหน้าไม่ต่อเนื่อง' % WINDOW)
    i = DF.index.get_loc(ts)
    win_scaled = SCALED_TEST[i - WINDOW + 1:i + 1]
    hist_raw_tv = RAW_NUM_TEST[i - WINDOW + 1:i + 1, T_NUM]
    last_raw_num = RAW_NUM_TEST[i].copy()
    actuals = [
        float(RAW_NUM_TEST[i + h, T_NUM])
        if (i + h < len(DF) and not HAS_NA[i + 1:i + h + 1].any())
        else None
        for h in range(1, horizon + 1)
    ]
    return _run_forecast(ts, win_scaled, hist_raw_tv, last_raw_num, horizon, cond, actuals)


def preprocess_dataframe(raw_df: pd.DataFrame) -> pd.DataFrame:
    """Apply the exact PBL2_fixed.ipynb preprocessing pipeline to raw hourly/irregular data."""
    df = raw_df.copy()
    if 'date_time' not in df.columns:
        raise ValueError('ข้อมูลต้องมีคอลัมน์ date_time')
    df['date_time'] = pd.to_datetime(df['date_time'])
    df = df.sort_values('date_time').reset_index(drop=True)

    # Temperature: accept either Kelvin ('temp') or Celsius ('temp_c')
    if 'temp' not in df.columns:
        if 'temp_c' in df.columns:
            df['temp'] = pd.to_numeric(df['temp_c'], errors='coerce') + 273.15
        else:
            raise ValueError('ข้อมูลต้องมีคอลัมน์ temp (Kelvin) หรือ temp_c (°C)')
    else:
        df['temp'] = pd.to_numeric(df['temp'], errors='coerce')

    for col in ('rain_1h', 'snow_1h', 'clouds_all', 'traffic_volume'):
        if col not in df.columns:
            raise ValueError(f'ข้อมูลต้องมีคอลัมน์ {col}')
        df[col] = pd.to_numeric(df[col], errors='coerce')

    # Holiday flag before aggregation (same logic as PBL2_fixed.ipynb)
    if 'is_holiday' in df.columns:
        df['holiday_flag'] = (pd.to_numeric(df['is_holiday'], errors='coerce').fillna(0) > 0).astype(int)
    elif 'holiday_flag' in df.columns:
        df['holiday_flag'] = (pd.to_numeric(df['holiday_flag'], errors='coerce').fillna(0) > 0).astype(int)
    elif 'holiday' in df.columns:
        hol = df['holiday'].fillna('None').astype(str).str.strip()
        df['holiday_flag'] = ((hol != 'None') & (hol != '')).astype(int)
    else:
        df['holiday_flag'] = 0

    agg = {
        'temp': 'mean',
        'rain_1h': 'mean',
        'snow_1h': 'mean',
        'clouds_all': 'mean',
        'traffic_volume': 'mean',
        'holiday_flag': 'max',
    }
    df = df.groupby('date_time').agg(agg).asfreq('h')

    # Remove outliers BEFORE short-gap interpolation
    df.loc[df['temp'] < 200, 'temp'] = np.nan
    df.loc[df['rain_1h'] > 500, 'rain_1h'] = np.nan

    interp_cols = ['temp', 'rain_1h', 'snow_1h', 'clouds_all', 'traffic_volume']
    is_na = df[interp_cols].isna()
    if is_na.any().any():
        filled = df[interp_cols].interpolate(method='time', limit_area='inside')
        for c in interp_cols:
            run_id = (~is_na[c]).cumsum()
            run_len = is_na[c].groupby(run_id).transform('sum')
            short = is_na[c] & (run_len <= MAX_GAP)
            df.loc[short, c] = filled.loc[short, c]

    df['holiday_flag'] = df['holiday_flag'].fillna(0)
    df['temp_c'] = df['temp'] - 273.15
    df['is_holiday'] = df.groupby(df.index.date)['holiday_flag'].transform('max').astype(int)

    time_feats = time_features_for(df.index)
    for idx_col, col_name in enumerate(TIME_COLS):
        df[col_name] = time_feats[:, idx_col]

    return df


def forecast_custom(ts: pd.Timestamp, history_rows: list[dict], horizon: int, cond: dict | None = None):
    """Forecast from 24 user-supplied hourly records without referencing the test set."""
    if len(history_rows) != WINDOW:
        raise ValueError(f'ต้องระบุข้อมูลย้อนหลัง {WINDOW} ชั่วโมง (ได้รับ {len(history_rows)} แถว)')

    expected_times = pd.date_range(end=ts, periods=WINDOW, freq='h')
    df_in = pd.DataFrame(history_rows)
    if 'date_time' not in df_in.columns:
        df_in['date_time'] = expected_times
    else:
        df_in['date_time'] = pd.to_datetime(df_in['date_time'])

    df = preprocess_dataframe(df_in)
    if len(df) < WINDOW or ts not in df.index:
        raise ValueError(f'ข้อมูลย้อนหลัง {WINDOW} ชั่วโมงต้องเรียงต่อเนื่องถึงเวลา {ts.strftime("%Y-%m-%d %H:%M")}')

    win_df = df.loc[expected_times[0]:ts]
    if len(win_df) != WINDOW or win_df[COLS].isna().any().any():
        raise ValueError('ข้อมูลย้อนหลัง 24 ชั่วโมงยังมีค่าว่างหรือช่วงขาดหายเกิน 6 ชั่วโมง')

    raw_num = win_df[NUM_COLS].to_numpy(dtype=float)
    win_scaled = np.hstack([scale_num(raw_num), win_df[TIME_COLS].to_numpy(dtype=float)])
    return _run_forecast(ts, win_scaled, raw_num[:, T_NUM], raw_num[-1].copy(), horizon, cond, actuals=None)


def forecast_csv(csv_text: str, ts: pd.Timestamp | None, horizon: int, cond: dict | None = None):
    """Preprocess raw CSV (same format as Metro_Interstate_Traffic_Volume.csv) and forecast."""
    if not csv_text or not csv_text.strip():
        raise ValueError('กรุณาวางข้อมูล CSV หรือเลือกไฟล์ CSV ก่อนพยากรณ์')
    try:
        raw_df = pd.read_csv(io.StringIO(csv_text), keep_default_na=False)
    except Exception as e:
        raise ValueError(f'อ่านไฟล์ CSV ไม่สำเร็จ: {e}')

    df = preprocess_dataframe(raw_df)
    if len(df) < WINDOW:
        raise ValueError(f'หลังประมวลผลรายชั่วโมงแล้วมีข้อมูลเพียง {len(df)} ชั่วโมง (ต้องการอย่างน้อย {WINDOW} ชั่วโมง)')

    target_ts = ts if ts is not None else df.index[-1]
    if target_ts not in df.index:
        raise ValueError(f'ไม่พบเวลา {target_ts.strftime("%Y-%m-%d %H:%M")} ในข้อมูล CSV ที่ป้อน')

    i = df.index.get_loc(target_ts)
    if i < WINDOW - 1:
        raise ValueError(f'เวลา {target_ts.strftime("%Y-%m-%d %H:%M")} มีข้อมูลย้อนหลังไม่ครบ {WINDOW} ชั่วโมง')

    win_df = df.iloc[i - WINDOW + 1:i + 1]
    if win_df[COLS].isna().any().any():
        raise ValueError('ช่วง 24 ชั่วโมงก่อนหน้ามีค่าผิดปกติหรือช่วงขาดหายเกิน 6 ชั่วโมง')

    raw_num = win_df[NUM_COLS].to_numpy(dtype=float)
    win_scaled = np.hstack([scale_num(raw_num), win_df[TIME_COLS].to_numpy(dtype=float)])
    actuals = [
        float(df.iloc[i + h][NUM_COLS[T_NUM]])
        if (i + h < len(df) and not df.iloc[i + h][COLS].isna().any())
        else None
        for h in range(1, horizon + 1)
    ]
    return _run_forecast(target_ts, win_scaled, raw_num[:, T_NUM], raw_num[-1].copy(), horizon, cond, actuals=actuals)
