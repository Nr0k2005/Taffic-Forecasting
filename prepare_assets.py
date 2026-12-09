"""Build data/test_series.csv and models/scaler.json from the raw CSV.
Run once:  python prepare_assets.py
Replace scaler.json with your own training scaler if it differs (see README in the report)."""
import json
import numpy as np, pandas as pd

COLS = ['temp_c', 'rain_1h', 'snow_1h', 'clouds_all', 'traffic_volume', 'is_holiday']  # same order as the notebook
NUM = ['temp', 'rain_1h', 'snow_1h', 'clouds_all', 'traffic_volume']
raw = pd.read_csv('Metro_Interstate_Traffic_Volume.csv', keep_default_na=False, na_values=[])
raw['date_time'] = pd.to_datetime(raw['date_time'])
d = raw.sort_values('date_time').groupby('date_time').agg(
    {**{c: 'mean' for c in NUM}, 'holiday': lambda x: (x != 'None').any()})
d.loc[d['temp'] < 200, 'temp'] = np.nan
d.loc[d['rain_1h'] > 500, 'rain_1h'] = np.nan
d.loc[d['traffic_volume'] == 0, 'traffic_volume'] = np.nan
hol = set(d.index[d['holiday']].date)

s = d.reindex(pd.date_range(d.index.min(), d.index.max(), freq='h')).loc['2015-06-30 22:00':]
na = s['traffic_volume'].isna()
run = na.groupby((na != na.shift()).cumsum()).transform('sum')
s['valid'] = ~(na & (run > 6))                     # gaps > 6 h are not trusted
s[NUM] = s[NUM].interpolate(method='time')
s['temp_c'] = s['temp'] - 273.15
s['is_holiday'] = [int(x in hol) for x in s.index.date]

n = len(s)
train = s.iloc[:int(n * .70)]
json.dump({'columns': COLS, 'min': train[COLS].min().tolist(), 'max': train[COLS].max().tolist()},
          open('models/scaler.json', 'w'), indent=1)
test = s.iloc[int(n * .85) - 5:]                   # + 5 h of history before the test period
test[COLS + ['valid']].round(3).to_csv('data/test_series.csv', index_label='date_time')
print('train rows', len(train), '| test rows', len(test), test.index[0], '->', test.index[-1])
