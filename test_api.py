import requests
BASE = 'http://127.0.0.1:8000'
info = requests.get(BASE + '/info').json()
print('window', info['window'], '| origins', info['first_origin'], '->', info['last_origin'])
for dt in ('2018-03-12 07:00', '2018-03-12 17:00', '2018-03-17 12:00'):
    r = requests.post(BASE + '/predict', json={'datetime': dt, 'horizon': 3}).json()
    for f in r['forecast']:
        print('%s  model %7.0f  naive %7.0f  actual %s' % (f['time'], f['model'], f['naive'], f['actual']))
print(requests.get(BASE + '/metrics').json())
