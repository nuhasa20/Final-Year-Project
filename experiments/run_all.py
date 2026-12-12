import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SCRIPTS = HERE / 'scripts'
VARIANTS = ({'FAULTKIT_XV': '0'}, {'FAULTKIT_XV': '1'})

LIGHT = ['02_fault_patterns.py', '03_fault_groups.py', '04_rul.py', '05_early_diagnosis.py', '06_rul_uncapped.py', '07_fingerprint.py',
         '09_probabilistic.py', '14_hgb_diagnosis.py', '15_gated_diagnosis.py']
EXTRA = ['08_improvements.py']
LSTM_GRID = [dict(LSTM_W=str(w), LSTM_HID=str(h), LSTM_SEEDS='5', LSTM_WD='0.0001', LSTM_TAG=f'_w{w}_h{h}') for w in (5, 10, 20, 30) for h in (32, 64)]


def run(script, env):
    subprocess.run([sys.executable, str(SCRIPTS / script)], check=True, env={**os.environ, **env})


def light():
    for v in VARIANTS:
        for s in LIGHT:
            run(s, v)
        for s in EXTRA:
            run(s, {**v, 'FAULTKIT_EXTRA': '1'})


def heavy():
    for v in VARIANTS:
        for g in LSTM_GRID:
            run('10_lstm.py', {**v, **g})
    run('11_raw_extract.py', {})
    for v in VARIANTS:
        run('12_raw_cnn.py', {'RAW_XV': v['FAULTKIT_XV']})
    run('13_transfer.py', {})


if __name__ == '__main__':
    {'light': light, 'heavy': heavy}[sys.argv[1]]()
