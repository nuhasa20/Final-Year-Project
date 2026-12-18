import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
VARIANTS = ({'FAULTKIT_XV': '0'}, {'FAULTKIT_XV': '1'})

LIGHT = ['01_fault_patterns/run.py', '02_fault_groups/run.py', '03_rul/run.py', '04_early_diagnosis/run.py', '05_rul_uncapped/run.py',
         '06_fingerprint/run.py', '08_probabilistic/run.py', '12_hgb_diagnosis/run.py', '13_gated_diagnosis/run.py', '14_gate_threshold/run.py', '15_cost_sensitivity/run.py']
EXTRA = ['07_improvements/run.py']
LSTM_GRID = [dict(LSTM_W=str(w), LSTM_HID=str(h), LSTM_SEEDS='5', LSTM_WD='0.0001', LSTM_TAG=f'_w{w}_h{h}') for w in (3, 5, 10, 20, 30) for h in (32, 64)]


def run(script, env):
    subprocess.run([sys.executable, str(HERE / script)], check=True, env={**os.environ, **env})


def light():
    for v in VARIANTS:
        for s in LIGHT:
            run(s, v)
        for s in EXTRA:
            run(s, {**v, 'FAULTKIT_EXTRA': '1'})


def heavy():
    for v in VARIANTS:
        for g in LSTM_GRID:
            run('09_lstm/run.py', {**v, **g})
    run('10_raw_cnn/extract.py', {})
    for v in VARIANTS:
        run('10_raw_cnn/train.py', {'RAW_XV': v['FAULTKIT_XV']})
    run('11_transfer/run.py', {})


if __name__ == '__main__':
    {'light': light, 'heavy': heavy}[sys.argv[1]]()
