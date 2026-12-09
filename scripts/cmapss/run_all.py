import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
for s in ['01_train_quantile.py', '02_calibrate_decide.py', '03_monotonic_experiment.py', '04_baselines.py', '05_summary.py']:
    subprocess.run([sys.executable, str(ROOT / 'scripts' / 'cmapss' / s)], check=True)
