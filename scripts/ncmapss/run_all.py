import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
for s in ['02_fault_patterns.py', '03_fault_groups.py', '04_rul.py', '05_early_diagnosis.py']:
    subprocess.run([sys.executable, str(HERE / s)], check=True)
