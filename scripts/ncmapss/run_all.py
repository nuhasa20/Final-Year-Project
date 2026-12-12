import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
for s in ('02_final_system.py', '03_fleet_decision.py'):
    subprocess.run([sys.executable, str(HERE / s)], check=True)
