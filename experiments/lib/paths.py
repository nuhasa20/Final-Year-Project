from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / 'experiments' / 'results'
RES.mkdir(parents=True, exist_ok=True)
