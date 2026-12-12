import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / 'results' / 'ncmapss'
XV = os.environ.get('FAULTKIT_XV') == '1'
EXTRA = os.environ.get('FAULTKIT_EXTRA') == '1'
SUFFIX = ('_xv' if XV else '') + ('_extra' if EXTRA else '')
