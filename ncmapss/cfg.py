import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / 'data' / 'ncmapss'
OUT = ROOT / 'results' / 'NCMAPSS'


def _e(name, default, cast=int):
    return cast(os.environ.get(name, default))


H5_NAME = os.environ.get('NC_H5', 'N-CMAPSS_DS02-006.h5')
SUBSAMPLE = _e('NC_SUBSAMPLE', 10)   # keep every k-th 1Hz sample before aggregating per flight cycle
WINDOW = _e('NC_WINDOW', 20)         # window length in flight cycles
CAP = _e('NC_CAP', 60)               # RUL cap (cycles)
HORIZON = _e('NC_HORIZON', 15)       # "failure imminent" = RUL <= HORIZON cycles
SEEDS = _e('NC_SEEDS', 3)
EPOCHS = _e('NC_EPOCHS', 30)
HIDDEN = _e('NC_HIDDEN', 64)
BATCH = 256
LR = 1e-3
VAL_UNITS = _e('NC_VAL_UNITS', 1)
SPLIT_SEED = 0
THREADS = _e('NC_THREADS', 2)
CLS_WEIGHT = 0.5
