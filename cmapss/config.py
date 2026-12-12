from pathlib import Path

from common.config import CAP_FACTORS, COST_FAIL, COST_MAIN, MAIN_CAP_FACTOR, MARGIN_GRID, SLOT_STEP, TAUS

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / 'data' / 'cmapss'
RESULTS = ROOT / 'results' / 'cmapss'
SUBSETS = ['FD001', 'FD002', 'FD003', 'FD004']
THREADS = 2

CAP = 125
WINDOW = 30
STRIDE = 3
SPLIT_SEED = 0
CAL_FRAC = 0.16
VAL_PER_UNIT = 5
CAL_PER_UNIT = 8
REGIMES = {'FD001': 1, 'FD002': 6, 'FD003': 1, 'FD004': 6}

Q_SEEDS = 5
Q_EPOCHS = 25
Q_HIDDEN = 64

FIXED_GRID = list(range(0, CAP + 1, 2))

MONO_SUBSET = 'FD004'
MONO_SEEDS = 5
MONO_EPOCHS = 20
MONO_VARIANTS = {'LSTM': (0.0, 0.0), 'PI_eps0.5_lam1': (1.0, 0.5), 'PI_eps0_lam1': (1.0, 0.0), 'PI_eps0_lam5': (5.0, 0.0)}

BASE_SEEDS = 3
CNN_EPOCHS = 30
