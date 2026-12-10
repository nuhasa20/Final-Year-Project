from pathlib import Path

ROOT = Path(__file__).resolve().parent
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

TAUS = [0.02, 0.05, 0.1, 0.2, 0.35, 0.5, 0.65, 0.8, 0.9, 0.95]
Q_SEEDS = 5
Q_EPOCHS = 25
Q_HIDDEN = 64

COST_FAIL = [25, 50, 100, 200, 400]
COST_MAIN = 100
SLOT_STEP = 5
CAP_FACTORS = (1.05, 1.25, 1.7, 2.5)
MAIN_CAP_FACTOR = 1.25
MARGIN_GRID = list(range(0, 61, 2))
FIXED_GRID = list(range(0, CAP + 1, 2))

MONO_SUBSET = 'FD004'
MONO_SEEDS = 5
MONO_EPOCHS = 20
MONO_VARIANTS = {'LSTM': (0.0, 0.0), 'PI_eps0.5_lam1': (1.0, 0.5), 'PI_eps0_lam1': (1.0, 0.0), 'PI_eps0_lam5': (5.0, 0.0)}

BASE_SEEDS = 3
CNN_EPOCHS = 30
