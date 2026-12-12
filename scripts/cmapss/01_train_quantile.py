import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from cmapss import config
from cmapss.data import prepare
from cmapss.models import train_quantile_ensemble

torch.set_num_threads(config.THREADS)
for fd in config.SUBSETS:
    out = config.RESULTS / fd
    out.mkdir(parents=True, exist_ok=True)
    D = prepare(fd)
    print(fd, D['split'], len(D['Xtr']), flush=True)
    ens, seed_te, info = train_quantile_ensemble(D, list(range(config.Q_SEEDS)), config.Q_EPOCHS, config.Q_HIDDEN, log=lambda r: print(' ', r, flush=True))
    np.savez(out / 'preds.npz', taus=np.array(config.TAUS), q_cal=ens['cal'], y_cal=D['yc'], q_te=ens['te'], raw=D['raw'], units=D['ute'],
             test_len=D['test_len'], seed_q_te=seed_te, cap=D['cap'])
    json.dump(info, open(out / 'train_info.json', 'w'), indent=1)
