import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from cmapss import config
from cmapss.baselines import fit_hist_gbm, fit_random_forest, metrics
from cmapss.data import prepare
from cmapss.models import predict, train_cnn

torch.set_num_threads(config.THREADS)
rows = []
for fd in config.SUBSETS:
    D = prepare(fd)
    C = D['cap']
    q = np.load(config.RESULTS / fd / 'preds.npz')
    preds = {'Quantile LSTM ensemble (median)': q['q_te'][:, list(q['taus']).index(0.5)],
             'Random Forest': fit_random_forest(D),
             'Hist Gradient Boosting': fit_hist_gbm(D),
             'CNN (mean of seeds)': np.mean([predict(train_cnn(D, s, config.CNN_EPOCHS), D['Xte'], C) for s in range(config.BASE_SEEDS)], 0).clip(0, C)}
    for name, p in preds.items():
        rows.append(dict(subset=fd, model=name, **metrics(p, D['raw'], C)))
        print(fd, name, round(rows[-1]['rmse_capped'], 2), flush=True)
pd.DataFrame(rows).to_csv(config.RESULTS / 'baselines_comparison.csv', index=False)
