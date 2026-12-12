import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from cmapss import config
from cmapss.data import prepare
from cmapss.models import predict, train_point

torch.set_num_threads(config.THREADS)
fd = config.MONO_SUBSET
out = config.RESULTS / fd
out.mkdir(parents=True, exist_ok=True)
D = prepare(fd)
y = np.minimum(D['raw'], D['cap'])
rows = []
for seed in range(config.MONO_SEEDS):
    for name, (lam, eps) in config.MONO_VARIANTS.items():
        m, vb, ep = train_point(D, lam, eps, seed, config.MONO_EPOCHS)
        pr = predict(m, D['Xte'])
        dd = np.diff(predict(m, D['Xte_seq']))[D['te_pair'][:-1]]
        rows.append(dict(seed=seed, variant=name, best_epoch=ep, val_rmse=vb, test_rmse_capped=float(np.sqrt(np.mean((pr - y) ** 2))),
                         test_rmse_uncapped=float(np.sqrt(np.mean((pr - D['raw']) ** 2))), up_gt0=float((dd > 0).mean()), up_gt05=float((dd > 0.5).mean())))
        print(seed, name, round(rows[-1]['test_rmse_capped'], 3), flush=True)
df = pd.DataFrame(rows)
df.to_csv(out / 'monotonic_runs.csv', index=False)
base = df[df.variant == 'LSTM'].set_index('seed')
summ = []
for v in config.MONO_VARIANTS:
    s = df[df.variant == v].set_index('seed')
    dif = s.test_rmse_capped - base.test_rmse_capped
    p = float(stats.ttest_rel(s.test_rmse_capped, base.test_rmse_capped).pvalue) if v != 'LSTM' else None
    summ.append(dict(variant=v, rmse_mean=float(s.test_rmse_capped.mean()), rmse_sd=float(s.test_rmse_capped.std()), diff_vs_lstm_mean=float(dif.mean()),
                     wins_vs_lstm=int((dif < 0).sum()), paired_p=p, up_gt0_mean=float(s.up_gt0.mean()), up_gt05_mean=float(s.up_gt05.mean())))
pd.DataFrame(summ).to_csv(out / 'monotonic_summary.csv', index=False)
