import sys
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
warnings.filterwarnings('ignore')

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import GroupKFold

from ncmapss.config import SUFFIX
RES = Path(__file__).resolve().parent / 'results'
RES.mkdir(exist_ok=True)
from ncmapss.tables import load
from experiments.lib.prob import TAUS, evaluate

C = 60
d, feat = load()
d['t'] = d.cycle
d['y'] = d.rul.clip(upper=C)
X = feat + ['t']
dev, te = d[d.split == 'dev'].reset_index(drop=True), d[d.split == 'test'].reset_index(drop=True)


def fit(A, y, tau):
    return HistGradientBoostingRegressor(loss='quantile', quantile=float(tau), max_depth=4, learning_rate=0.06, max_iter=200, random_state=0).fit(A, y)


def qpred(models, A):
    return np.sort(np.column_stack([m.predict(A) for m in models]), 1)


oof = np.zeros((len(dev), len(TAUS)))
for a, b in GroupKFold(5).split(dev, groups=dev.uid):
    ms = [fit(dev.loc[a, X], dev.y[a], t) for t in TAUS]
    oof[b] = qpred(ms, dev.loc[b, X])
full = [fit(dev[X], dev.y, t) for t in TAUS]
qte_all = qpred(full, te[X])
evaluate(dev, te, oof, qte_all, RES / f'probabilistic{SUFFIX}.json')
