import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import GroupKFold

from ncmapss.config import SUFFIX
RES = Path(__file__).resolve().parent / 'results'
RES.mkdir(exist_ok=True)
from ncmapss.tables import load

CAP, ALPHA = 60, 0.1

d, feat = load()
d['t'] = d.cycle
d['y'] = d.rul.clip(upper=CAP)


def score(err):
    return float(np.sum(np.where(err < 0, np.exp(-err / 13) - 1, np.exp(err / 10) - 1)))


def metrics(y, p):
    e = p - y
    return dict(rmse=float(np.sqrt(np.mean(e ** 2))), mae=float(np.mean(np.abs(e))), nasa_score_per_row=score(e) / len(e))


def fit_predict(tr, te, cols, cal_frac=0.25, seed=0):
    units = tr.uid.unique()
    rng = np.random.default_rng(seed)
    cal_u = set(rng.choice(units, max(2, int(len(units) * cal_frac)), replace=False))
    fit, cal = tr[~tr.uid.isin(cal_u)], tr[tr.uid.isin(cal_u)]
    m = HistGradientBoostingRegressor(max_depth=4, learning_rate=0.06, max_iter=250, random_state=seed).fit(fit[cols], fit.y)
    q = float(np.quantile(np.abs(cal.y - m.predict(cal[cols])), 1 - ALPHA))
    p = np.clip(m.predict(te[cols]), 0, CAP)
    return p, q


R = {}
tr, te = d[d.split == 'dev'], d[d.split == 'test']
for name, cols in (('sensors_plus_cycle', feat + ['t']), ('cycle_only', ['t'])):
    p, q = fit_predict(tr, te, cols)
    m = metrics(te.y.to_numpy(), p)
    m['conformal_90_coverage'] = float(np.mean(np.abs(te.y.to_numpy() - p) <= q))
    m['interval_half_width'] = q
    R['official_' + name] = m
R['official_constant_mean'] = metrics(te.y.to_numpy(), np.full(len(te), tr.y.mean()))
R['n_units_test'] = int(te.uid.nunique())
cv = []
for a, b in GroupKFold(5).split(d, groups=d.uid):
    p, q = fit_predict(d.iloc[a], d.iloc[b], feat + ['t'])
    m = metrics(d.iloc[b].y.to_numpy(), p)
    m['coverage'] = float(np.mean(np.abs(d.iloc[b].y.to_numpy() - p) <= q))
    cv.append(m)
R['groupkfold_sensors_plus_cycle'] = {k: float(np.mean([c[k] for c in cv])) for k in cv[0]}
lofo = {}
for f in sorted(d.file.unique()):
    p, q = fit_predict(d[d.file != f], d[d.file == f], feat + ['t'])
    y = d[d.file == f].y.to_numpy()
    lofo[f] = dict(rmse=float(np.sqrt(np.mean((p - y) ** 2))), coverage=float(np.mean(np.abs(y - p) <= q)))
R['leave_one_file_out'] = lofo
print(json.dumps(R, indent=1))
json.dump(R, open(RES / f'rul{SUFFIX}.json', 'w'), indent=1)
