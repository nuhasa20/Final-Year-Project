import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor

from ncmapss.config import SUFFIX
RES = Path(__file__).resolve().parent / 'results'
RES.mkdir(exist_ok=True)
from ncmapss.tables import load

d, feat = load()
d['t'] = d.cycle
d['y'] = d.rul


def score(err):
    return float(np.mean(np.where(err < 0, np.exp(-err / 13) - 1, np.exp(err / 10) - 1)))


def evaluate(df, cols, seed=0):
    tr, te = df[df.split == 'dev'], df[df.split == 'test']
    units = tr.uid.unique()
    rng = np.random.default_rng(seed)
    cal_u = set(rng.choice(units, max(2, int(len(units) * 0.25)), replace=False))
    fit, cal = tr[~tr.uid.isin(cal_u)], tr[tr.uid.isin(cal_u)]
    m = HistGradientBoostingRegressor(max_depth=4, learning_rate=0.06, max_iter=250, random_state=seed).fit(fit[cols], fit.y)
    q = float(np.quantile(np.abs(cal.y - m.predict(cal[cols])), 0.9))
    p = np.clip(m.predict(te[cols]), 0, None)
    e = p - te.y.to_numpy()
    per_unit = [float(np.sqrt(np.mean(e[(te.uid == u).to_numpy()] ** 2))) for u in te.uid.unique()]
    return dict(n_units_test=int(te.uid.nunique()), rmse=float(np.sqrt(np.mean(e ** 2))), mae=float(np.mean(np.abs(e))),
                nasa_score_mean=score(e), unit_rmse_mean=float(np.mean(per_unit)), interval90_halfwidth=q,
                coverage90=float(np.mean(np.abs(e) <= q)))


R = {}
sets = {'all_9_files': d, 'without_DS02': d[d.file != 'DS02']}
for name, df in sets.items():
    R[name] = {'sensors_plus_cycle': evaluate(df, feat + ['t']), 'sensors_only': evaluate(df, feat)}
    print(name, json.dumps(R[name], indent=1), flush=True)
json.dump(R, open(RES / f'rul_uncapped{SUFFIX}.json', 'w'), indent=1)
