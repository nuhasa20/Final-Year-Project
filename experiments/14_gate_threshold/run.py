import json
import sys
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from ncmapss.config import SUFFIX
from ncmapss.tables import load

RES = Path(__file__).resolve().parent / 'results'
RES.mkdir(exist_ok=True)
FR = [0.3, 0.5, 0.7, 1.0]
GRID = [10, 20, 30, 40, 50, 60, 80, 120]
d, feat = load()
d['t'] = d.cycle
d['y60'] = d.rul.clip(upper=60)
RF = feat + ['t']


def lr():
    return make_pipeline(StandardScaler(), LogisticRegression(C=0.3, max_iter=3000))


def hgb():
    return HistGradientBoostingClassifier(max_depth=4, learning_rate=0.08, max_iter=120, random_state=0)


def units(tr, te):
    reg = HistGradientBoostingRegressor(max_depth=4, learning_rate=0.06, max_iter=250, random_state=0).fit(tr[RF], tr.y60)
    rh = np.clip(reg.predict(te[RF]), 0, 60)
    out = []
    for lab in ('grp', 'pat'):
        ok = te[lab].isin(tr[lab].unique()).to_numpy()
        a, b = lr().fit(tr[feat], tr[lab]), hgb().fit(tr[feat], tr[lab])
        tl = te[ok]
        Pa = pd.DataFrame(a.predict_proba(tl[feat]), columns=a.classes_, index=tl.index)
        Pb = pd.DataFrame(b.predict_proba(tl[feat]), columns=b.classes_, index=tl.index)
        r = pd.Series(rh[ok], index=tl.index)
        for u, g in tl.groupby('uid'):
            for f in FR:
                idx = g[g.frac <= f + 1e-9].tail(10).index
                if len(idx):
                    out.append((lab, f, g[lab].iloc[0], Pa.loc[idx].mean(), Pb.loc[idx].mean(), float(r.loc[idx[-1]])))
    return out


def accuracy(rows, G):
    res = {}
    for lab, f, y, pa, pb, rh in rows:
        w = float(np.clip(rh / G, 0, 1)) if G is not None else 0.5
        p = w * pb + (1 - w) * pa if G is not None else (pa + pb) / 2
        res.setdefault((lab, f), []).append(p.idxmax() == y)
    return {k: float(np.mean(v)) for k, v in res.items()}


dev, te = d[d.split == 'dev'], d[d.split == 'test']
cv_rows = []
for a, b in GroupKFold(5).split(dev, groups=dev.uid):
    cv_rows += units(dev.iloc[a], dev.iloc[b])
score = {G: float(np.mean(list(accuracy(cv_rows, G).values()))) for G in GRID}
best = max(score, key=score.get)
test_rows = units(dev, te)
out = {'dev_cv_mean_accuracy_by_threshold': score, 'selected_threshold': best,
       'test_accuracy': {f'{lab}|{f}': {'selected': accuracy(test_rows, best)[(lab, f)], 'threshold_50': accuracy(test_rows, 50)[(lab, f)], 'plain_mean': accuracy(test_rows, None)[(lab, f)]} for lab in ('grp', 'pat') for f in FR}}
json.dump(out, open(RES / f'gate_threshold{SUFFIX}.json', 'w'), indent=1)
print('dev CV', {k: round(v, 3) for k, v in score.items()}, 'selected', best)
for k, v in out['test_accuracy'].items():
    print(k, {a: round(b, 3) for a, b in v.items()})
