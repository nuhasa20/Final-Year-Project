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
RES = Path(__file__).resolve().parent / 'results'
RES.mkdir(exist_ok=True)
from ncmapss.tables import load

FR = [0.3, 0.5, 0.7, 1.0]
CAP = 60
d, feat = load()
d['t'] = d.cycle
d['y60'] = d.rul.clip(upper=CAP)
RF = feat + ['t']


def lr():
    return make_pipeline(StandardScaler(), LogisticRegression(C=0.3, max_iter=3000))


def hgb():
    return HistGradientBoostingClassifier(max_depth=4, learning_rate=0.08, max_iter=120, random_state=0)


def reg():
    return HistGradientBoostingRegressor(max_depth=4, learning_rate=0.06, max_iter=250, random_state=0)


def rul_hat(tr, te):
    oof = np.zeros(len(tr))
    for a, b in GroupKFold(5).split(tr, groups=tr.uid):
        oof[b] = reg().fit(tr.iloc[a][RF], tr.y60.iloc[a]).predict(tr.iloc[b][RF])
    return np.clip(oof, 0, CAP), np.clip(reg().fit(tr[RF], tr.y60).predict(te[RF]), 0, CAP)


def run(tr, te, proto, fold):
    rows = []
    r_tr, r_te = rul_hat(tr, te)
    tr, te = tr.assign(rh=r_tr), te.assign(rh=r_te)
    F2 = feat + ['rh']
    for lab in ('grp', 'pat'):
        ok = te[lab].isin(tr[lab].unique()).to_numpy()
        if ok.sum() == 0 or tr[lab].nunique() < 2:
            continue
        tl = te[ok]
        a, b = lr().fit(tr[feat], tr[lab]), hgb().fit(tr[feat], tr[lab])
        a2, b2 = lr().fit(tr[F2], tr[lab]), hgb().fit(tr[F2], tr[lab])
        cls = list(a.classes_)
        P = {'logreg': a.predict_proba(tl[feat]), 'hgb': b.predict_proba(tl[feat]), 'logreg_rulfeat': a2.predict_proba(tl[F2]), 'hgb_rulfeat': b2.predict_proba(tl[F2])}
        P = {k: pd.DataFrame(v, columns=cls, index=tl.index) for k, v in P.items()}
        for u, g in tl.groupby('uid'):
            for f in FR:
                idx = g[g.frac <= f + 1e-9].tail(10).index
                if not len(idx):
                    continue
                pr = {k: v.loc[idx].mean() for k, v in P.items()}
                w = float(np.clip(tl.loc[idx, 'rh'].mean() / 50.0, 0, 1))
                pr['mean'] = (pr['logreg'] + pr['hgb']) / 2
                pr['gated'] = w * pr['hgb'] + (1 - w) * pr['logreg']
                pr['mean_rulfeat'] = (pr['logreg_rulfeat'] + pr['hgb_rulfeat']) / 2
                for k, v in pr.items():
                    rows.append((proto, fold, lab, k, u, f, g[lab].iloc[0], v.idxmax()))
    return rows


rows = []
dev, te = d[d.split == 'dev'], d[d.split == 'test']
rows += run(dev, te, 'official', 0)
for i, (a, b) in enumerate(GroupKFold(5).split(d, groups=d.uid)):
    rows += run(d.iloc[a], d.iloc[b], 'cv5', i)
for i, fl in enumerate(sorted(d.file.unique())):
    rows += run(d[d.file != fl], d[d.file == fl], 'lofo', i)
D = pd.DataFrame(rows, columns=['proto', 'fold', 'lab', 'model', 'uid', 'f', 'y', 'p'])
D['ok'] = (D.y == D.p).astype(float)
rng = np.random.default_rng(0)
out = {}
for (proto, lab, f), g in D.groupby(['proto', 'lab', 'f']):
    base = g[g.model == 'logreg'].set_index(['fold', 'uid']).ok
    ix = rng.integers(0, len(base), (1000, len(base)))
    r = {}
    for m, h in g.groupby('model'):
        v = h.set_index(['fold', 'uid']).ok.reindex(base.index)
        dd = (v.to_numpy()[ix].mean(1) - base.to_numpy()[ix].mean(1)) * 100
        r[m] = dict(acc=float(v.mean()), minus_logreg=float((v.mean() - base.mean()) * 100), ci95=[float(np.percentile(dd, 2.5)), float(np.percentile(dd, 97.5))], n=int(len(v)))
    out[f'{proto}|{lab}|{f}'] = r
json.dump(out, open(RES / f'gated_diagnosis{SUFFIX}.json', 'w'), indent=1)
M = ['logreg', 'hgb', 'mean', 'gated', 'logreg_rulfeat', 'hgb_rulfeat', 'mean_rulfeat']
print('key', *M)
for k, r in out.items():
    if k.split('|')[2] in ('0.3', '0.5', '1.0'):
        print(k, ' '.join('%.3f' % r[m]['acc'] for m in M), '| gated-LR %+.1f [%.1f,%.1f]' % (r['gated']['minus_logreg'], *r['gated']['ci95']))
