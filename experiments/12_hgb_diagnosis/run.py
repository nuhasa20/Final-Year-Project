import json
import sys
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from ncmapss.config import SUFFIX
RES = Path(__file__).resolve().parent / 'results'
RES.mkdir(exist_ok=True)
from ncmapss.tables import load

FR = [0.3, 0.5, 0.7, 1.0]
d, feat = load()


def lr():
    return make_pipeline(StandardScaler(), LogisticRegression(C=0.3, max_iter=3000))


def hgb():
    return HistGradientBoostingClassifier(max_depth=4, learning_rate=0.08, max_iter=120, random_state=0)


def units(P, te, cls, lab, name, proto, fold):
    P = pd.DataFrame(P, columns=cls, index=te.index)
    rows = []
    for u, g in te.groupby('uid'):
        for f in FR:
            idx = g[g.frac <= f + 1e-9].tail(10).index
            if len(idx):
                pr = P.loc[idx].mean()
                rows.append((proto, fold, lab, name, u, f, g[lab].iloc[0], pr.idxmax(), float(pr.max())))
    return rows


def run(tr, te, proto, fold):
    rows = []
    for lab in ('grp', 'pat'):
        te_l = te[te[lab].isin(tr[lab].unique())]
        if te_l.uid.nunique() == 0 or tr[lab].nunique() < 2:
            continue
        a, b = lr().fit(tr[feat], tr[lab]), hgb().fit(tr[feat], tr[lab])
        Pa, Pb = a.predict_proba(te_l[feat]), b.predict_proba(te_l[feat])
        cls = list(a.classes_)
        for name, P in (('logreg', Pa), ('hgb', Pb), ('mean', (Pa + Pb) / 2)):
            rows += units(P, te_l, cls, lab, name, proto, fold)
    return rows


rows = []
dev, te = d[d.split == 'dev'], d[d.split == 'test']
rows += run(dev, te, 'official', 0)
for i, (a, b) in enumerate(GroupKFold(5).split(d, groups=d.uid)):
    rows += run(d.iloc[a], d.iloc[b], 'cv5', i)
for i, fl in enumerate(sorted(d.file.unique())):
    rows += run(d[d.file != fl], d[d.file == fl], 'lofo', i)
D = pd.DataFrame(rows, columns=['proto', 'fold', 'lab', 'model', 'uid', 'f', 'y', 'p', 'conf'])
D['ok'] = (D.y == D.p).astype(float)
out = {}
rng = np.random.default_rng(0)
for (proto, lab, f), g in D.groupby(['proto', 'lab', 'f']):
    r = {}
    for m, h in g.groupby('model'):
        r[m] = dict(acc=float(h.ok.mean()), n=int(len(h)))
    k = g[g.model == 'logreg'].set_index(['fold', 'uid']).ok
    h = g[g.model == 'hgb'].set_index(['fold', 'uid']).ok.reindex(k.index)
    ix = rng.integers(0, len(k), (1000, len(k)))
    dd = (h.to_numpy()[ix].mean(1) - k.to_numpy()[ix].mean(1)) * 100
    r['hgb_minus_logreg_points'] = float((h.mean() - k.mean()) * 100)
    r['ci95'] = [float(np.percentile(dd, 2.5)), float(np.percentile(dd, 97.5))]
    out[f'{proto}|{lab}|{f}'] = r
json.dump(out, open(RES / f'hgb_diagnosis{SUFFIX}.json', 'w'), indent=1)
for k, r in out.items():
    if k.split('|')[2] in ('0.3', '0.5', '1.0'):
        print(k, 'LR %.3f HGB %.3f mean %.3f | HGB-LR %+.1f [%.1f,%.1f] n=%d' % (r['logreg']['acc'], r['hgb']['acc'], r['mean']['acc'], r['hgb_minus_logreg_points'], *r['ci95'], r['logreg']['n']))
