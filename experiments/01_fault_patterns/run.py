import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from ncmapss.config import SUFFIX
RES = Path(__file__).resolve().parent / 'results'
RES.mkdir(exist_ok=True)
from ncmapss.tables import load

d, feat = load()
d['fault'] = d.pat
classes = sorted(d.fault.unique())
print('classes (units):', d.groupby('fault').uid.nunique().to_dict(), flush=True)
print('by file:', d.groupby('file').fault.agg(lambda x: sorted(set(x))).to_dict(), flush=True)
bins = [(0.0, 0.4), (0.4, 0.7), (0.7, 1.01)]


def models():
    return {'logreg': make_pipeline(StandardScaler(), LogisticRegression(C=0.3, max_iter=2000)),
            'hgb': HistGradientBoostingClassifier(max_depth=4, learning_rate=0.08, max_iter=150, random_state=0)}


def evaluate(tr, te, name):
    out = {}
    for mn, m in models().items():
        m.fit(tr[feat], tr.fault)
        p = m.predict(te[feat])
        te = te.assign(pred=p)
        r = dict(cycle_acc=accuracy_score(te.fault, p), cycle_f1=f1_score(te.fault, p, average='macro'))
        vote = te.groupby('uid').agg(fault=('fault', 'first'), pred=('pred', lambda x: x.value_counts().index[0]))
        r['unit_acc'] = accuracy_score(vote.fault, vote.pred)
        r['n_units'] = int(len(vote))
        for lo, hi in bins:
            s = te[(te.frac >= lo) & (te.frac < hi)]
            r[f'acc_life_{int(lo*100)}_{int(min(hi,1)*100)}'] = accuracy_score(s.fault, s.pred)
        out[mn] = r
        if mn == 'hgb':
            out['confusion_hgb'] = dict(labels=classes, matrix=confusion_matrix(te.fault, p, labels=classes).tolist())
    print(name, json.dumps({k: v for k, v in out.items() if k != 'confusion_hgb'}, indent=1), flush=True)
    return out


R = {}
tr, te = d[d.split == 'dev'], d[d.split == 'test']
R['official_split'] = evaluate(tr, te, 'official dev->test')
gkf = GroupKFold(n_splits=5)
fold = {}
for i, (a, b) in enumerate(gkf.split(d, groups=d.uid)):
    fold[i] = evaluate(d.iloc[a], d.iloc[b], f'groupkfold {i}')
R['groupkfold_unit_acc'] = {m: [fold[i][m]['unit_acc'] for i in fold] for m in ('logreg', 'hgb')}
R['groupkfold_cycle_acc'] = {m: [fold[i][m]['cycle_acc'] for i in fold] for m in ('logreg', 'hgb')}
R['majority_baseline_cycle_acc'] = float(d.fault.value_counts(normalize=True).iloc[0])
json.dump(R, open(RES / f'fault_patterns{SUFFIX}.json', 'w'), indent=1)
print('majority', R['majority_baseline_cycle_acc'])
