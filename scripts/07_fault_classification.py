import glob
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

RES = Path('results/NCMAPSS_faults')
THR = 0.002
BASE = 10
MODS = ['fan', 'LPC', 'HPC', 'HPT', 'LPT']

d = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(str(RES / 'cycles_*.csv.gz')))], ignore_index=True)
d['uid'] = d.file + '_' + d.unit.astype(str)
hcols = [c for c in d.columns if c.startswith('h_')]
last = d.sort_values('cycle').groupby('uid').tail(1).set_index('uid')
lab = {}
for u, r in last.iterrows():
    hit = [m for m in MODS if any(abs(r[c]) > THR for c in hcols if c.startswith('h_' + m))]
    lab[u] = '+'.join(hit)
d['fault'] = d.uid.map(lab)
sens = [c for c in d.columns if c.startswith('s_')]
from sklearn.linear_model import Ridge
from sklearn.preprocessing import PolynomialFeatures
wc = [c for c in d.columns if c.startswith('w_') and c.endswith('_m')]
d = d.sort_values(['uid', 'cycle']).reset_index(drop=True)
early = d.groupby('uid').cumcount() < BASE
gm = make_pipeline(StandardScaler(), PolynomialFeatures(2), Ridge(alpha=1.0))
gm.fit(d.loc[early, wc], d.loc[early, sens])
res = d[sens].to_numpy() - gm.predict(d[wc])
R_ = pd.DataFrame(res, columns=[c + '_r' for c in sens], index=d.index)
R_['uid'] = d.uid
for c in [c for c in R_.columns if c.endswith('_r')]:
    base = R_.groupby('uid')[c].transform(lambda x: x.iloc[:BASE].mean())
    R_[c] = (R_[c] - base)
    R_[c] = R_.groupby('uid')[c].transform(lambda x: x.rolling(8, min_periods=1).mean())
    d[c + '_d'] = R_[c]
feat = [c + '_r_d' for c in sens]
d['frac'] = d.cycle / d.groupby('uid').cycle.transform('max')
d = d[d.cycle > BASE].reset_index(drop=True)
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
json.dump(R, open(RES / 'fault_classification.json', 'w'), indent=1)
print('majority', R['majority_baseline_cycle_acc'])
