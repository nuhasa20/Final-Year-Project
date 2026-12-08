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
G = {'fan': 'fan', 'LPC': 'compressor', 'HPC': 'compressor', 'LPC+HPC': 'compressor',
     'HPT': 'turbine', 'LPT': 'turbine', 'HPT+LPT': 'turbine',
     'fan+LPC+HPC+HPT+LPT': 'all_modules'}
d['fault'] = d.uid.map(lab).map(G)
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
print('units:', d.groupby('fault').uid.nunique().to_dict())
def run(tr, te, model):
    model.fit(tr[feat], tr.fault)
    P = pd.DataFrame(model.predict_proba(te[feat]), columns=model.classes_, index=te.index)
    P['uid'] = te.uid; P['fault'] = te.fault; P['cycle'] = te.cycle
    rows = []
    for u, g in P.sort_values('cycle').groupby('uid'):
        pr = g[list(model.classes_)].iloc[-10:].mean()
        rows.append((u, g.fault.iloc[0], pr.idxmax(), pr.max()))
    return pd.DataFrame(rows, columns=['uid', 'true', 'pred', 'conf'])
mk = lambda: make_pipeline(StandardScaler(), LogisticRegression(C=0.3, max_iter=2000))
R = {}
U = run(d[d.split == 'dev'], d[d.split == 'test'], mk())
R['official_unit_acc'] = float((U.true == U.pred).mean()); R['official_n'] = len(U)
parts = [run(d.iloc[a], d.iloc[b], mk()) for a, b in GroupKFold(5).split(d, groups=d.uid)]
V = pd.concat(parts)
R['cv_unit_acc'] = float((V.true == V.pred).mean()); R['cv_n'] = len(V)
R['majority_units'] = float(V.true.value_counts(normalize=True).iloc[0])
R['confusion_cv'] = dict(labels=classes, matrix=confusion_matrix(V.true, V.pred, labels=classes).tolist())
lofo = {}
for f in ['DS01', 'DS02', 'DS03', 'DS05', 'DS06', 'DS07', 'DS08a', 'DS08c']:
    U = run(d[d.file != f], d[d.file == f], mk())
    lofo[f] = dict(unit_acc=float((U.true == U.pred).mean()), n=len(U), true=U.true.iloc[0] if U.true.nunique() == 1 else 'mixed')
R['leave_one_file_out'] = lofo
R['note'] = 'fan occurs in DS04 only, so it cannot be held out'
print(json.dumps(R['leave_one_file_out'], indent=1))
json.dump(R, open(RES / 'fault_groups.json', 'w'), indent=1)
