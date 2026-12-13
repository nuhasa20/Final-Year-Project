import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from ncmapss.config import SUFFIX
RES = Path(__file__).resolve().parent / 'results'
RES.mkdir(exist_ok=True)
from ncmapss.tables import load

d, feat = load()
d['fault'] = d.grp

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
json.dump(R, open(RES / f'fault_groups{SUFFIX}.json', 'w'), indent=1)
