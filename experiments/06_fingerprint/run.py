import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

from ncmapss.config import SUFFIX
RES = Path(__file__).resolve().parent / 'results'
RES.mkdir(exist_ok=True)
from ncmapss.tables import load

LAST = 10
FR = [0.3, 0.5, 0.7, 1.0]
d, feat = load()
d[feat] = d[feat] / d.loc[d.split == 'dev', feat].std()


def recent(df, f):
    out = {}
    for u, g in df.groupby('uid'):
        s = g[g.frac <= f + 1e-9].tail(LAST)
        if len(s):
            out[u] = s[feat].mean().to_numpy()
    return out


def signatures(tr, lab):
    ends = recent(tr, 1.0)
    lbl = tr.groupby('uid')[lab].first()
    X = pd.DataFrame(ends).T
    sig = {}
    for c in lbl.unique():
        v = X.loc[lbl[lbl == c].index].mean().to_numpy()
        sig[c] = v / (np.linalg.norm(v) + 1e-12)
    return sig


def classify(sig, x):
    n = np.linalg.norm(x)
    if n < 1e-12:
        return None
    x = x / n
    return max(sig, key=lambda c: float(sig[c] @ x))


def run(tr, te, lab):
    sig = signatures(tr, lab)
    truth = te.groupby('uid')[lab].first()
    out = {}
    for f in FR:
        r = recent(te, f)
        hit = [classify(sig, x) == truth[u] for u, x in r.items()]
        out[f] = (float(np.mean(hit)), len(hit))
    return out


R = {}
for lab in ('grp', 'pat'):
    tr, te = d[d.split == 'dev'], d[d.split == 'test']
    R[lab] = {'official': {str(f): v[0] for f, v in run(tr, te, lab).items()}}
    hold = {f: [] for f in FR}
    for fl in sorted(d.file.unique()):
        te2, tr2 = d[d.file == fl], d[d.file != fl]
        te2 = te2[te2[lab].isin(tr2[lab].unique())]
        if te2.uid.nunique() == 0:
            continue
        for f, (a, n) in run(tr2, te2, lab).items():
            hold[f].append((a, n))
    R[lab]['file_holdout'] = {str(f): float(sum(a * n for a, n in v) / sum(n for _, n in v)) for f, v in hold.items()}
    print(lab, json.dumps(R[lab]), flush=True)
json.dump(R, open(RES / f'fingerprint{SUFFIX}.json', 'w'), indent=1)
