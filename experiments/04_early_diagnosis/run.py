import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from ncmapss.config import SUFFIX
RES = Path(__file__).resolve().parent / 'results'
RES.mkdir(exist_ok=True)
from ncmapss.tables import load

LAST = 10
FR = [0.3, 0.5, 0.7, 1.0]

d, feat = load()
print('patterns:', d.groupby('pat').uid.nunique().to_dict(), flush=True)


def lr():
    return make_pipeline(StandardScaler(), LogisticRegression(C=0.3, max_iter=3000))


def probs_flat(tr, te):
    m = lr().fit(tr[feat], tr.pat)
    return pd.DataFrame(m.predict_proba(te[feat]), columns=m.classes_, index=te.index)


def probs_hier(tr, te):
    m1 = lr().fit(tr[feat], tr.grp)
    P1 = pd.DataFrame(m1.predict_proba(te[feat]), columns=m1.classes_, index=te.index)
    out = {}
    for g in m1.classes_:
        pats = sorted(tr[tr.grp == g].pat.unique())
        if len(pats) == 1:
            out[pats[0]] = P1[g]
            continue
        sub = tr[tr.grp == g]
        m2 = lr().fit(sub[feat], sub.pat)
        P2 = pd.DataFrame(m2.predict_proba(te[feat]), columns=m2.classes_, index=te.index)
        for p in m2.classes_:
            out[p] = P1[g] * P2[p]
    return pd.DataFrame(out, index=te.index)


def unit_rows(P, te, tag):
    rows = []
    P = P.copy()
    P['uid'], P['frac'], P['cycle'], P['pat'] = te.uid, te.frac, te.cycle, te.pat
    cls = [c for c in P.columns if c not in ('uid', 'frac', 'cycle', 'pat')]
    for u, g in P.groupby('uid'):
        for f in FR:
            s = g[g.frac <= f + 1e-9].tail(LAST)
            if len(s) == 0:
                continue
            pr = s[cls].mean()
            rows.append(dict(model=tag, uid=u, f=f, true=g.pat.iloc[0], pred=pr.idxmax(), conf=float(pr.max())))
    return pd.DataFrame(rows)


def run(tr, te):
    return pd.concat([unit_rows(probs_flat(tr, te), te, 'flat7'), unit_rows(probs_hier(tr, te), te, 'hier7')])


def summarize(U):
    out = {}
    for (m, f), g in U.groupby(['model', 'f']):
        acc = float((g.true == g.pred).mean())
        sel = {}
        for t in (0.5, 0.7, 0.9):
            k = g[g.conf >= t]
            sel[str(t)] = dict(coverage=len(k) / len(g), acc=float((k.true == k.pred).mean()) if len(k) else None)
        out[f'{m}@{f}'] = dict(n=len(g), acc=acc, abstain=sel)
    return out


R = {}
U = run(d[d.split == 'dev'], d[d.split == 'test'])
R['official'] = summarize(U)
V = pd.concat([run(d.iloc[a], d.iloc[b]) for a, b in GroupKFold(5).split(d, groups=d.uid)])
R['groupkfold5'] = summarize(V)
shared = {'HPT': ['DS01', 'DS02'], 'HPT+LPT': ['DS02', 'DS03'], 'fan+LPC+HPC+HPT+LPT': ['DS08a', 'DS08c']}
L = []
for f in sorted(d.file.unique()):
    te = d[d.file == f]
    tr = d[d.file != f]
    keep = [p for p in te.pat.unique() if (tr.pat == p).any()]
    te = te[te.pat.isin(keep)]
    if len(te) == 0:
        continue
    u = run(tr, te)
    u['file'] = f
    L.append(u)
Lf = pd.concat(L)
R['leave_one_file_out_pattern'] = summarize(Lf)
R['leave_one_file_out_note'] = 'only patterns that occur in at least one other file are held out'
for k in ('official', 'groupkfold5', 'leave_one_file_out_pattern'):
    print(k)
    for name, v in R[k].items():
        print(' ', name, 'n=%d acc=%.3f' % (v['n'], v['acc']), {t: (round(a['coverage'], 2), None if a['acc'] is None else round(a['acc'], 2)) for t, a in v['abstain'].items()})
json.dump(R, open(RES / f'early_diagnosis{SUFFIX}.json', 'w'), indent=1)
