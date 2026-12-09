import glob
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

RES = Path('results/NCMAPSS_faults')
THR, BASE, LAST = 0.002, 10, 10
MODS = ['fan', 'LPC', 'HPC', 'HPT', 'LPT']
G = {'fan': 'fan', 'LPC+HPC': 'compressor', 'HPC': 'compressor', 'HPT': 'turbine', 'LPT': 'turbine',
     'HPT+LPT': 'turbine', 'fan+LPC+HPC+HPT+LPT': 'all'}
FR = [0.3, 0.5, 0.7, 1.0]

d = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(str(RES / 'cycles_*.csv.gz')))], ignore_index=True)
d['uid'] = d.file + '_' + d.unit.astype(str)
d = d.sort_values(['uid', 'cycle']).reset_index(drop=True)
hc = [c for c in d.columns if c.startswith('h_')]
last = d.groupby('uid').tail(1).set_index('uid')
lab = {u: '+'.join(m for m in MODS if any(abs(r[c]) > THR for c in hc if c.startswith('h_' + m))) for u, r in last.iterrows()}
d['pat'] = d.uid.map(lab)
d['grp'] = d.pat.map(G)
sens = [c for c in d.columns if c.startswith('s_')]
wc = [c for c in d.columns if c.startswith('w_') and c.endswith('_m')]
early = d.groupby('uid').cumcount() < BASE
gm = make_pipeline(StandardScaler(), PolynomialFeatures(2), Ridge(alpha=1.0)).fit(d.loc[early, wc], d.loc[early, sens])
r = pd.DataFrame(d[sens].to_numpy() - gm.predict(d[wc]), columns=[c + '_r' for c in sens])
r['uid'] = d.uid
feat = []
for c in [c for c in r.columns if c.endswith('_r')]:
    b = r.groupby('uid')[c].transform(lambda x: x.iloc[:BASE].mean())
    d[c + '_d'] = (r[c] - b).groupby(r.uid).transform(lambda x: x.rolling(8, min_periods=1).mean())
    feat.append(c + '_d')
d['frac'] = d.cycle / d.groupby('uid').cycle.transform('max')
d = d[d.cycle > BASE].reset_index(drop=True)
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
json.dump(R, open(RES / 'early_diagnosis.json', 'w'), indent=1)
