import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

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
from experiments.lib.health import stage, targets
from ncmapss.tables import load

FR = [0.3, 0.5, 0.7, 1.0]
CAP = 60
NB = 1000
d, feat = load()
d['t'] = d.cycle
d['y60'] = d.rul.clip(upper=CAP)
d['w'] = d['n'] if 'n' in d.columns else 1.0
hcols = targets(d)
rng = np.random.default_rng(0)


def lr():
    return make_pipeline(StandardScaler(), LogisticRegression(C=0.3, max_iter=3000))


def unit_preds(P, te, cls, lab, tag, proto, fold):
    P = pd.DataFrame(P, columns=cls, index=te.index)
    rows = []
    for u, g in te.groupby('uid'):
        for f in FR:
            idx = g[g.frac <= f + 1e-9].tail(10).index
            if len(idx):
                pr = P.loc[idx].mean()
                rows.append((proto, fold, lab, tag, u, g.file.iloc[0], f, g[lab].iloc[0], pr.idxmax(), float(pr.max())))
    return rows


def diagnose(tr, te, h_tr, h_te, proto, fold):
    rows = []
    for lab in ('grp', 'pat'):
        te_l = te[te[lab].isin(tr[lab].unique())]
        if te_l.uid.nunique() == 0 or tr[lab].nunique() < 2:
            continue
        sel = te.index.get_indexer(te_l.index)
        a = lr().fit(tr[feat], tr[lab])
        b = HistGradientBoostingClassifier(max_depth=4, learning_rate=0.08, max_iter=120, random_state=0).fit(tr[feat], tr[lab])
        c = lr().fit(h_tr, tr[lab])
        P0 = a.predict_proba(te_l[feat])
        P1 = (P0 + b.predict_proba(te_l[feat]) + c.predict_proba(h_te[sel])) / 3
        cls = list(a.classes_)
        rows += unit_preds(P0, te_l, cls, lab, 'current', proto, fold)
        rows += unit_preds(P1, te_l, cls, lab, 'ensemble', proto, fold)
    return rows


def hgb(seed=0):
    return HistGradientBoostingRegressor(max_depth=4, learning_rate=0.06, max_iter=250, random_state=seed)


def rul(tr, te, h_tr, h_te, proto, fold, cal_frac=0.25):
    X0, X1 = feat + ['t'], None
    A0 = tr[X0].to_numpy()
    A1 = np.hstack([A0, h_tr])
    B0 = te[X0].to_numpy()
    B1 = np.hstack([B0, h_te])
    m0 = hgb().fit(A0, tr.y60)
    m1 = hgb().fit(A1, tr.y60)
    out = te[['uid', 'file', 'cycle', 'y60', 'w']].copy()
    out['p0'] = np.clip(m0.predict(B0), 0, CAP)
    out['p1'] = np.clip(m1.predict(B1), 0, CAP)
    out['proto'], out['fold'] = proto, fold
    if proto == 'lofo':
        units = tr.uid.unique()
        cal_u = set(np.random.default_rng(fold).choice(units, max(2, int(len(units) * cal_frac)), replace=False))
        fit = ~tr.uid.isin(cal_u).to_numpy()
        ms = hgb().fit(A0[fit], tr.y60[fit])
        q = float(np.quantile(np.abs(tr.y60[~fit] - ms.predict(A0[~fit])), 0.9))
        out['p_std'] = np.clip(ms.predict(B0), 0, CAP)
        out['q_std'] = q
    return out


diag_rows, rul_frames = [], []
folds = [('official', 0, d[d.split == 'dev'], d[d.split == 'test'])]
for i, (a, b) in enumerate(GroupKFold(5).split(d, groups=d.uid)):
    folds.append(('cv5', i, d.iloc[a], d.iloc[b]))
for i, fl in enumerate(sorted(d.file.unique())):
    folds.append(('lofo', i, d[d.file != fl], d[d.file == fl]))
for proto, i, tr, te in folds:
    h_tr, h_te = stage(tr, te, feat, hcols)
    diag_rows += diagnose(tr, te, h_tr, h_te, proto, i)
    rul_frames.append(rul(tr, te, h_tr, h_te, proto, i))
    print('fold done', proto, i, flush=True)

D = pd.DataFrame(diag_rows, columns=['proto', 'fold', 'lab', 'model', 'uid', 'file', 'f', 'y', 'p', 'conf'])
Rl = pd.concat(rul_frames, ignore_index=True)


def boot_diff(a, b):
    n = len(a)
    idx = rng.integers(0, n, (NB, n))
    dd = (b[idx].mean(1) - a[idx].mean(1)) * 100
    return float(np.mean(b) - np.mean(a)) * 100, [float(np.percentile(dd, 2.5)), float(np.percentile(dd, 97.5))]


R = {'diagnosis': {}, 'rul': {}}
for (proto, lab, f), g in D.groupby(['proto', 'lab', 'f']):
    piv = g.pivot_table(index=['fold', 'uid'], columns='model', values='y', aggfunc='first')
    ok = {m: (g[g.model == m].set_index(['fold', 'uid']).eval('y == p')) for m in ('current', 'ensemble')}
    a, b = ok['current'].to_numpy().astype(float), ok['ensemble'].reindex(ok['current'].index).to_numpy().astype(float)
    diff, ci = boot_diff(a, b)
    ce = g[g.model == 'ensemble']
    abst = {}
    for t in (0.5, 0.7, 0.9):
        k = ce[ce.conf >= t]
        abst[str(t)] = dict(coverage=len(k) / len(ce), acc=float((k.y == k.p).mean()) if len(k) else None)
    R['diagnosis'][f'{proto}|{lab}|{f}'] = dict(n=int(len(a)), current=float(a.mean()), ensemble=float(b.mean()), diff_points=diff, diff_ci95=ci, abstain_ensemble=abst)


def rmse(df, col, w=None):
    e = (df[col] - df.y60) ** 2
    return float(np.sqrt(np.average(e, weights=w))) if w is not None else float(np.sqrt(e.mean()))


def boot_rmse_diff(df, c0, c1):
    us = df.uid.unique()
    se0 = df.assign(e=(df[c0] - df.y60) ** 2).groupby('uid').e.agg(['sum', 'count'])
    se1 = df.assign(e=(df[c1] - df.y60) ** 2).groupby('uid').e.agg(['sum', 'count'])
    s0, s1, n = se0['sum'].to_numpy(), se1['sum'].to_numpy(), se0['count'].to_numpy()
    idx = rng.integers(0, len(us), (NB, len(us)))
    dd = np.sqrt(s1[idx].sum(1) / n[idx].sum(1)) - np.sqrt(s0[idx].sum(1) / n[idx].sum(1))
    return [float(np.percentile(dd, 2.5)), float(np.percentile(dd, 97.5))]


for proto, g in Rl.groupby('proto'):
    r = dict(n_units=int(g.uid.nunique()), rmse_current=rmse(g, 'p0'), rmse_health_stage=rmse(g, 'p1'))
    r['diff'] = r['rmse_health_stage'] - r['rmse_current']
    r['diff_ci95'] = boot_rmse_diff(g, 'p0', 'p1')
    if 'n' in d.columns:
        r['sample_weighted_rmse_current'] = rmse(g, 'p0', g.w)
        r['sample_weighted_rmse_health_stage'] = rmse(g, 'p1', g.w)
    r['per_file'] = {f: dict(rmse_current=rmse(h, 'p0'), rmse_health_stage=rmse(h, 'p1')) for f, h in g.groupby('file')}
    R['rul'][proto] = r
L = Rl[Rl.proto == 'lofo']
resid = {f: np.abs(h.p0 - h.y60).to_numpy() for f, h in L.groupby('file')}
cov = {}
for f, h in L.groupby('file'):
    other = np.concatenate([v for k, v in resid.items() if k != f])
    q_x = float(np.quantile(other, 0.9))
    e = np.abs(h.p0 - h.y60).to_numpy()
    cov[f] = dict(coverage_cross_file=float((e <= q_x).mean()), width_cross_file=q_x,
                  coverage_standard=float((np.abs(h.p_std - h.y60) <= h.q_std.iloc[0]).mean()), width_standard=float(h.q_std.iloc[0]))
R['conformal_lofo'] = cov
R['conformal_lofo_summary'] = {k: float(np.mean([v[k] for v in cov.values()])) for k in next(iter(cov.values()))}
R['conformal_lofo_summary']['files_below_85_cross'] = int(sum(v['coverage_cross_file'] < 0.85 for v in cov.values()))
R['conformal_lofo_summary']['files_below_85_standard'] = int(sum(v['coverage_standard'] < 0.85 for v in cov.values()))
json.dump(R, open(RES / f'improvements{SUFFIX}.json', 'w'), indent=1)
for k, v in R['diagnosis'].items():
    if k.startswith(('official|', 'cv5|', 'lofo|')):
        print(k, 'n=%d cur=%.3f ens=%.3f diff=%+.1f %s' % (v['n'], v['current'], v['ensemble'], v['diff_points'], [round(x, 1) for x in v['diff_ci95']]))
for k, v in R['rul'].items():
    print('RUL', k, {a: (round(b, 3) if isinstance(b, float) else b) for a, b in v.items() if a != 'per_file'})
print(R['conformal_lofo_summary'])
