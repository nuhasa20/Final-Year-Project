import json
import time

import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score

from . import cfg
from .data import prepare
from .model import predict, train


def nasa_score(pred, true):
    d = pred - true
    return float(np.sum(np.where(d < 0, np.exp(-d / 13) - 1, np.exp(d / 10) - 1)))


def best_thr(y, s):
    if y.sum() == 0:
        return float(np.median(s))
    cand = np.unique(np.quantile(s, np.linspace(0.02, 0.98, 49)))
    f = [f1_score(y, s >= t, zero_division=0) for t in cand]
    return float(cand[int(np.argmax(f))])


def flag_metrics(y_val, s_val, y_te, s_te):
    thr = best_thr(y_val, s_val)
    p = s_te >= thr
    ok = len(np.unique(y_te)) == 2
    return dict(auc=float(roc_auc_score(y_te, s_te)) if ok else float('nan'),
                f1=float(f1_score(y_te, p, zero_division=0)), recall=float(recall_score(y_te, p, zero_division=0)),
                precision=float(precision_score(y_te, p, zero_division=0)))


def evaluate(S_val, S_te, pr_val, pr_te):
    """pr_* = (rul_pred, p_degraded or None, p_imminent or None); missing heads are derived from -RUL_pred."""
    out = {}
    out['rul_rmse'] = float(np.sqrt(np.mean((pr_te[0] - S_te['rul']) ** 2)))
    out['rul_mae'] = float(np.mean(np.abs(pr_te[0] - S_te['rul'])))
    out['rul_score'] = nasa_score(pr_te[0], S_te['rul'])
    for name, idx in (('degraded', 1), ('imminent', 2)):
        sv = pr_val[idx] if pr_val[idx] is not None else -pr_val[0]
        st = pr_te[idx] if pr_te[idx] is not None else -pr_te[0]
        for k, v in flag_metrics(S_val[name[:3]], sv, S_te[name[:3]], st).items():
            out[f'{name}_{k}'] = v
    out['per_unit_rmse'] = {int(u): float(np.sqrt(np.mean((pr_te[0][S_te['unit'] == u] - S_te['rul'][S_te['unit'] == u]) ** 2)))
                            for u in np.unique(S_te['unit'])}
    return out


def hgb(D):
    f = lambda S: np.hstack([S['X'][:, -1], S['X'].mean(1)])
    tr, va, te = f(D['tr']), f(D['val']), f(D['te'])
    R = HistGradientBoostingRegressor(random_state=0).fit(tr, D['tr']['rul'])
    out = [None, None]
    for j, k in enumerate(('deg', 'imm')):
        if D['tr'][k].sum() == 0:
            out[j] = (np.zeros(len(va)), np.zeros(len(te)))
        else:
            c = HistGradientBoostingClassifier(random_state=0).fit(tr, D['tr'][k])
            out[j] = (c.predict_proba(va)[:, 1], c.predict_proba(te)[:, 1])
    return (R.predict(va), out[0][0], out[1][0]), (R.predict(te), out[0][1], out[1][1])


def main():
    torch.set_num_threads(cfg.THREADS)
    cfg.OUT.mkdir(parents=True, exist_ok=True)
    path = cfg.DATA_DIR / cfg.H5_NAME
    t0 = time.time()
    D = prepare(path)
    meta = dict(h5=cfg.H5_NAME, n_features=len(D['feats']), train_units=D['train_units'], val_units=D['val_units'],
                test_units=D['test_units'], n_windows={k: len(D[k]['X']) for k in ('tr', 'val', 'te')},
                pos_rate_train=dict(degraded=float(D['tr']['deg'].mean()), imminent=float(D['tr']['imm'].mean())),
                pos_rate_test=dict(degraded=float(D['te']['deg'].mean()), imminent=float(D['te']['imm'].mean())),
                cfg=dict(window=cfg.WINDOW, cap=cfg.CAP, horizon=cfg.HORIZON, subsample=cfg.SUBSAMPLE,
                         seeds=cfg.SEEDS, epochs=cfg.EPOCHS))
    print(json.dumps(meta), flush=True)
    res = {}
    for name, mt in (('LSTM_RUL_only', False), ('LSTM_multitask', True)):
        runs, info = [], []
        for seed in range(cfg.SEEDS):
            m, inf = train(D, seed, mt)
            pv, pt = predict(m, D['val']['X']), predict(m, D['te']['X'])
            if not mt:
                pv, pt = (pv[0], None, None), (pt[0], None, None)
            runs.append(evaluate(D['val'], D['te'], pv, pt))
            info.append(inf)
            print(name, inf, {k: round(v, 3) for k, v in runs[-1].items() if k != 'per_unit_rmse'}, flush=True)
        res[name] = dict(runs=runs, train_info=info)
    pv, pt = hgb(D)
    res['HGB_baseline'] = dict(runs=[evaluate(D['val'], D['te'], pv, pt)], train_info=[])
    json.dump(dict(meta=meta, results=res, sec=round(time.time() - t0, 1)), open(cfg.OUT / 'results.json', 'w'), indent=1)

    keys = ['rul_rmse', 'rul_mae', 'rul_score', 'degraded_auc', 'degraded_f1', 'degraded_recall',
            'imminent_auc', 'imminent_f1', 'imminent_recall', 'imminent_precision']
    rows = []
    for name, r in res.items():
        row = dict(model=name)
        for k in keys:
            v = np.array([x[k] for x in r['runs']], float)
            row[k] = round(float(np.nanmean(v)), 4)
            row[k + '_std'] = round(float(np.nanstd(v)), 4)
        rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(cfg.OUT / 'summary.csv', index=False)
    write_report(meta, df)


def write_report(meta, df):
    g = df.set_index('model')
    mt, ro, hb = g.loc['LSTM_multitask'], g.loc['LSTM_RUL_only'], g.loc['HGB_baseline']
    c1 = mt.degraded_auc >= 0.85 and mt.imminent_auc >= 0.85
    c2 = mt.rul_rmse <= ro.rul_rmse * 1.05
    c3 = mt.imminent_f1 > max(ro.imminent_f1, hb.imminent_f1) or mt.degraded_f1 > max(ro.degraded_f1, hb.degraded_f1)
    L = ['# N-CMAPSS experiment', '',
         f"File: `{meta['h5']}` | train units {meta['train_units']} | val {meta['val_units']} | test {meta['test_units']}",
         f"Windows (train/val/test): {meta['n_windows']} | features: {meta['n_features']}",
         f"Window={meta['cfg']['window']} cycles, RUL cap={meta['cfg']['cap']}, imminent horizon={meta['cfg']['horizon']} cycles, seeds={meta['cfg']['seeds']}",
         f"Positive rate test: {meta['pos_rate_test']}", '',
         '| model | RMSE | MAE | NASA score | degraded AUC | degraded F1 | imminent AUC | imminent F1 | imminent recall |',
         '|---|---|---|---|---|---|---|---|---|']
    for n, r in g.iterrows():
        L.append(f"| {n} | {r.rul_rmse:.2f}±{r.rul_rmse_std:.2f} | {r.rul_mae:.2f} | {r.rul_score:.0f} | {r.degraded_auc:.3f} | "
                 f"{r.degraded_f1:.3f} | {r.imminent_auc:.3f} | {r.imminent_f1:.3f} | {r.imminent_recall:.3f} |")
    L += ['', 'Heuristic checks (not a proof; test set is only a few engines):',
          f'- fault AUC >= 0.85 for both flags: {"PASS" if c1 else "FAIL"}',
          f'- multitask RUL RMSE within 5% of RUL-only: {"PASS" if c2 else "FAIL"}',
          f'- dedicated fault head beats RUL-derived/HGB baselines on at least one F1: {"PASS" if c3 else "FAIL"}',
          f'- suggestion: {"continue with N-CMAPSS" if (c1 and c2 and c3) else "weak evidence; review before adopting, or fall back to the original project"}']
    (cfg.OUT / 'report.md').write_text('\n'.join(L))
    print('\n'.join(L))
