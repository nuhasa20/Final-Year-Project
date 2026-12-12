import numpy as np
import pandas as pd
from sklearn.cluster import KMeans

from cmapss import config

OPS = ['op1', 'op2', 'op3']
SENSORS = [f's{i}' for i in range(1, 22)]
COLS = ['unit', 'cycle'] + OPS + SENSORS


def load_subset(fd):
    rd = lambda s: pd.read_csv(config.DATA_DIR / f'{s}_{fd}.txt', sep=r'\s+', header=None, names=COLS)[COLS]
    train, test = rd('train'), rd('test')
    raw = pd.read_csv(config.DATA_DIR / f'RUL_{fd}.txt', sep=r'\s+', header=None)[0].to_numpy(float)
    assert test.unit.nunique() == len(raw)
    return train, test, raw


def train_windows(df, feats, W, stride):
    X, y, u, pair = [], [], [], []
    for unit, g in df.groupby('unit'):
        g = g.sort_values('cycle')
        v = g[feats].to_numpy(np.float32)
        r = g['RUL'].to_numpy(np.float32)
        if len(v) < W:
            v = np.vstack([np.repeat(v[:1], W - len(v), 0), v])
            r = np.concatenate([np.full(W - len(g), r[0], np.float32), r])
        idx = list(range(0, len(v) - W + 1, stride))
        for k, i in enumerate(idx):
            X.append(v[i:i + W])
            y.append(r[i + W - 1])
            u.append(unit)
            pair.append(k + 1 < len(idx))
    return np.stack(X), np.array(y, np.float32), np.array(u), np.array(pair, bool)


def eval_windows(df, feats, W, cap, per_unit, seed):
    rng = np.random.default_rng(seed)
    X, y, u = [], [], []
    for unit, g in df.groupby('unit'):
        g = g.sort_values('cycle')
        v = g[feats].to_numpy(np.float32)
        mc = int(g.cycle.max())
        if len(v) <= W:
            continue
        for c in rng.choice(np.arange(W - 1, len(v)), size=min(per_unit, len(v) - W + 1), replace=False):
            X.append(v[c - W + 1:c + 1])
            y.append(min(mc - int(g.cycle.iloc[c]), cap))
            u.append(unit)
    return np.stack(X), np.array(y, np.float32), np.array(u)


def last_windows(df, feats, W):
    X, u, last = [], [], []
    for unit, g in df.groupby('unit'):
        g = g.sort_values('cycle')
        v = g[feats].to_numpy(np.float32)
        if len(v) < W:
            v = np.vstack([np.repeat(v[:1], W - len(v), 0), v])
        X.append(v[-W:])
        u.append(unit)
        last.append(int(g.cycle.max()))
    return np.stack(X), np.array(u), np.array(last)


def prepare(fd):
    cap, W = config.CAP, config.WINDOW
    train, test, raw = load_subset(fd)
    train['RUL'] = (train.groupby('unit').cycle.transform('max') - train.cycle).clip(upper=cap)
    units = np.sort(train.unit.unique())
    perm = np.random.default_rng(config.SPLIT_SEED).permutation(units)
    nc = int(round(config.CAL_FRAC * len(units)))
    cal_u, val_u, tr_u = perm[:nc], perm[nc:2 * nc], perm[2 * nc:]
    tr, val, cal = (train[train.unit.isin(s)].copy() for s in (tr_u, val_u, cal_u))
    feats = [c for c in SENSORS if tr[c].std() > 1e-9]
    n_reg = config.REGIMES[fd]
    if n_reg > 1:
        km = KMeans(n_clusters=n_reg, n_init=10, random_state=0).fit(tr[OPS])
        for d in (tr, val, cal, test):
            d['regime'] = km.predict(d[OPS])
    else:
        for d in (tr, val, cal, test):
            d['regime'] = 0
    mu, sd = tr.groupby('regime')[feats].mean(), tr.groupby('regime')[feats].std()
    for d in (tr, val, cal, test):
        m = mu.loc[d.regime].to_numpy()
        s = sd.loc[d.regime].to_numpy()
        z = (d[feats].to_numpy(float) - m) / np.where(s < 1e-12, 1, s)
        z[:, (sd.to_numpy() < 1e-12).any(0)] = 0.0
        d[feats] = z
    test['RUL'] = 0.0
    out = dict(fd=fd, cap=cap, W=W, feats=feats, raw=raw, n_units=len(units), split=dict(train=len(tr_u), val=len(val_u), cal=len(cal_u)))
    out['Xtr'], out['ytr'], out['utr'], out['pair'] = train_windows(tr, feats, W, config.STRIDE)
    out['Xv'], out['yv'], _ = eval_windows(val, feats, W, cap, config.VAL_PER_UNIT, 0)
    out['Xc'], out['yc'], out['uc'] = eval_windows(cal, feats, W, cap, config.CAL_PER_UNIT, 1)
    out['Xte'], out['ute'], out['test_len'] = last_windows(test, feats, W)
    out['Xte_seq'], _, _, out['te_pair'] = train_windows(test, feats, W, config.STRIDE)
    assert len(out['ute']) == len(raw) and np.array_equal(out['ute'], np.sort(test.unit.unique()))
    return out
