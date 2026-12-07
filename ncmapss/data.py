import h5py
import numpy as np
import pandas as pd

from . import cfg


def _names(f, key, n, default):
    try:
        v = [x.decode() if isinstance(x, bytes) else str(x) for x in np.array(f[key]).ravel()]
        if len(v) == n:
            return v
    except KeyError:
        pass
    return default


def cycle_table(path, split):
    """One row per (unit, flight cycle): mean/std of every W and X_s channel + health state + RUL."""
    k = cfg.SUBSAMPLE
    with h5py.File(path, 'r') as f:
        W = f[f'W_{split}'][::k]
        Xs = f[f'X_s_{split}'][::k]
        A = f[f'A_{split}'][::k]
        wn = _names(f, 'W_var', W.shape[1], [f'{i}' for i in range(W.shape[1])])
        sn = _names(f, 'X_s_var', Xs.shape[1], [f'{i}' for i in range(Xs.shape[1])])
        an = _names(f, 'A_var', A.shape[1], ['unit', 'cycle', 'Fc', 'hs'][:A.shape[1]])
    feats = [f'w_{n}' for n in wn] + [f's_{n}' for n in sn]
    df = pd.DataFrame(np.hstack([W, Xs]).astype(np.float32), columns=feats)
    a = pd.DataFrame(A, columns=an)
    df['unit'] = a['unit'].astype(int).to_numpy()
    df['cycle'] = a['cycle'].astype(int).to_numpy()
    df['hs'] = a['hs'].astype(int).to_numpy()
    g = df.groupby(['unit', 'cycle'], sort=True)
    out = pd.concat([g[feats].mean().add_suffix('_m'), g[feats].std().fillna(0).add_suffix('_sd')], axis=1)
    out['hs'] = g['hs'].min()
    out = out.reset_index()
    out['rul'] = out.groupby('unit').cycle.transform('max') - out.cycle
    return out


def _windows(d, feats, W):
    X, rul, deg, imm, unit = [], [], [], [], []
    for u, g in d.groupby('unit'):
        g = g.sort_values('cycle')
        v = g[feats].to_numpy(np.float32)
        r = g['rul'].to_numpy(np.float32)
        h = g['hs'].to_numpy()
        for i in range(W - 1, len(v)):
            X.append(v[i - W + 1:i + 1])
            rul.append(min(r[i], cfg.CAP))
            deg.append(float(h[i] == 0))
            imm.append(float(r[i] <= cfg.HORIZON))
            unit.append(u)
    return dict(X=np.stack(X), rul=np.array(rul, np.float32), deg=np.array(deg, np.float32),
                imm=np.array(imm, np.float32), unit=np.array(unit))


def prepare(path):
    dev, test = cycle_table(path, 'dev'), cycle_table(path, 'test')
    units = np.sort(dev.unit.unique())
    assert cfg.VAL_UNITS < len(units), 'not enough dev units for a validation split'
    perm = np.random.default_rng(cfg.SPLIT_SEED).permutation(units)
    val_u, tr_u = perm[:cfg.VAL_UNITS], perm[cfg.VAL_UNITS:]
    tr = dev[dev.unit.isin(tr_u)]
    skip = {'hs', 'unit', 'cycle', 'rul'}
    feats = [c for c in dev.columns if c not in skip and tr[c].std() > 1e-9]
    mu, sd = tr[feats].mean(), tr[feats].std()

    def norm(d):
        d = d.copy()
        d[feats] = ((d[feats] - mu) / sd).astype(np.float32)
        return d

    D = dict(feats=feats, train_units=tr_u.tolist(), val_units=val_u.tolist(),
             test_units=np.sort(test.unit.unique()).tolist())
    D['tr'] = _windows(norm(tr), feats, cfg.WINDOW)
    D['val'] = _windows(norm(dev[dev.unit.isin(val_u)]), feats, cfg.WINDOW)
    D['te'] = _windows(norm(test), feats, cfg.WINDOW)
    return D
