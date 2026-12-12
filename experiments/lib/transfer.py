import glob

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

from cmapss import config
from ncmapss.config import RESULTS

SENS = ['T24', 'T30', 'T50', 'P15', 'P2', 'Ps30', 'Nf', 'Nc']
CM = dict(T24='s2', T30='s3', T50='s4', P15='s6', P2='s5', Ps30='s11', Nf='s8', Nc='s9')
COND = ['alt', 'Mach', 'TRA']
BASE = 10
CAP = 60


def harmonise(df, sens_cols, cond_cols):
    X = df[sens_cols].to_numpy(float)
    first = (df.groupby('uid').cumcount() < BASE).to_numpy()
    Z = np.zeros_like(X)
    reg = make_pipeline(PolynomialFeatures(2), StandardScaler(), Ridge(alpha=1.0))
    reg.fit(df.loc[first, cond_cols].to_numpy(float), X[first])
    R = X - reg.predict(df[cond_cols].to_numpy(float))
    R = pd.DataFrame(R, index=df.index)
    base = R[first].groupby(df.uid[first]).mean()
    D = R - base.loc[df.uid].to_numpy()
    s = D.std().to_numpy().copy()
    s[s < 1e-9] = 1.0
    return (D / s).to_numpy(np.float32)


def load_cmapss():
    parts = []
    for fd in config.SUBSETS:
        cols = ['unit', 'cycle', 'op1', 'op2', 'op3'] + [f's{i}' for i in range(1, 22)]
        d = pd.read_csv(config.DATA_DIR / f'train_{fd}.txt', sep=r'\s+', header=None, names=cols)
        d['uid'] = fd + '_' + d.unit.astype(str)
        d = d.sort_values(['uid', 'cycle']).reset_index(drop=True)
        d['rul'] = d.groupby('uid').cycle.transform('max') - d.cycle
        Z = harmonise(d, [CM[s] for s in SENS], ['op1', 'op2', 'op3'])
        o = d[['uid', 'cycle', 'rul']].copy()
        o[SENS] = Z
        o['file'] = fd
        parts.append(o)
    d = pd.concat(parts, ignore_index=True)
    d['y'] = d.rul.clip(upper=CAP)
    return d


def load_ncmapss():
    parts = []
    for f in sorted(glob.glob(str(RESULTS / 'cycles_DS*.csv.gz'))):
        d = pd.read_csv(f, usecols=['file', 'split', 'unit', 'cycle', 'rul'] + [f's_{s}_m' for s in SENS] + [f'w_{c}_m' for c in COND])
        d['uid'] = d.file + '_' + d.unit.astype(str)
        d = d.sort_values(['uid', 'cycle']).reset_index(drop=True)
        Z = harmonise(d, [f's_{s}_m' for s in SENS], [f'w_{c}_m' for c in COND])
        o = d[['uid', 'file', 'split', 'cycle', 'rul']].copy()
        o[SENS] = Z
        parts.append(o)
    d = pd.concat(parts, ignore_index=True)
    d['y'] = d.rul.clip(upper=CAP)
    return d


def windows(df, W):
    Z = df[SENS].to_numpy(np.float32)
    out = np.zeros((len(df), W, len(SENS)), np.float32)
    for u, ix in df.groupby('uid').indices.items():
        ix = ix[np.argsort(df.cycle.to_numpy()[ix])]
        z = Z[ix]
        pad = np.vstack([np.repeat(z[:1], W - 1, 0), z])
        for k, i in enumerate(ix):
            out[i] = pad[k:k + W]
    return out
