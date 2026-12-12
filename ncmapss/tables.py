import glob

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

from .config import EXTRA, RESULTS, XV

THR = 0.002
BASE = 10
ROLL = 8
MODULES = ['fan', 'LPC', 'HPC', 'HPT', 'LPT']
GROUPS = {
    'fan': 'fan',
    'LPC+HPC': 'compressor',
    'HPC': 'compressor',
    'HPT': 'turbine',
    'LPT': 'turbine',
    'HPT+LPT': 'turbine',
    'fan+LPC+HPC+HPT+LPT': 'all_modules',
}


def load(use_xv=XV, use_extra=EXTRA):
    d = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(str(RESULTS / 'cycles_*.csv.gz')))], ignore_index=True)
    d['uid'] = d.file + '_' + d.unit.astype(str)
    d = d.sort_values(['uid', 'cycle']).reset_index(drop=True)
    health = [c for c in d.columns if c.startswith('h_')]
    final = d.groupby('uid').tail(1).set_index('uid')
    label = {u: '+'.join(m for m in MODULES if any(abs(r[c]) > THR for c in health if c.startswith('h_' + m)))
             for u, r in final.iterrows()}
    d['pat'] = d.uid.map(label)
    d['grp'] = d.pat.map(GROUPS)
    tails = ('_m', '_sd', '_mn', '_mx', '_f0', '_f1') if use_extra else ('_m', '_sd')
    sens = [c for c in d.columns if (c.startswith('s_') or (use_xv and c.startswith('v_'))) and c.endswith(tails)]
    cond = [c for c in d.columns if c.startswith('w_') and c.endswith('_m')]
    healthy = d.groupby('uid').cumcount() < BASE
    model = make_pipeline(StandardScaler(), PolynomialFeatures(2), Ridge(alpha=1.0)).fit(d.loc[healthy, cond], d.loc[healthy, sens])
    res = pd.DataFrame(d[sens].to_numpy() - model.predict(d[cond]), columns=[c + '_r' for c in sens])
    res['uid'] = d.uid
    feat = []
    for c in [c for c in res.columns if c.endswith('_r')]:
        base = res.groupby('uid')[c].transform(lambda x: x.iloc[:BASE].mean())
        d[c + '_d'] = (res[c] - base).groupby(res.uid).transform(lambda x: x.rolling(ROLL, min_periods=1).mean())
        feat.append(c + '_d')
    d['frac'] = d.cycle / d.groupby('uid').cycle.transform('max')
    d = d[d.cycle > BASE].reset_index(drop=True)
    return d, feat
