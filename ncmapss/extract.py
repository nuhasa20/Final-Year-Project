import os
import subprocess
import zipfile
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

from .config import RESULTS as RES, ROOT

OUT = ROOT / 'data' / 'ncmapss'

K = 10
REPO = os.environ.get('GITHUB_REPOSITORY', 'nuhasa20/Final-Year-Project')
TAG = 'ncmapss-ds01-ds08'


def names(f, key, n):
    try:
        v = [x.decode() if isinstance(x, bytes) else str(x) for x in np.array(f[key]).ravel()]
        if len(v) == n:
            return v
    except KeyError:
        pass
    return [str(i) for i in range(n)]


def open_ok(path):
    import re
    try:
        h5py.File(path, 'r').close()
    except OSError as e:
        m = re.search(r'eof = (\d+).*stored_eof = (\d+)', str(e))
        if not m:
            raise
        have, want = int(m.group(1)), int(m.group(2))
        print('padding', path, want - have, 'bytes', flush=True)
        with open(path, 'ab') as f:
            f.write(b'\0' * (want - have))


def table(path, split, tag):
    with h5py.File(path, 'r') as f:
        W, Xs, Xv, A, T = (f[f'{p}_{split}'][::K] for p in ('W', 'X_s', 'X_v', 'A', 'T'))
        wn, sn, vn, tn = names(f, 'W_var', W.shape[1]), names(f, 'X_s_var', Xs.shape[1]), names(f, 'X_v_var', Xv.shape[1]), names(f, 'T_var', T.shape[1])
    feats = [f'w_{n}' for n in wn] + [f's_{n}' for n in sn] + [f'v_{n}' for n in vn]
    df = pd.DataFrame(np.hstack([W, Xs, Xv]).astype(np.float32), columns=feats)
    tcols = [f'h_{n}' for n in tn]
    for i, c in enumerate(tcols):
        df[c] = T[:, i].astype(np.float32)
    df['unit'] = A[:, 0].astype(int)
    df['cycle'] = A[:, 1].astype(int)
    g = df.groupby(['unit', 'cycle'], sort=True)
    sv = [c for c in feats if c.startswith('s_') or c.startswith('v_')]
    ag = g[sv].agg(['min', 'max', 'first', 'last'])
    ag.columns = [f'{a}_{ {"min": "mn", "max": "mx", "first": "f0", "last": "f1"}[b]}' for a, b in ag.columns]
    out = pd.concat([g[feats].mean().add_suffix('_m'), g[feats].std().fillna(0).add_suffix('_sd'), ag, g[tcols].mean(), g.size().rename('n')], axis=1).reset_index()
    out['rul'] = out.groupby('unit').cycle.transform('max') - out.cycle
    out.insert(0, 'split', split)
    out.insert(0, 'file', tag)
    return out


def run():
    OUT.mkdir(parents=True, exist_ok=True)
    RES.mkdir(parents=True, exist_ok=True)
    assets = subprocess.run(['gh', 'release', 'view', TAG, '--repo', REPO, '--json', 'assets', '-q', '.assets[].name'],
                            check=True, capture_output=True, text=True).stdout.split()
    for a in sorted(assets):
        if not a.endswith('.zip'):
            continue
        tag0 = a.split('_')[1].split('.')[0].split('-')[0]
        path0 = RES / f'cycles_{tag0}.csv.gz'
        if path0.exists() and 'n' in pd.read_csv(path0, nrows=0).columns:
            continue
        subprocess.run(['gh', 'release', 'download', TAG, '--repo', REPO, '-p', a, '-D', str(OUT), '--clobber'], check=True)
        with zipfile.ZipFile(OUT / a) as z:
            for n in z.namelist():
                if n.endswith('.h5'):
                    z.extract(n, OUT)
                    h5 = OUT / n
                    open_ok(h5)
                    tag = Path(n).stem.split('_')[1].split('-')[0]
                    parts = []
                    for sp in ('dev', 'test'):
                        try:
                            parts.append(table(h5, sp, tag))
                        except Exception as e:
                            print('SKIPPED', tag, sp, repr(e)[:150], flush=True)
                    if not parts:
                        h5.unlink()
                        continue
                    d = pd.concat(parts)
                    d.to_csv(RES / f'cycles_{tag}.csv.gz', index=False, float_format='%.5g')
                    print('done', tag, d.shape, flush=True)
                    h5.unlink()
        (OUT / a).unlink()
