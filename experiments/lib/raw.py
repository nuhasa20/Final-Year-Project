import subprocess
import zipfile
from pathlib import Path

import h5py
import numpy as np

from ncmapss.config import ROOT
from ncmapss.extract import OUT, REPO, TAG, names, open_ok

L = 128
RAW = ROOT / 'data' / 'ncmapss_raw'


def resample(Z, start, end):
    n = end - start
    if n >= L:
        e = np.linspace(0, n, L + 1).astype(int)
        return np.add.reduceat(Z[start:end], e[:-1], axis=0) / np.diff(e)[:, None]
    return Z[start + np.linspace(0, n - 1, L).round().astype(int)]


def flights(path, split, tag):
    with h5py.File(path, 'r') as f:
        A = f[f'A_{split}'][:]
        sn = names(f, 'X_s_var', f[f'X_s_{split}'].shape[1])
        vn = names(f, 'X_v_var', f[f'X_v_{split}'].shape[1])
        wn = names(f, 'W_var', f[f'W_{split}'].shape[1])
        Z = np.hstack([f[f'W_{split}'][:], f[f'X_s_{split}'][:], f[f'X_v_{split}'][:]]).astype(np.float32)
    ch = [f'w_{n}' for n in wn] + [f's_{n}' for n in sn] + [f'v_{n}' for n in vn]
    key = A[:, 0].astype(np.int64) * 100000 + A[:, 1].astype(np.int64)
    cut = np.flatnonzero(np.diff(key)) + 1
    st = np.concatenate([[0], cut])
    en = np.concatenate([cut, [len(key)]])
    X = np.stack([resample(Z, a, b) for a, b in zip(st, en)]).astype(np.float32)
    return dict(X=X, unit=A[st, 0].astype(int), cycle=A[st, 1].astype(int), fname=np.array([tag] * len(st)),
                split=np.array([split] * len(st)), ch=np.array(ch))


def run():
    OUT.mkdir(parents=True, exist_ok=True)
    RAW.mkdir(parents=True, exist_ok=True)
    assets = subprocess.run(['gh', 'release', 'view', TAG, '--repo', REPO, '--json', 'assets', '-q', '.assets[].name'],
                            check=True, capture_output=True, text=True).stdout.split()
    for a in sorted(assets):
        if not a.endswith('.zip'):
            continue
        tag = a.split('_')[1].split('.')[0].split('-')[0]
        if (RAW / f'{tag}.npz').exists():
            continue
        subprocess.run(['gh', 'release', 'download', TAG, '--repo', REPO, '-p', a, '-D', str(OUT), '--clobber'], check=True)
        with zipfile.ZipFile(OUT / a) as z:
            for n in z.namelist():
                if not n.endswith('.h5'):
                    continue
                z.extract(n, OUT)
                h5 = OUT / n
                open_ok(h5)
                parts = []
                for sp in ('dev', 'test'):
                    try:
                        parts.append(flights(h5, sp, tag))
                    except Exception as e:
                        print('SKIPPED', tag, sp, repr(e)[:150], flush=True)
                if parts:
                    np.savez(RAW / f'{tag}.npz', **{k: np.concatenate([p[k] for p in parts]) if k != 'ch' else parts[0][k] for k in parts[0]})
                    print('done', tag, sum(len(p['unit']) for p in parts), flush=True)
                h5.unlink()
        (OUT / a).unlink()


def load_all():
    parts = [np.load(p) for p in sorted(RAW.glob('*.npz'))]
    return {k: np.concatenate([p[k] for p in parts]) for k in ('X', 'unit', 'cycle', 'fname', 'split')}, list(parts[0]['ch'])
