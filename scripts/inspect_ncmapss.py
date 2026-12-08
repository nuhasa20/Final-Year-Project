import json
import os
import subprocess
import sys
import zipfile
from pathlib import Path

import numpy as np

OUT = Path('data/ncmapss')
OUT.mkdir(parents=True, exist_ok=True)
RES = Path('results/NCMAPSS_faults')
RES.mkdir(parents=True, exist_ok=True)
FOLDER = os.environ.get('NC_GDRIVE_FOLDER', '1HtnDBGhMoAe53hl3t1XeCO9Z8IKd3-Q-')


def note(t, m, lvl='notice'):
    print(f'::{lvl} title={t}::{str(m)[:400]}'.replace('\n', ' '), flush=True)


def get_zip():
    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'gdown'], check=True)
    import gdown
    files = gdown.download_folder(id=FOLDER, skip_download=True, quiet=True, use_cookies=False)
    cand = [f for f in files if any(k in f.path.lower() for k in ('n-cmapss', '17.', 'data set 2', 'data set-2'))]
    note('candidates', [f.path for f in cand])
    hit = [f for f in cand if f.path.lower().endswith('.zip')] or cand
    dest = OUT / Path(hit[0].path).name
    gdown.download(id=hit[0].id, output=str(dest), quiet=True)
    note('downloaded', f'{dest} {dest.stat().st_size}')
    return dest


def describe(path):
    import h5py
    info = {'file': path.name, 'datasets': {}}
    with h5py.File(path, 'r') as f:
        for k in f.keys():
            info['datasets'][k] = list(f[k].shape)
        def names(k):
            try:
                return [x.decode() if isinstance(x, bytes) else str(x) for x in np.array(f[k]).ravel()]
            except KeyError:
                return None
        info['T_var'] = names('T_var')
        info['A_var'] = names('A_var')
        info['units'] = {}
        for split in ('dev', 'test'):
            if f'A_{split}' not in f or f'T_{split}' not in f:
                continue
            A = f[f'A_{split}'][:, :2]
            T = f[f'T_{split}']
            unit = A[:, 0].astype(int)
            cyc = A[:, 1].astype(int)
            for u in np.unique(unit):
                idx = np.flatnonzero(unit == u)
                first, last = int(idx[0]), int(idx[-1])
                info['units'][f'{split}:{u}'] = dict(
                    cycles=int(cyc[idx].max()),
                    T_first=np.round(np.array(T[first]), 4).tolist(),
                    T_last=np.round(np.array(T[last]), 4).tolist())
    return info


zp = get_zip()
out = []
with zipfile.ZipFile(zp) as z:
    names = sorted(n for n in z.namelist() if n.endswith('.h5'))
    note('zip-members', names)
    for n in names:
        target = OUT / Path(n).name
        with z.open(n) as src, open(target, 'wb') as dst:
            while chunk := src.read(1 << 24):
                dst.write(chunk)
        try:
            out.append(describe(target))
            note('described', target.name)
        except Exception as e:
            note('describe-failed', f'{target.name}: {e!r}', 'warning')
        target.unlink()
json.dump(out, open(RES / 'inspect.json', 'w'), indent=1)
print(json.dumps([{k: v for k, v in o.items() if k != 'units'} for o in out], indent=1))
