import json
import os
import sys
import time
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
warnings.filterwarnings('ignore')

import numpy as np
import torch
import torch.nn as nn
from sklearn.model_selection import GroupKFold

RES = Path(__file__).resolve().parent / 'results'
RES.mkdir(exist_ok=True)
from experiments.lib.prob import C, TAUS, evaluate
from experiments.lib.raw import load_all
from ncmapss.tables import load
from cmapss.models import pinball, predict

torch.set_num_threads(int(os.environ.get('THREADS', 4)))
USE_V = os.environ.get('RAW_XV') == '1'
SEEDS = int(os.environ.get('RAW_SEEDS', 3))
EPOCHS = int(os.environ.get('RAW_EPOCHS', 30))
TAG = '_raw' + ('_xv' if USE_V else '')

d, _ = load(use_xv=False, use_extra=False)
d['y'] = d.rul.clip(upper=C)
d['t'] = d.cycle / 100.0
raw, ch = load_all()
keep = [i for i, c in enumerate(ch) if c.startswith('w_') or c.startswith('s_') or (USE_V and c.startswith('v_'))]
index = {(f, int(u), int(c)): i for i, (f, u, c) in enumerate(zip(raw['fname'], raw['unit'], raw['cycle']))}
rows = np.array([index[(f, int(u), int(c))] for f, u, c in zip(d.file, d.unit, d.cycle)])
X = raw['X'][rows][:, :, keep]
dm = (d.split == 'dev').to_numpy()
mu, sd = X[dm].mean((0, 1)), X[dm].std((0, 1)) + 1e-6
X = ((X - mu) / sd).transpose(0, 2, 1).astype(np.float32)
tt = torch.tensor(TAUS, dtype=torch.float32)
dev, te = d[dm].reset_index(drop=True), d[~dm].reset_index(drop=True)
Xd, Xt = X[dm], X[~dm]
Td, Tt = dev.t.to_numpy(np.float32), te.t.to_numpy(np.float32)
yd = (dev.y.to_numpy() / C).astype(np.float32)
print('channels', len(keep), 'dev', Xd.shape, 'test', Xt.shape, flush=True)


class RawCNN(nn.Module):
    def __init__(s, c, k=len(TAUS)):
        super().__init__()
        s.conv = nn.Sequential(nn.Conv1d(c, 48, 7, padding=3), nn.ReLU(), nn.MaxPool1d(2), nn.Conv1d(48, 64, 5, padding=2), nn.ReLU(), nn.MaxPool1d(2),
                               nn.Conv1d(64, 64, 3, padding=1), nn.ReLU(), nn.AdaptiveAvgPool1d(1), nn.Flatten())
        s.head = nn.Sequential(nn.Dropout(0.2), nn.Linear(65, 32), nn.ReLU(), nn.Linear(32, k))

    def forward(s, x, t):
        o = s.head(torch.cat([s.conv(x), t[:, None]], 1))
        inc = torch.cumsum(nn.functional.softplus(o[:, 1:]) * 0.05, 1)
        return o[:, :1] + torch.cat([torch.zeros_like(o[:, :1]), inc], 1)


def pred(m, A, T):
    m.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(A), 512):
            out.append(m(torch.from_numpy(A[i:i + 512]), torch.from_numpy(T[i:i + 512])).numpy())
    return np.concatenate(out) * C


def train(ia, iv, seed):
    torch.manual_seed(seed)
    m = RawCNN(Xd.shape[1])
    opt = torch.optim.Adam(m.parameters(), 1e-3, weight_decay=1e-4)
    Xa, Ta, ya = torch.from_numpy(Xd[ia]), torch.from_numpy(Td[ia]), torch.from_numpy(yd[ia])
    Xv, Tv, yv = torch.from_numpy(Xd[iv]), torch.from_numpy(Td[iv]), torch.from_numpy(yd[iv])
    best, bst = 1e9, None
    for ep in range(EPOCHS):
        m.train()
        perm = torch.randperm(len(Xa))
        for b in range(0, len(Xa), 64):
            ii = perm[b:b + 64]
            opt.zero_grad()
            pinball(m(Xa[ii], Ta[ii]), ya[ii], tt).backward()
            nn.utils.clip_grad_norm_(m.parameters(), 5.0)
            opt.step()
        m.eval()
        with torch.no_grad():
            v = float(pinball(m(Xv, Tv), yv, tt))
        if v < best:
            best, bst = v, {k: x.clone() for k, x in m.state_dict().items()}
    m.load_state_dict(bst)
    return m


oof = np.zeros((len(dev), len(TAUS)))
qte = []
t0 = time.time()
rng = np.random.default_rng(0)
for fold, (a, b) in enumerate(GroupKFold(5).split(dev, groups=dev.uid)):
    us = dev.uid.iloc[a].unique()
    vu = set(rng.choice(us, max(3, len(us) // 8), replace=False))
    vm = dev.uid.iloc[a].isin(vu).to_numpy()
    ta, va = a[~vm], a[vm]
    pb, pt = [], []
    for s in range(SEEDS):
        m = train(ta, va, 100 * fold + s)
        pb.append(pred(m, Xd[b], Td[b]))
        pt.append(pred(m, Xt, Tt))
    oof[b] = np.sort(np.mean(pb, 0), 1)
    qte.append(np.mean(pt, 0))
    print('fold', fold, round(time.time() - t0), 's', flush=True)
qte_all = np.sort(np.mean(qte, 0), 1)
res = evaluate(dev, te, oof, qte_all, RES / f'cnn{TAG}.json')
m70 = (dev.rul <= 70).to_numpy()
res['dev_oof_pinball'] = float(pinball(torch.from_numpy(oof[m70] / C).float(), torch.from_numpy(yd[m70]), tt))
json.dump(res, open(RES / f'cnn{TAG}.json', 'w'), indent=1)
print('all-rows rmse', res['all_rows_rmse_capped'], 'dev pinball', res['dev_oof_pinball'])
