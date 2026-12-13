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

from ncmapss.config import SUFFIX
RES = Path(__file__).resolve().parent / 'results'
RES.mkdir(exist_ok=True)
from experiments.lib.prob import C, TAUS, evaluate
from ncmapss.tables import load
from cmapss.models import QLSTM, pinball, predict

torch.set_num_threads(2)
W = int(os.environ.get('LSTM_W', 10))
SEEDS = int(os.environ.get('LSTM_SEEDS', 3))
EPOCHS = 40
HID = int(os.environ.get('LSTM_HID', 32))
WD = float(os.environ.get('LSTM_WD', 0))
TAG = os.environ.get('LSTM_TAG', '')
d, feat = load()
d['t'] = d.cycle / 100.0
d['y'] = d.rul.clip(upper=C)
cols = feat + ['t']
dev, te = d[d.split == 'dev'].reset_index(drop=True), d[d.split == 'test'].reset_index(drop=True)
mu, sd = dev[cols].mean(), dev[cols].std().replace(0, 1)


def windows(df):
    Z = ((df[cols] - mu) / sd).fillna(0).to_numpy(np.float32)
    out = np.zeros((len(df), W, len(cols)), np.float32)
    for u, ix in df.groupby('uid').indices.items():
        ix = ix[np.argsort(df.cycle.to_numpy()[ix])]
        z = Z[ix]
        pad = np.vstack([np.repeat(z[:1], W - 1, 0), z])
        for k, i in enumerate(ix):
            out[i] = pad[k:k + W]
    return out


Xd, Xt = windows(dev), windows(te)
yd = (dev.y.to_numpy() / C).astype(np.float32)
tt = torch.tensor(TAUS, dtype=torch.float32)


def train(Xa, ya, Xv, yv, seed):
    torch.manual_seed(seed)
    m = QLSTM(Xa.shape[2], HID)
    opt = torch.optim.Adam(m.parameters(), 1e-3, weight_decay=WD)
    Xa, ya, Xv, yv = map(torch.from_numpy, (Xa, ya, Xv, yv))
    best, bst = 1e9, None
    for ep in range(EPOCHS):
        m.train()
        perm = torch.randperm(len(Xa))
        for b in range(0, len(Xa), 128):
            ii = perm[b:b + 128]
            opt.zero_grad()
            pinball(m(Xa[ii]), ya[ii], tt).backward()
            nn.utils.clip_grad_norm_(m.parameters(), 5.0)
            opt.step()
        m.eval()
        with torch.no_grad():
            v = float(pinball(m(Xv), yv, tt))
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
    ps_b, ps_t = [], []
    for s in range(SEEDS):
        m = train(Xd[ta], yd[ta], Xd[va], yd[va], 100 * fold + s)
        ps_b.append(predict(m, Xd[b], C))
        ps_t.append(predict(m, Xt, C))
    oof[b] = np.sort(np.mean(ps_b, 0), 1)
    qte.append(np.mean(ps_t, 0))
    print('fold', fold, round(time.time() - t0), 's', flush=True)
qte_all = np.sort(np.mean(qte, 0), 1)
res = evaluate(dev, te, oof, qte_all, RES / f'lstm{TAG}{SUFFIX}.json')
m70 = (dev.rul <= 70).to_numpy()
res['dev_oof_pinball'] = float(pinball(torch.from_numpy(oof[m70] / C).float(), torch.from_numpy(yd[m70]), tt))
res['config'] = dict(W=W, HID=HID, SEEDS=SEEDS, WD=WD)
json.dump(res, open(RES / f'lstm{TAG}{SUFFIX}.json', 'w'), indent=1)
print('dev pinball', res['dev_oof_pinball'])
print('all-rows rmse', res['all_rows_rmse_capped'])
