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
from experiments.lib.transfer import SENS, load_cmapss, load_ncmapss, windows
from cmapss.models import pinball

torch.set_num_threads(int(os.environ.get('THREADS', 4)))
W = 5
HID = 64
SEEDS = int(os.environ.get('TR_SEEDS', 3))
LOFO_SEEDS = int(os.environ.get('TR_LOFO_SEEDS', 2))
PRE_EPOCHS = 25
FT_EPOCHS = 40
tt = torch.tensor(TAUS, dtype=torch.float32)

cm, nc = load_cmapss(), load_ncmapss()
cm = cm[cm.rul <= 90].reset_index(drop=True)
Xc = windows(cm, W)
yc = (cm.y.to_numpy() / C).astype(np.float32)
nc['t'] = nc.cycle / 100.0
Xn = windows(nc, W)
yn = (nc.y.to_numpy() / C).astype(np.float32)
Tn = nc.t.to_numpy(np.float32)
dm = (nc.split == 'dev').to_numpy()
print('cmapss windows', Xc.shape, 'ncmapss', Xn.shape, flush=True)


class QM(nn.Module):
    def __init__(s, c, h=HID, k=len(TAUS)):
        super().__init__()
        s.lstm = nn.LSTM(c, h, batch_first=True)
        s.head = nn.Sequential(nn.Linear(h + 2, 32), nn.ReLU(), nn.Linear(32, k))

    def forward(s, x, t, f):
        o, _ = s.lstm(x)
        o = s.head(torch.cat([o[:, -1], t[:, None], f[:, None]], 1))
        inc = torch.cumsum(nn.functional.softplus(o[:, 1:]) * 0.05, 1)
        return o[:, :1] + torch.cat([torch.zeros_like(o[:, :1]), inc], 1)


def tens(*a):
    return [torch.from_numpy(np.ascontiguousarray(x)) for x in a]


def fit(model, train, val, epochs, lr, extra=None, seed=0):
    Xa, Ta, Fa, ya = tens(*train)
    Xv, Tv, Fv, yv = tens(*val)
    if extra is not None:
        Xe, Te, Fe, ye = tens(*extra)
    opt = torch.optim.Adam(model.parameters(), lr, weight_decay=1e-4)
    g = torch.Generator().manual_seed(seed)
    best, bst = 1e9, None
    for ep in range(epochs):
        model.train()
        if extra is not None:
            pick = torch.randint(0, len(Xe), (min(len(Xe), 2 * len(Xa)),), generator=g)
            X, T, F, y = torch.cat([Xa, Xe[pick]]), torch.cat([Ta, Te[pick]]), torch.cat([Fa, Fe[pick]]), torch.cat([ya, ye[pick]])
        else:
            X, T, F, y = Xa, Ta, Fa, ya
        perm = torch.randperm(len(X), generator=g)
        for b in range(0, len(X), 128):
            ii = perm[b:b + 128]
            opt.zero_grad()
            pinball(model(X[ii], T[ii], F[ii]), y[ii], tt).backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
        model.eval()
        with torch.no_grad():
            v = float(pinball(model(Xv, Tv, Fv), yv, tt))
        if v < best:
            best, bst = v, {k: x.clone() for k, x in model.state_dict().items()}
    model.load_state_dict(bst)
    return model


def predict(model, X, T):
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(X), 1024):
            x, t = tens(X[i:i + 1024], T[i:i + 1024])
            out.append(model(x, t, torch.ones(len(x))).numpy())
    return np.concatenate(out) * C


def cm_pack(ix, flag):
    return (Xc[ix], np.zeros(len(ix), np.float32), np.full(len(ix), flag, np.float32), yc[ix])


def nc_pack(ix):
    return (Xn[ix], Tn[ix], np.ones(len(ix), np.float32), yn[ix])


rng0 = np.random.default_rng(0)
cu = cm.uid.unique()
val_cu = set(rng0.choice(cu, len(cu) // 10, replace=False))
cvm = cm.uid.isin(val_cu).to_numpy()
cm_tr, cm_va = np.flatnonzero(~cvm), np.flatnonzero(cvm)
pre = {}
t0 = time.time()
for s in range(max(SEEDS, LOFO_SEEDS)):
    torch.manual_seed(s)
    pre[s] = fit(QM(len(SENS)), cm_pack(cm_tr, 0), cm_pack(cm_va, 0), PRE_EPOCHS, 1e-3, seed=s).state_dict()
    print('pretrained', s, round(time.time() - t0), 's', flush=True)


def build(variant, ta, va, seed):
    torch.manual_seed(seed)
    m = QM(len(SENS))
    if variant == 'pretrain':
        m.load_state_dict(pre[seed % len(pre)])
        return fit(m, nc_pack(ta), nc_pack(va), FT_EPOCHS, 5e-4, seed=seed)
    if variant == 'joint':
        return fit(m, nc_pack(ta), nc_pack(va), FT_EPOCHS, 1e-3, extra=cm_pack(cm_tr, 0), seed=seed)
    return fit(m, nc_pack(ta), nc_pack(va), FT_EPOCHS, 1e-3, seed=seed)


def val_split(idx, rng):
    us = nc.uid.iloc[idx].unique()
    vu = set(rng.choice(us, max(3, len(us) // 8), replace=False))
    vm = nc.uid.iloc[idx].isin(vu).to_numpy()
    return idx[~vm], idx[vm]


dev, te = nc[dm].reset_index(drop=True), nc[~dm].reset_index(drop=True)
di, ti = np.flatnonzero(dm), np.flatnonzero(~dm)
summary = {}
for variant in ('scratch', 'pretrain', 'joint'):
    rng = np.random.default_rng(0)
    oof = np.zeros((len(dev), len(TAUS)))
    qte = []
    for fold, (a, b) in enumerate(GroupKFold(5).split(dev, groups=dev.uid)):
        ta, va = val_split(di[a], rng)
        pb, pt = [], []
        for s in range(SEEDS):
            m = build(variant, ta, va, 100 * fold + s)
            pb.append(predict(m, Xn[di[b]], Tn[di[b]]))
            pt.append(predict(m, Xn[ti], Tn[ti]))
        oof[b] = np.sort(np.mean(pb, 0), 1)
        qte.append(np.mean(pt, 0))
        print(variant, 'fold', fold, round(time.time() - t0), 's', flush=True)
    res = evaluate(dev, te, oof, np.sort(np.mean(qte, 0), 1), RES / f'transfer_{variant}.json')
    i50 = list(TAUS).index(0.5)
    lofo = {}
    for fl in sorted(nc.file.unique()):
        hold = np.flatnonzero((nc.file == fl).to_numpy())
        rest = np.flatnonzero((nc.file != fl).to_numpy())
        ta, va = val_split(rest, np.random.default_rng(1))
        ps = [predict(build(variant, ta, va, 1000 + s), Xn[hold], Tn[hold])[:, i50] for s in range(LOFO_SEEDS)]
        p = np.mean(ps, 0)
        lofo[fl] = float(np.sqrt(np.mean((p - nc.y.to_numpy()[hold]) ** 2)))
        print(variant, 'lofo', fl, round(lofo[fl], 2), round(time.time() - t0), 's', flush=True)
    res['lofo_rmse_by_file'] = lofo
    res['lofo_rmse_mean'] = float(np.mean(list(lofo.values())))
    json.dump(res, open(RES / f'transfer_{variant}.json', 'w'), indent=1)
    summary[variant] = dict(snapshot_rmse=res['rmse_capped']['mean'], all_rows_rmse=res['all_rows_rmse_capped'], cov90_cal=res['cov90_cal']['mean'], lofo_mean=res['lofo_rmse_mean'])
    print(variant, summary[variant], flush=True)
json.dump(summary, open(RES / 'transfer_summary.json', 'w'), indent=1)
