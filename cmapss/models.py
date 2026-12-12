import time

import numpy as np
import torch
import torch.nn as nn

from cmapss import config


class QLSTM(nn.Module):
    def __init__(s, f, h=64, k=len(config.TAUS)):
        super().__init__()
        s.lstm = nn.LSTM(f, h, batch_first=True)
        s.head = nn.Sequential(nn.Linear(h, 32), nn.ReLU(), nn.Linear(32, k))

    def forward(s, x):
        o, _ = s.lstm(x)
        o = s.head(o[:, -1])
        inc = torch.cumsum(nn.functional.softplus(o[:, 1:]) * 0.05, 1)
        return o[:, :1] + torch.cat([torch.zeros_like(o[:, :1]), inc], 1)


class PointLSTM(nn.Module):
    def __init__(s, f, h=32):
        super().__init__()
        s.lstm = nn.LSTM(f, h, batch_first=True)
        s.head = nn.Sequential(nn.Linear(h, 16), nn.ReLU(), nn.Linear(16, 1))

    def forward(s, x):
        o, _ = s.lstm(x)
        return s.head(o[:, -1]).squeeze(-1)


class CNN(nn.Module):
    def __init__(s, f, h=32):
        super().__init__()
        s.net = nn.Sequential(nn.Conv1d(f, h, 5), nn.ReLU(), nn.Conv1d(h, h, 5), nn.ReLU(), nn.AdaptiveAvgPool1d(1), nn.Flatten(), nn.Linear(h, 16), nn.ReLU(), nn.Linear(16, 1))

    def forward(s, x):
        return s.net(x.transpose(1, 2)).squeeze(-1)


def pinball(q, y, taus_t):
    d = y[:, None] - q
    return torch.maximum(taus_t * d, (taus_t - 1) * d).mean()


def predict(m, X, scale=1.0, bs=4096):
    m.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(X), bs):
            out.append(m(torch.from_numpy(X[i:i + bs])).numpy())
    return np.concatenate(out) * scale


def train_quantile_ensemble(D, seeds, epochs, hidden, log=print):
    taus_t = torch.tensor(config.TAUS, dtype=torch.float32)
    C = D['cap']
    Xt, yt = torch.from_numpy(D['Xtr']), torch.from_numpy(D['ytr'] / C)
    Xv, yv = torch.from_numpy(D['Xv']), torch.from_numpy(D['yv'] / C)
    sets = dict(cal=D['Xc'], te=D['Xte'])
    allp = {k: [] for k in sets}
    info = []
    for seed in seeds:
        torch.manual_seed(seed)
        np.random.seed(seed)
        m = QLSTM(len(D['feats']), hidden)
        opt = torch.optim.Adam(m.parameters(), 1e-3)
        best, bst, t0 = 1e9, None, time.time()
        for ep in range(1, epochs + 1):
            m.train()
            perm = torch.randperm(len(Xt))
            for b in range(0, len(Xt) - 255, 256):
                ii = perm[b:b + 256]
                opt.zero_grad()
                pinball(m(Xt[ii]), yt[ii], taus_t).backward()
                nn.utils.clip_grad_norm_(m.parameters(), 5.0)
                opt.step()
            m.eval()
            with torch.no_grad():
                vl = float(pinball(m(Xv), yv, taus_t))
            if vl < best:
                best, bst, bep = vl, {k: v.clone() for k, v in m.state_dict().items()}, ep
        m.load_state_dict(bst)
        for k, X in sets.items():
            allp[k].append(predict(m, X, C))
        info.append(dict(seed=seed, best_epoch=bep, val_pinball=best, sec=round(time.time() - t0, 1)))
        log(info[-1])
    return {k: np.mean(v, 0) for k, v in allp.items()}, np.stack(allp['te']), info


def train_point(D, lam, eps, seed, epochs, batch=256, lr=1e-3):
    Xt, yt = torch.from_numpy(D['Xtr']), torch.from_numpy(D['ytr'])
    pair = D['pair']
    torch.manual_seed(seed)
    np.random.seed(seed)
    m = PointLSTM(len(D['feats']))
    opt = torch.optim.Adam(m.parameters(), lr)
    best, bst = 1e9, None
    for ep in range(1, epochs + 1):
        m.train()
        perm = torch.randperm(len(Xt))
        for b in range(0, len(Xt) - batch + 1, batch):
            ii = perm[b:b + batch]
            opt.zero_grad()
            loss = nn.functional.mse_loss(m(Xt[ii]), yt[ii])
            if lam:
                ix = ii[torch.from_numpy(pair[ii.numpy()])]
                if len(ix):
                    loss = loss + lam * torch.relu(m(Xt[ix + 1]) - m(Xt[ix]) - eps).square().mean()
            loss.backward()
            nn.utils.clip_grad_norm_(m.parameters(), 5.0)
            opt.step()
        vr = float(np.sqrt(np.mean((predict(m, D['Xv']) - D['yv']) ** 2)))
        if vr < best:
            best, bst, bep = vr, {k: v.clone() for k, v in m.state_dict().items()}, ep
    m.load_state_dict(bst)
    return m, best, bep


def train_cnn(D, seed, epochs, batch=256, lr=1e-3):
    C = D['cap']
    Xt, yt = torch.from_numpy(D['Xtr']), torch.from_numpy(D['ytr'] / C)
    torch.manual_seed(seed)
    np.random.seed(seed)
    m = CNN(len(D['feats']))
    opt = torch.optim.Adam(m.parameters(), lr)
    best, bst = 1e9, None
    for ep in range(1, epochs + 1):
        m.train()
        perm = torch.randperm(len(Xt))
        for b in range(0, len(Xt) - batch + 1, batch):
            ii = perm[b:b + batch]
            opt.zero_grad()
            nn.functional.mse_loss(m(Xt[ii]), yt[ii]).backward()
            nn.utils.clip_grad_norm_(m.parameters(), 5.0)
            opt.step()
        vr = float(np.sqrt(np.mean((predict(m, D['Xv'], C) - D['yv']) ** 2)))
        if vr < best:
            best, bst = vr, {k: v.clone() for k, v in m.state_dict().items()}
    m.load_state_dict(bst)
    return m
