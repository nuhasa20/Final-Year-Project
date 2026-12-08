import numpy as np
import torch
import torch.nn as nn

from . import cfg


class MTLSTM(nn.Module):
    """Outputs [RUL/cap, logit(degraded), logit(failure within HORIZON cycles)]."""

    def __init__(s, f, h=64):
        super().__init__()
        s.lstm = nn.LSTM(f, h, batch_first=True)
        s.head = nn.Sequential(nn.Linear(h, 32), nn.ReLU(), nn.Linear(32, 3))

    def forward(s, x):
        o, _ = s.lstm(x)
        return s.head(o[:, -1])


def _loss(m, X, T, multitask, pw):
    o = m(X)
    loss = nn.functional.mse_loss(o[:, 0], T['rul'])
    if multitask:
        bce = nn.functional.binary_cross_entropy_with_logits
        loss = loss + cfg.CLS_WEIGHT * (bce(o[:, 1], T['deg'], pos_weight=pw[0]) + bce(o[:, 2], T['imm'], pos_weight=pw[1]))
    return loss


def _tensors(S):
    return torch.from_numpy(S['X']), dict(rul=torch.from_numpy(S['rul'] / cfg.CAP), deg=torch.from_numpy(S['deg']),
                                           imm=torch.from_numpy(S['imm']))


def train(D, seed, multitask):
    Xt, Tt = _tensors(D['tr'])
    Xv, Tv = _tensors(D['val'])
    pw = [torch.tensor(min(10.0, (1 - Tt[k].mean().item()) / max(Tt[k].mean().item(), 1e-3))) for k in ('deg', 'imm')]
    torch.manual_seed(seed)
    np.random.seed(seed)
    m = MTLSTM(len(D['feats']), cfg.HIDDEN)
    opt = torch.optim.Adam(m.parameters(), cfg.LR)
    best, bst, bep = 1e9, None, 0
    for ep in range(1, cfg.EPOCHS + 1):
        m.train()
        perm = torch.randperm(len(Xt))
        for b in range(0, len(Xt), cfg.BATCH):
            ii = perm[b:b + cfg.BATCH]
            opt.zero_grad()
            _loss(m, Xt[ii], {k: v[ii] for k, v in Tt.items()}, multitask, pw).backward()
            nn.utils.clip_grad_norm_(m.parameters(), 5.0)
            opt.step()
        m.eval()
        with torch.no_grad():
            vl = float(_loss(m, Xv, Tv, multitask, pw))
        if vl < best:
            best, bst, bep = vl, {k: v.clone() for k, v in m.state_dict().items()}, ep
    m.load_state_dict(bst)
    return m, dict(seed=seed, multitask=multitask, best_epoch=bep, val_loss=best)


def predict(m, X, bs=4096):
    m.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(X), bs):
            out.append(m(torch.from_numpy(X[i:i + bs])).numpy())
    o = np.concatenate(out)
    return o[:, 0] * cfg.CAP, 1 / (1 + np.exp(-o[:, 1])), 1 / (1 + np.exp(-o[:, 2]))
