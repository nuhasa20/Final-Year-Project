import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import GroupKFold


def targets(d):
    return [c for c in d.columns if c.startswith('h_') and d[c].std() > 1e-6]


def _model():
    return HistGradientBoostingRegressor(max_depth=3, learning_rate=0.1, max_iter=60, random_state=0)


def stage(tr, te, feat, cols):
    h_tr = np.zeros((len(tr), len(cols)))
    h_te = np.zeros((len(te), len(cols)))
    folds = list(GroupKFold(5).split(tr, groups=tr.uid))
    for j, c in enumerate(cols):
        for a, b in folds:
            h_tr[b, j] = _model().fit(tr.iloc[a][feat], tr.iloc[a][c]).predict(tr.iloc[b][feat])
        h_te[:, j] = _model().fit(tr[feat], tr[c]).predict(te[feat])
    return h_tr, h_te
