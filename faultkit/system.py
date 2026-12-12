import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import config
from rulkit.conformal import apply, offsets

TAUS = np.array(config.TAUS)
CAP = 60
RMAX = 70
GATE = 50.0
LAST = 10


def _q(tau):
    return HistGradientBoostingRegressor(loss='quantile', quantile=float(tau), max_depth=4, learning_rate=0.06, max_iter=200, random_state=0)


def _lr():
    return make_pipeline(StandardScaler(), LogisticRegression(C=0.3, max_iter=3000))


def _hgb():
    return HistGradientBoostingClassifier(max_depth=4, learning_rate=0.08, max_iter=120, random_state=0)


class FaultRulSystem:
    def __init__(self, feat):
        self.feat = feat
        self.cols = feat + ['t']

    def fit(self, tr):
        y = tr.rul.clip(upper=CAP).to_numpy()
        oof = np.zeros((len(tr), len(TAUS)))
        for a, b in GroupKFold(5).split(tr, groups=tr.uid):
            oof[b] = self._quant([_q(t).fit(tr.iloc[a][self.cols], y[a]) for t in TAUS], tr.iloc[b])
        sel = (tr.rul <= RMAX).to_numpy()
        self.offset = offsets(oof[sel], y[sel], TAUS)
        self.q = [_q(t).fit(tr[self.cols], y) for t in TAUS]
        self.clf = {}
        for lab in ('grp', 'pat'):
            self.clf[lab] = (_lr().fit(tr[self.feat], tr[lab]), _hgb().fit(tr[self.feat], tr[lab]))
        return self

    def _quant(self, models, df):
        return np.sort(np.column_stack([m.predict(df[self.cols]) for m in models]), 1)

    def predict_unit(self, hist):
        hist = hist.sort_values('cycle')
        last = hist.tail(LAST)
        qm = apply(self._quant(self.q, hist.tail(1)), self.offset, CAP)[0]
        i50, i05, i95 = list(TAUS).index(0.5), list(TAUS).index(0.05), list(TAUS).index(0.95)
        w = float(np.clip(qm[i50] / GATE, 0, 1))
        out = dict(rul_median=float(qm[i50]), rul_lower90=float(qm[i05]), rul_upper90=float(qm[i95]), gate_weight_hgb=w)
        for lab, (a, b) in self.clf.items():
            pa = pd.Series(a.predict_proba(last[self.feat]).mean(0), index=a.classes_)
            pb = pd.Series(b.predict_proba(last[self.feat]).mean(0), index=b.classes_)
            p = w * pb + (1 - w) * pa
            out[lab] = p.idxmax()
            out[lab + '_confidence'] = float(p.max())
        return out
