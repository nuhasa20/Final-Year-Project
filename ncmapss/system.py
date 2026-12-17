import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from common import config
from common.conformal import apply, cdf_matrix, offsets
from common.decision import expected_cost_matrix, outcome, sched_edf, sched_fcfs, sched_optimal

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
        self.cal_q, self.cal_y = apply(oof[sel], self.offset, CAP), y[sel]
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
        out = dict(rul_median=float(qm[i50]), rul_lower90=float(qm[i05]), rul_upper90=float(qm[i95]), gate_weight_hgb=w, quantiles=qm)
        for lab, (a, b) in self.clf.items():
            pa = pd.Series(a.predict_proba(last[self.feat]).mean(0), index=a.classes_)
            pb = pd.Series(b.predict_proba(last[self.feat]).mean(0), index=b.classes_)
            p = w * pb + (1 - w) * pa
            out[lab] = p.idxmax()
            out[lab + '_probs'] = p
            out[lab + '_confidence'] = float(p.max())
        return out


MULT = {'fan': 1.0, 'compressor': 1.5, 'turbine': 2.0, 'all_modules': 3.0}
STEP = config.SLOT_STEP


def multipliers(groups, mult):
    return np.array([mult[g] for g in groups], float)


def expected_multiplier(probs, mult):
    return np.array([sum(p[g] * mult[g] for g in p.index) for p in probs], float)


def tune_alpha(system, Cf):
    T = list(TAUS)
    best, arg = 1e9, None
    for i, t in enumerate(T):
        if t > 0.5:
            continue
        c = outcome(system.cal_q[:, i], system.cal_y, Cf)[2].mean()
        if c < best:
            best, arg = c, i
    return arg


def plan(system, preds, cf_base, cap_factor, use_diagnosis=True, mult=MULT, oracle_groups=None, point_idx=None):
    N = len(preds)
    slots = np.arange(0, CAP + 1, STEP)
    Q = np.stack([p['quantiles'] for p in preds])
    if point_idx is not None:
        Q = np.repeat(Q[:, point_idx][:, None], Q.shape[1], 1)
    F = cdf_matrix(Q, TAUS, CAP)
    if oracle_groups is not None:
        m = multipliers(oracle_groups, mult)
    elif use_diagnosis:
        m = expected_multiplier([p['grp_probs'] for p in preds], mult)
    else:
        m = np.ones(N)
    cost = expected_cost_matrix(F, slots, (cf_base * m)[:, None])
    cap = int(np.ceil(N / len(slots) * cap_factor))
    return sched_optimal(cost, slots, cap).astype(float)


def baselines(system, preds, cf_base, cap_factor):
    N = len(preds)
    slots = np.arange(0, CAP + 1, STEP)
    Q = np.stack([p['quantiles'] for p in preds])
    cap = int(np.ceil(N / len(slots) * cap_factor))
    dl = Q[:, tune_alpha(system, cf_base)]
    return dict(fcfs=sched_fcfs(N, slots, cap).astype(float), edf=sched_edf(dl, slots, cap, STEP).astype(float))
