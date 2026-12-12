import json

import numpy as np

from common import config
from common.conformal import apply, cdf_matrix, offsets
from common.decision import expected_cost_matrix, outcome, sched_edf, sched_fcfs, sched_optimal

TAUS = np.array(config.TAUS)
C = 60
STEP = config.SLOT_STEP
REPS = 30
RMAX = 70


def evaluate(dev, te, oof, qte_all, path):
    T = list(TAUS)
    sel = (dev.rul <= RMAX).to_numpy()
    q_cal, y_cal = oof[sel], dev.y[sel].to_numpy()
    off = offsets(q_cal, y_cal, TAUS)
    cal_cal = apply(q_cal, off, C)
    LOW = [i for i, t in enumerate(T) if t <= 0.5]
    ALPHAS = [float(T[i]) for i in LOW]
    i50, i05, i95 = T.index(0.5), T.index(0.05), T.index(0.95)
    SLOTS = np.arange(0, C + 1, STEP)
    S = len(SLOTS)
    Lcc = {al: cal_cal[:, LOW[i]] for i, al in enumerate(ALPHAS)}
    units = te.uid.unique()
    acc = {}


    def add(k, v):
        acc.setdefault(k, []).append(v)


    for r in range(REPS):
        g = np.random.default_rng(r)
        idx = []
        for u in units:
            rows = te.index[(te.uid == u) & (te.rul >= 1) & (te.rul <= RMAX)]
            idx.append(g.choice(rows))
        idx = np.array(idx)
        q = qte_all[idx]
        y = te.y[idx].to_numpy()
        raw = te.rul[idx].to_numpy()
        N = len(y)
        cal = apply(q, off, C)
        med = q[:, i50]
        add('rmse_capped', float(np.sqrt(np.mean((med - y) ** 2))))
        add('mae_capped', float(np.mean(abs(med - y))))
        add('cov90_raw', float(np.mean((y >= q[:, i05]) & (y <= q[:, i95]))))
        add('cov90_cal', float(np.mean((y >= cal[:, i05]) & (y <= cal[:, i95]))))
        add('width90_raw', float(np.mean(q[:, i95] - q[:, i05])))
        add('width90_cal', float(np.mean(cal[:, i95] - cal[:, i05])))
        add('lower5_cal', float(np.mean(y >= cal[:, T.index(0.05)])))
        Lc = {al: cal[:, LOW[i]] for i, al in enumerate(ALPHAS)}
        for Cf in config.COST_FAIL:
            tune = lambda grid, fn: grid[int(np.argmin([outcome(fn(gg), y_cal, Cf)[2].mean() for gg in grid]))]
            mg = tune(config.MARGIN_GRID, lambda gg: np.maximum(q_cal[:, i50] - gg, 0))
            fx = tune(list(range(0, C + 1, 2)), lambda gg: np.full(len(y_cal), float(min(gg, C))))
            al = tune(ALPHAS, lambda gg: Lcc[gg])
            pols = {'median': med, 'median_minus_margin': np.maximum(med - mg, 0), 'fixed_schedule': np.full(N, float(min(fx, C))), 'conformal_lower': Lc[al]}
            for name, k in pols.items():
                f, w, c = outcome(k, y, Cf)
                add(f'policy|{Cf}|{name}|cost', float(c.mean()))
                add(f'policy|{Cf}|{name}|fail', float(f.mean()))
                add(f'policy|{Cf}|{name}|waste', float(w[~f].mean() if (~f).any() else 0))
        CF = config.COST_MAIN
        al_star = ALPHAS[int(np.argmin([outcome(Lcc[a], y_cal, CF)[2].mean() for a in ALPHAS]))]
        F = cdf_matrix(cal, TAUS, C)
        cost = expected_cost_matrix(F, SLOTS, CF)
        dl = Lc[al_star]
        for x in config.CAP_FACTORS:
            cp = int(np.ceil(N / S * x))
            for name, t in (('fcfs', sched_fcfs(N, SLOTS, cp)), ('edf', sched_edf(dl, SLOTS, cp, STEP)), ('optimal', sched_optimal(cost, SLOTS, cp))):
                f, w, c = outcome(t.astype(float), y, CF)
                add(f'sched|{x}|{name}|cost', float(c.mean()))
                add(f'sched|{x}|{name}|fail', float(f.mean()))

    res = {k: dict(mean=float(np.mean(v)), sd=float(np.std(v))) for k, v in acc.items()}
    res['setup'] = dict(n_test_units=len(units), snapshots=REPS, cap=C, max_rul_at_snapshot=RMAX, n_cal_rows=int(sel.sum()))
    res['all_rows_rmse_capped'] = float(np.sqrt(np.mean((qte_all[:, i50] - te.y.to_numpy()) ** 2)))
    json.dump(res, open(path, 'w'), indent=1)
    for k in ('rmse_capped', 'cov90_raw', 'cov90_cal', 'width90_raw', 'width90_cal', 'lower5_cal'):
        print(k, round(res[k]['mean'], 3))
    for Cf in config.COST_FAIL:
        print('Cf', Cf, {n: round(res[f'policy|{Cf}|{n}|cost']['mean'], 1) for n in ('median', 'median_minus_margin', 'fixed_schedule', 'conformal_lower')})
    for x in config.CAP_FACTORS:
        print('cap', x, {n: (round(res[f'sched|{x}|{n}|cost']['mean'], 1), round(res[f'sched|{x}|{n}|fail']['mean'], 3)) for n in ('fcfs', 'edf', 'optimal')})
    
    return res
