import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from cmapss import config
from common.conformal import apply, cdf_matrix, offsets
from common.decision import expected_cost_matrix, outcome, sched_edf, sched_fcfs, sched_optimal


def nasa(x):
    return float(np.sum(np.where(x < 0, np.exp(-x / 13) - 1, np.exp(x / 10) - 1)))


def run(fd):
    OUT = config.RESULTS / fd
    d = np.load(OUT / 'preds.npz')
    taus = d['taus']
    K = len(taus)
    C = int(d['cap'])
    q_cal, y_cal, q_te, raw = d['q_cal'], d['y_cal'], d['q_te'], d['raw']
    y_te = np.minimum(raw, C)
    N = len(y_te)
    T = list(taus)
    LOW = [i for i, t in enumerate(taus) if t <= 0.5]
    ALPHAS = [float(taus[i]) for i in LOW]
    off = offsets(q_cal, y_cal, taus)
    cal_te, cal_cal = apply(q_te, off, C), apply(q_cal, off, C)
    i50, i05, i95 = T.index(0.5), T.index(0.05), T.index(0.95)
    med = q_te[:, i50]

    res = dict(subset=fd, n_test=N, point=dict(
        rmse_capped=float(np.sqrt(np.mean((med - y_te) ** 2))), mae_capped=float(np.mean(abs(med - y_te))),
        rmse_uncapped=float(np.sqrt(np.mean((med - raw) ** 2))), nasa_capped=nasa(med - y_te),
        single_seed_rmse_capped=[float(np.sqrt(np.mean((s[:, i50] - y_te) ** 2))) for s in d['seed_q_te']]))
    res['coverage'] = [dict(level=float(t), kind='lower' if t <= 0.5 else 'upper', target=(1 - float(t)) if t <= 0.5 else float(t),
                            raw=float(np.mean(y_te >= q_te[:, j]) if t <= 0.5 else np.mean(y_te <= q_te[:, j])),
                            calibrated=float(np.mean(y_te >= cal_te[:, j]) if t <= 0.5 else np.mean(y_te <= cal_te[:, j]))) for j, t in enumerate(taus)]
    res['interval90'] = dict(raw=float(np.mean((y_te >= q_te[:, i05]) & (y_te <= q_te[:, i95]))),
                             calibrated=float(np.mean((y_te >= cal_te[:, i05]) & (y_te <= cal_te[:, i95]))),
                             width_raw=float(np.mean(q_te[:, i95] - q_te[:, i05])), width_cal=float(np.mean(cal_te[:, i95] - cal_te[:, i05])))

    Lc = {al: cal_te[:, LOW[i]] for i, al in enumerate(ALPHAS)}
    Lcc = {al: cal_cal[:, LOW[i]] for i, al in enumerate(ALPHAS)}
    table = []
    for Cf in config.COST_FAIL:
        tune = lambda grid, fn: grid[int(np.argmin([outcome(fn(g), y_cal, Cf)[2].mean() for g in grid]))]
        mg = tune(config.MARGIN_GRID, lambda g: np.maximum(q_cal[:, i50] - g, 0))
        fx = tune(config.FIXED_GRID, lambda g: np.full(len(y_cal), float(g)))
        al = tune(ALPHAS, lambda g: Lcc[g])
        pols = {'Median RUL (no safety)': med, f'Median minus margin ({mg})': np.maximum(med - mg, 0),
                f'Fixed schedule ({fx} cycles)': np.full(N, float(fx)), f'Conformal lower bound (alpha={al})': Lc[al]}
        for name, k in pols.items():
            f, w, c = outcome(k, y_te, Cf)
            table.append(dict(Cf=Cf, policy=name, fail_rate=float(f.mean()), mean_waste=float(w[~f].mean() if (~f).any() else 0), mean_cost=float(c.mean())))
        table.append(dict(Cf=Cf, policy='_tuned_alpha', alpha=al))
    res['policies'] = table

    def sweep(k):
        f, w, _ = outcome(k, y_te, 1)
        return float(f.mean()), float(w[~f].mean())

    res['pareto'] = dict(
        conformal=[dict(param=al, fail=sweep(Lc[al])[0], waste=sweep(Lc[al])[1]) for al in ALPHAS],
        margin=[dict(param=m, fail=sweep(np.maximum(med - m, 0))[0], waste=sweep(np.maximum(med - m, 0))[1]) for m in range(0, 61, 4)])

    CF, STEP = config.COST_MAIN, config.SLOT_STEP
    SLOTS = np.arange(0, C + 1, STEP)
    S = len(SLOTS)
    al_star = [r for r in table if r['Cf'] == CF and r['policy'] == '_tuned_alpha'][0]['alpha']
    F = cdf_matrix(cal_te, taus, C)
    cost = expected_cost_matrix(F, SLOTS, CF)
    dl = Lc[al_star]

    def real(t):
        f, w, c = outcome(t.astype(float), y_te, CF)
        return dict(fail_rate=float(f.mean()), mean_waste=float(w[~f].mean()), mean_cost=float(c.mean()), failures=int(f.sum()))

    caps = sorted({int(np.ceil(N / S * x)) for x in config.CAP_FACTORS})
    CAP = int(np.ceil(N / S * config.MAIN_CAP_FACTOR))
    unc = np.floor(dl / STEP) * STEP
    sched = [dict(cap='no limit', method='Ideal (conformal policy, unlimited hangar)', **real(unc))]
    for cp in caps:
        sched += [dict(cap=cp, method='FCFS (engine-id order)', **real(sched_fcfs(N, SLOTS, cp))),
                  dict(cap=cp, method='Earliest-deadline-first', **real(sched_edf(dl, SLOTS, cp, STEP))),
                  dict(cap=cp, method='Expected-cost optimisation', **real(sched_optimal(cost, SLOTS, cp)))]
    t_opt = sched_optimal(cost, SLOTS, CAP)
    res.update(schedule=sched, schedule_cfg=dict(Cf=CF, step=STEP, alpha=al_star, cap=CAP, caps=caps), slots=SLOTS.tolist(),
               hangar_load=[int((t_opt == s).sum()) for s in SLOTS], hangar_load_ideal=[int((unc == s).sum()) for s in SLOTS])
    json.dump(res, open(OUT / 'results.json', 'w'), indent=1)
    print(fd, 'rmse', round(res['point']['rmse_capped'], 2), 'cov90', round(res['interval90']['calibrated'], 3), flush=True)


for fd in config.SUBSETS:
    run(fd)
