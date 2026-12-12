import json
import sys
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
warnings.filterwarnings('ignore')

import numpy as np

from common import config
from ncmapss.config import RESULTS as RES, SUFFIX
from ncmapss.system import CAP, FaultRulSystem, baselines, multipliers, plan
from ncmapss.tables import load
from common.decision import outcome

REPS = 30
RMAX = 70
CF = config.COST_MAIN
CAPS = (1.25, 1.7, 2.5)
SPREADS = {'uniform': dict(fan=1, compressor=1, turbine=1, all_modules=1),
           'moderate': dict(fan=1, compressor=1.5, turbine=2, all_modules=3),
           'strong': dict(fan=1, compressor=2, turbine=4, all_modules=8)}

d, feat = load()
d['t'] = d.cycle
dev, te = d[d.split == 'dev'], d[d.split == 'test']
system = FaultRulSystem(feat).fit(dev)
uids = list(te.uid.unique())
groups = {u: te[te.uid == u].grp.iloc[0] for u in uids}
cache = {}


def pred(u, cyc):
    if (u, cyc) not in cache:
        g = te[(te.uid == u) & (te.cycle <= cyc)]
        cache[(u, cyc)] = system.predict_unit(g)
    return cache[(u, cyc)]


acc = {}
for r in range(REPS):
    g = np.random.default_rng(r)
    P, y, G = [], [], []
    for u in uids:
        rows = te[(te.uid == u) & (te.rul >= 1) & (te.rul <= RMAX)]
        row = rows.iloc[g.integers(len(rows))]
        P.append(pred(u, int(row.cycle)))
        y.append(min(row.rul, CAP))
        G.append(groups[u])
    y = np.array(y, float)
    G = np.array(G)
    for name, mult in SPREADS.items():
        Cft = CF * multipliers(G, mult)
        hi = multipliers(G, mult) >= 2
        for cf_cap in CAPS:
            base = baselines(system, P, CF, cf_cap)
            pol = dict(fcfs=base['fcfs'], edf=base['edf'],
                       optimal_ignore_diagnosis=plan(system, P, CF, cf_cap, use_diagnosis=False),
                       optimal_with_diagnosis=plan(system, P, CF, cf_cap, use_diagnosis=True, mult=mult),
                       optimal_oracle_diagnosis=plan(system, P, CF, cf_cap, mult=mult, oracle_groups=G))
            for k, t in pol.items():
                f, w, c = outcome(t, y, Cft)
                acc.setdefault(f'{name}|{cf_cap}|{k}|cost', []).append(float(c.mean()))
                acc.setdefault(f'{name}|{cf_cap}|{k}|fail', []).append(float(f.mean()))
                if hi.any():
                    acc.setdefault(f'{name}|{cf_cap}|{k}|fail_high_cost', []).append(float(f[hi].mean()))
res = {k: dict(mean=float(np.mean(v)), sd=float(np.std(v))) for k, v in acc.items()}
res['setup'] = dict(units=len(uids), snapshots=REPS, cf_base=CF, multipliers=SPREADS, note='failure cost multipliers by fault group are assumptions, not data')
json.dump(res, open(RES / f'fleet_decision{SUFFIX}.json', 'w'), indent=1)
for name in SPREADS:
    for cf_cap in CAPS:
        print(name, cf_cap, {k: (round(res[f'{name}|{cf_cap}|{k}|cost']['mean'], 1), round(res[f'{name}|{cf_cap}|{k}|fail']['mean'], 3)) for k in ('fcfs', 'edf', 'optimal_ignore_diagnosis', 'optimal_with_diagnosis', 'optimal_oracle_diagnosis')})
