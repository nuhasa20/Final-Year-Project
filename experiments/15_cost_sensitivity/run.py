import json
import sys
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
warnings.filterwarnings('ignore')

import numpy as np

from common.decision import outcome
from ncmapss.config import SUFFIX
from ncmapss.system import CAP, FaultRulSystem, MULT, multipliers, plan
from ncmapss.tables import load

RES = Path(__file__).resolve().parent / 'results'
RES.mkdir(exist_ok=True)
REPS = 30
RMAX = 70
GROUPS = ['fan', 'compressor', 'turbine', 'all_modules']
BASES = (25, 100, 400)
CAPS = (1.25, 1.7)
rng0 = np.random.default_rng(0)
TRUE = {'assumed': dict(MULT),
        'reversed': dict(zip(GROUPS, [3.0, 2.0, 1.5, 1.0])),
        'only_turbine_high': dict(zip(GROUPS, [1.0, 1.0, 4.0, 1.0])),
        'wide_random': dict(zip(GROUPS, [float(x) for x in rng0.choice([1, 2, 4, 8], 4, replace=False)]))}

d, feat = load()
d['t'] = d.cycle
dev, te = d[d.split == 'dev'], d[d.split == 'test']
system = FaultRulSystem(feat).fit(dev)
uids = list(te.uid.unique())
grp = {u: te[te.uid == u].grp.iloc[0] for u in uids}
cache = {}


def pred(u, cyc):
    if (u, cyc) not in cache:
        cache[(u, cyc)] = system.predict_unit(te[(te.uid == u) & (te.cycle <= cyc)])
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
        G.append(grp[u])
    y, G = np.array(y, float), np.array(G)
    for name, true in TRUE.items():
        for base in BASES:
            for cap in CAPS:
                Cft = base * multipliers(G, true)
                pols = {'ignore': plan(system, P, base, cap, use_diagnosis=False), 'assumed_multipliers': plan(system, P, base, cap, mult=MULT),
                        'oracle': plan(system, P, base, cap, mult=true, oracle_groups=G)}
                for k, t in pols.items():
                    acc.setdefault(f'{name}|{base}|{cap}|{k}', []).append(float(outcome(t, y, Cft)[2].mean()))
res = {k: float(np.mean(v)) for k, v in acc.items()}
json.dump({'mean_cost': res, 'true_multipliers': TRUE, 'planner_assumes': MULT}, open(RES / f'cost_sensitivity{SUFFIX}.json', 'w'), indent=1)
for name in TRUE:
    for base in BASES:
        for cap in CAPS:
            a = {k: round(res[f'{name}|{base}|{cap}|{k}'], 1) for k in ('ignore', 'assumed_multipliers', 'oracle')}
            print(name, base, cap, a, 'gain %+.1f' % (a['ignore'] - a['assumed_multipliers']))
