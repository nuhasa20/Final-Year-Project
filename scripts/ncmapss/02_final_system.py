import json
import sys
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
warnings.filterwarnings('ignore')

import numpy as np

from ncmapss.config import RESULTS as RES, SUFFIX
from ncmapss.system import CAP, FaultRulSystem
from ncmapss.tables import load

FR = [0.3, 0.5, 0.7, 1.0]
d, feat = load()
d['t'] = d.cycle
dev, te = d[d.split == 'dev'], d[d.split == 'test']
sysm = FaultRulSystem(feat).fit(dev)
rows = []
for u, g in te.groupby('uid'):
    g = g.sort_values('cycle')
    for f in FR:
        h = g[g.frac <= f + 1e-9]
        if len(h) < 3:
            continue
        o = sysm.predict_unit(h)
        o.update(frac=f, uid=u, rul=float(h.rul.iloc[-1]), grp_true=g.grp.iloc[0], pat_true=g.pat.iloc[0])
        rows.append(o)
import pandas as pd
R = pd.DataFrame(rows)
R['y'] = R.rul.clip(upper=CAP)
res = {}
for f, g in R.groupby('frac'):
    res[str(f)] = dict(n=len(g), rul_rmse=float(np.sqrt(np.mean((g.rul_median - g.y) ** 2))), rul_mae=float(np.mean(abs(g.rul_median - g.y))),
                       coverage90=float(np.mean((g.y >= g.rul_lower90) & (g.y <= g.rul_upper90))), group_acc=float((g.grp == g.grp_true).mean()), pattern_acc=float((g.pat == g.pat_true).mean()),
                       mean_gate_weight_hgb=float(g.gate_weight_hgb.mean()))
json.dump(res, open(RES / f'final_system{SUFFIX}.json', 'w'), indent=1)
for f, r in res.items():
    print(f, {k: round(v, 3) for k, v in r.items()})
