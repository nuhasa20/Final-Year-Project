import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from cmapss import config

rows = []
for fd in config.SUBSETS:
    r = json.load(open(config.RESULTS / fd / 'results.json'))
    cap = r['schedule_cfg']['cap']
    pol = {x['policy'].split(' (')[0]: x for x in r['policies'] if x['Cf'] == config.COST_MAIN and x['policy'] != '_tuned_alpha'}
    sc = {x['method']: x for x in r['schedule'] if x['cap'] == cap}
    rows.append(dict(subset=fd, test_engines=r['n_test'], rmse_capped=r['point']['rmse_capped'], rmse_uncapped=r['point']['rmse_uncapped'],
                     interval90_coverage=r['interval90']['calibrated'], lower5_coverage=[c for c in r['coverage'] if c['level'] == 0.05][0]['calibrated'],
                     cost_median=pol['Median RUL']['mean_cost'], cost_margin=pol['Median minus margin']['mean_cost'],
                     cost_conformal=pol['Conformal lower bound']['mean_cost'], cost_fixed=pol['Fixed schedule']['mean_cost'], hangar_cap=cap,
                     sched_fcfs=sc['FCFS (engine-id order)']['mean_cost'], sched_edf=sc['Earliest-deadline-first']['mean_cost'],
                     sched_optimal=sc['Expected-cost optimisation']['mean_cost']))
df = pd.DataFrame(rows)
df.to_csv(config.RESULTS / 'summary_all_subsets.csv', index=False)
print(df.round(3).to_string(index=False))
