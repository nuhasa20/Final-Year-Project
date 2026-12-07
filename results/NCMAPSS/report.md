# N-CMAPSS experiment

File: `N-CMAPSS_DS02-006.h5` | train units [10, 20, 18, 2, 5] | val [16] | test [11, 14, 15]
Windows (train/val/test): {'tr': 288, 'val': 44, 'te': 145} | features: 36
Window=20 cycles, RUL cap=60, imminent horizon=15 cycles, seeds=3
Positive rate test: {'degraded': 0.8620689511299133, 'imminent': 0.33103448152542114}

| model | RMSE | MAE | NASA score | degraded AUC | degraded F1 | imminent AUC | imminent F1 | imminent recall |
|---|---|---|---|---|---|---|---|---|
| LSTM_RUL_only | 15.99±2.04 | 11.88 | 446 | 0.526 | 0.926 | 0.850 | 0.621 | 0.965 |
| LSTM_multitask | 23.30±3.39 | 18.93 | 1052 | 0.624 | 0.775 | 0.700 | 0.528 | 0.993 |
| HGB_baseline | 19.32±0.00 | 13.60 | 715 | 0.500 | 0.926 | 0.699 | 0.605 | 0.958 |

Heuristic checks (not a proof; test set is only a few engines):
- fault AUC >= 0.85 for both flags: FAIL
- multitask RUL RMSE within 5% of RUL-only: FAIL
- dedicated fault head beats RUL-derived/HGB baselines on at least one F1: FAIL
- suggestion: weak evidence; review before adopting, or fall back to the original project