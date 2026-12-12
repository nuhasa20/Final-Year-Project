Reference only. These scripts, results and logs record the experiments that led to the final N-CMAPSS system in faultkit/system.py. The main pipeline does not depend on them. Run any script from the repository root, for example `python experiments/ncmapss/14_hgb_diagnosis.py`. Set FAULTKIT_XV=1 to include the simulator-only virtual sensors.

| Script | Question | Outcome |
|---|---|---|
| 02_fault_patterns, 03_fault_groups | Fault pattern and group diagnosis from cycle features | Groups reach 92 to 96 percent at end of life without virtual sensors |
| 04_rul, 06_rul_uncapped | RUL with HGB, capped and uncapped | RMSE about 7 capped, 8 uncapped |
| 05_early_diagnosis | Accuracy by life fraction, file holdout | Early life near chance for seven patterns |
| 07_fingerprint | Fault signature matching | Worse than logistic regression |
| 08_improvements | Health stage, ensemble, cross-file conformal, bootstrap | Only cross-file conformal calibration helped |
| 09_probabilistic | Quantile HGB, conformal, maintenance cost, scheduling | Calibrated 90 percent intervals, optimal scheduling cheapest |
| 10_lstm | Quantile LSTM grid | Matches HGB after tuning, not better |
| 11_raw_extract, 12_raw_cnn | CNN on full raw flights | Worse than summarised cycle tables |
| 13_transfer | Pretraining and joint training with C-MAPSS | Worse under file holdout |
| 14_hgb_diagnosis | HGB against logistic regression for diagnosis | HGB better early, logistic regression better at end of life |
| 15_gated_diagnosis | Gated mix by predicted RUL, predicted RUL as feature | Gating kept early and late strengths, RUL feature added nothing |

experiments/lib holds helper modules, experiments/results the result files, experiments/logs the run logs and experiments/workflows the GitHub Actions files used to run the heavy ones (move them to .github/workflows to reuse).
