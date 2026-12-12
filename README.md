Turbofan engine remaining useful life prediction, fault diagnosis and maintenance scheduling on NASA C-MAPSS and N-CMAPSS.

    common/       calibration, maintenance decision and scheduling shared by both datasets
    cmapss/       C-MAPSS: data preparation, quantile LSTM, baselines
    ncmapss/      N-CMAPSS: cycle tables, RUL and fault system, expert lookup
    scripts/      pipelines that produce results/
    experiments/  other experiments, reference only
    data/         C-MAPSS raw files
    results/      latest results

    pip install -r requirements.txt
    python scripts/cmapss/run_all.py
    python scripts/ncmapss/run_all.py
    python experiments/run_all.py light
