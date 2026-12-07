import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor


def tabular(X):
    return np.concatenate([X[:, -1], X[:, -5:].mean(1), (X[:, -1] - X[:, 0]) / X.shape[1], X.max(1)], 1)


def fit_random_forest(D):
    m = RandomForestRegressor(n_estimators=200, min_samples_leaf=5, n_jobs=2, random_state=0).fit(tabular(D['Xtr']), D['ytr'])
    return np.clip(m.predict(tabular(D['Xte'])), 0, D['cap'])


def fit_hist_gbm(D):
    m = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, random_state=0).fit(tabular(D['Xtr']), D['ytr'])
    return np.clip(m.predict(tabular(D['Xte'])), 0, D['cap'])


def metrics(pred, raw, cap):
    y = np.minimum(raw, cap)
    d = pred - y
    return dict(rmse_capped=float(np.sqrt(np.mean(d ** 2))), rmse_uncapped=float(np.sqrt(np.mean((pred - raw) ** 2))),
                mae_capped=float(np.mean(np.abs(d))), nasa_score_capped=float(np.sum(np.where(d < 0, np.exp(-d / 13) - 1, np.exp(d / 10) - 1))))
