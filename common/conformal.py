import numpy as np


def conf_q(scores, level):
    n = len(scores)
    k = min(int(np.ceil((n + 1) * level)), n)
    return np.sort(scores)[k - 1]


def offsets(q, y, taus):
    return np.array([-conf_q(q[:, j] - y, 1 - t) if t <= 0.5 else conf_q(y - q[:, j], t) for j, t in enumerate(taus)])


def apply(q, off, cap):
    return np.maximum.accumulate(np.clip(q + off, 0, cap), axis=-1)


def cdf_matrix(qc, taus, cap):
    K = len(taus)
    grid = np.arange(0, cap + 1)
    F = np.zeros((len(qc), len(grid)))
    for i, q in enumerate(qc):
        xs = np.concatenate([[0], q + 1e-6 * np.arange(K), [cap + 1e-3]])
        ys = np.concatenate([[0], taus, [1]])
        F[i] = np.interp(grid, xs, ys)
    return F
