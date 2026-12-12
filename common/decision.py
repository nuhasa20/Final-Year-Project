import numpy as np
from scipy.optimize import linear_sum_assignment


def outcome(k, y, Cf):
    fail = y < k
    waste = np.where(fail, 0.0, y - k)
    return fail, waste, np.where(fail, Cf, waste)


def expected_cost_matrix(F, slots, Cf):
    surv = 1 - F
    tail = np.cumsum(surv[:, ::-1], 1)[:, ::-1]
    tail = np.concatenate([tail[:, 1:], np.zeros((len(F), 1))], 1)
    return Cf * F[:, slots] + tail[:, slots]


def sched_optimal(cost, slots, cap):
    cols = np.repeat(np.arange(len(slots)), cap)
    r, c = linear_sum_assignment(cost[:, cols])
    t = np.zeros(len(cost), int)
    t[r] = slots[cols[c]]
    return t


def sched_edf(deadline, slots, cap, step):
    S = len(slots)
    free = np.full(S, cap)
    t = np.zeros(len(deadline), int)
    for i in np.argsort(deadline):
        s = min(int(deadline[i] // step), S - 1)
        while s >= 0 and free[s] == 0:
            s -= 1
        if s < 0:
            s = min(int(deadline[i] // step), S - 1)
            while free[s] == 0:
                s += 1
        free[s] -= 1
        t[i] = slots[s]
    return t


def sched_fcfs(n, slots, cap):
    return np.repeat(slots, cap)[:n]
