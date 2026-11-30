"""Pure-Python reference of the native kernels (``src/native/module.cpp``).

Used when the C++ extension is not built or ``MLOPT_NATIVE=0``. ``ga_next`` reproduces the
native counter-based RNG bit for bit, so both give the same population for the same seed.
"""
import math

import numpy as np

__all__ = ["max_threads", "ga_next", "de_next", "rastrigin", "accuracy", "balanced_accuracy", "confusion_matrix",
           "mean_error", "knn_predict"]

_MASK = (1 << 64) - 1
_GOLDEN = 0x9E3779B97F4A7C15


def _mix64(z):
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & _MASK
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & _MASK
    return z ^ (z >> 31)


def _splitmix64(x):
    return _mix64((x + _GOLDEN) & _MASK)


class CounterRng:
    """Independent stream per (seed, gen, idx); mirror of ``rng.hpp``."""

    def __init__(self, seed, gen, idx):
        self.state = _splitmix64((seed & _MASK) ^ _splitmix64((gen & _MASK) ^ _splitmix64(idx & _MASK)))

    def next(self):
        self.state = (self.state + _GOLDEN) & _MASK
        return _mix64(self.state)

    def uniform(self):
        return (self.next() >> 11) * 2.0 ** -53

    def below(self, n):
        return int(self.uniform() * n)

    def normal(self):
        u1, u2 = self.uniform(), self.uniform()
        return math.sqrt(-2.0 * math.log(1.0 - u1)) * math.cos(2.0 * math.pi * u2)


def max_threads():
    return 1


def _tournament(rng, score, tournsize):
    best = -1
    for _ in range(tournsize):
        i = rng.below(len(score))
        if best < 0 or score[i] > score[best]:
            best = i
    return best


def _mutate(rng, c, low, high, mutpb, indpb, sigma):
    if not rng.uniform() < mutpb:
        return
    for g in range(len(c)):
        if not rng.uniform() < indpb:
            continue
        span = high[g] - low[g]
        if span <= 0:
            continue
        delta = int(round(rng.normal() * sigma * span))  # round() es half-even, como nearbyint
        if delta == 0:
            delta = -1 if rng.uniform() < 0.5 else 1
        c[g] = min(high[g], max(low[g], c[g] + delta))


def ga_next(pop, score, low, high, n_elites, tournsize, cxpb, mutpb, indpb, sigma, seed, gen, n_threads=0):
    pop = np.ascontiguousarray(pop, dtype=np.int32)
    n, d = pop.shape
    score = [float(s) for s in np.asarray(score, dtype=float)]
    low, high = [int(v) for v in low], [int(v) for v in high]
    if len(score) != n or len(low) != d or len(high) != d:
        raise ValueError("score must have N values and low/high d values")
    if n < 1 or not 0 <= n_elites <= n or tournsize < 1:
        raise ValueError("need N >= 1, 0 <= n_elites <= N and tournsize >= 1")
    rows = pop.tolist()
    out = [rows[i] for i in sorted(range(n), key=lambda i: -score[i])[:n_elites]]
    for k in range((n - n_elites + 1) // 2):
        rng = CounterRng(seed, gen, k)
        c1 = list(rows[_tournament(rng, score, tournsize)])
        c2 = list(rows[_tournament(rng, score, tournsize)])
        if rng.uniform() < cxpb and d > 1:
            i, j = rng.below(d + 1), rng.below(d + 1)
            if i > j:
                i, j = j, i
            c1[i:j], c2[i:j] = c2[i:j], c1[i:j]
        _mutate(rng, c1, low, high, mutpb, indpb, sigma)
        _mutate(rng, c2, low, high, mutpb, indpb, sigma)
        out.extend([c1, c2])
    return np.asarray(out[:n], dtype=np.int32).reshape(n, d)


def de_next(pop, F, CR, n_trials, seed, gen, n_threads=0):
    pop = np.ascontiguousarray(pop, dtype=float)
    if pop.ndim != 2:
        raise ValueError("pop must be a 2-D array (N x d)")
    n, d = pop.shape
    if n < 1 or d < 1 or n_trials < 0 or not 0.0 <= CR <= 1.0:
        raise ValueError("need N >= 1, d >= 1, n_trials >= 0 and 0 <= CR <= 1")
    rows = pop.tolist()
    out = np.empty((n_trials, d))
    for k in range(n_trials):
        rng = CounterRng(seed, gen, k)
        i = k % n
        r = []
        for j in range(3):
            while True:
                v = rng.below(n)
                if not (n >= 4 and (v == i or v in r)):
                    break
            r.append(v)
        a, b, c, x = rows[r[0]], rows[r[1]], rows[r[2]], rows[i]
        jrand = rng.below(d)
        for g in range(d):
            take = rng.uniform() < CR or g == jrand
            m = a[g] + F * (b[g] - c[g])
            out[k, g] = min(1.0, max(0.0, m)) if take else x[g]
    return out


def rastrigin(pop, scale=100.0, n_threads=0):
    x = np.asarray(pop, dtype=float) / scale
    return -(10.0 * x.shape[1] + np.sum(x * x - 10.0 * np.cos(2.0 * np.pi * x), axis=1))


def _check(y_true, y_pred):
    if len(y_true) != len(y_pred):
        raise ValueError("y_true and y_pred must have the same length")
    if len(y_true) == 0:
        raise ValueError("empty input")


def accuracy(y_true, y_pred, n_threads=0):
    _check(y_true, y_pred)
    return float(np.mean(np.asarray(y_true) == np.asarray(y_pred)))


def confusion_matrix(y_true, y_pred, n_threads=0):
    _check(y_true, y_pred)
    labels, inv = np.unique(np.concatenate([y_true, y_pred]), return_inverse=True)
    k, n = len(labels), len(y_true)
    cm = np.zeros((k, k), dtype=np.int64)
    np.add.at(cm, (inv[:n], inv[n:]), 1)
    return cm


def balanced_accuracy(y_true, y_pred, n_threads=0):
    cm = confusion_matrix(y_true, y_pred)
    support = cm.sum(axis=1)
    return float(np.mean(np.diag(cm)[support > 0] / support[support > 0]))


def mean_error(y_true, y_pred, power, n_threads=0):
    _check(y_true, y_pred)
    e = np.asarray(y_true, dtype=float) - np.asarray(y_pred, dtype=float)
    return float(np.mean(np.abs(e) if power == 1 else e * e))


def knn_predict(X, y, Q, k=5, n_threads=0):
    X, y, Q = (np.asarray(a, dtype=float) for a in (X, y, Q))
    if X.ndim != 2 or Q.ndim != 2 or X.shape[1] != Q.shape[1]:
        raise ValueError("X (m x d) and Q (q x d) must be 2-D with the same d")
    if len(y) != len(X) or len(X) == 0:
        raise ValueError("y must have one value per row of X (m >= 1)")
    if k < 1:
        raise ValueError("k must be >= 1")
    dist = ((Q[:, None, :] - X[None, :, :]) ** 2).sum(axis=2)
    nearest = np.argsort(dist, axis=1, kind="stable")[:, :min(k, len(X))]
    d = np.take_along_axis(dist, nearest, axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        w = 1.0 / np.sqrt(d)
    pred = (w * y[nearest]).sum(axis=1) / w.sum(axis=1)
    exact = d[:, 0] == 0.0  # punto ya evaluado: su valor exacto
    pred[exact] = y[nearest[exact, 0]]
    return pred
