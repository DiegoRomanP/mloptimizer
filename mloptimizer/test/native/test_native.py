"""Fase 4: kernels nativos (C++/OpenMP) frente a su referencia en Python y frente a sklearn."""
import os
import subprocess
import sys

import numpy as np
import pytest
from sklearn import metrics as skm

from mloptimizer import _native
from mloptimizer._native import _fallback as py
from mloptimizer.domain.evaluation.evaluator import _default_classification_metrics, _default_regression_metrics

if not _native.AVAILABLE:
    pytest.skip("extensión nativa no compilada o MLOPT_NATIVE=0", allow_module_level=True)
core = _native.impl
THREADS = [1, 2, max(2, core.max_threads())]


def _population(seed, n=61, d=6, lo=-40, hi=40):
    rng = np.random.default_rng(seed)
    return (rng.integers(lo, hi + 1, (n, d)).astype(np.int32), rng.random(n),
            np.full(d, lo, np.int32), np.full(d, hi, np.int32))


@pytest.mark.parametrize("seed", [0, 1, 2])
@pytest.mark.parametrize("params", [(0, 3, 0.5, 0.8, 0.2, 0.3), (5, 2, 1.0, 1.0, 1.0, 0.05), (60, 4, 0.0, 0.0, 0.0, 0.3)])
def test_ga_next_matches_python_and_ignores_thread_count(seed, params):
    pop, score, low, high = _population(seed)
    ref = py.ga_next(pop, score, low, high, *params, seed=seed, gen=7)
    for t in THREADS:
        np.testing.assert_array_equal(core.ga_next(pop, score, low, high, *params, seed=seed, gen=7, n_threads=t), ref)
    assert ((ref >= low) & (ref <= high)).all()


def test_ga_next_keeps_elites_and_varies():
    pop, score, low, high = _population(3)
    out = core.ga_next(pop, score, low, high, 4, 3, 0.5, 1.0, 0.5, 0.3, seed=1, gen=1)
    np.testing.assert_array_equal(out[:4], pop[np.argsort(-score, kind="stable")[:4]])
    assert not np.array_equal(out[4:], pop[4:])
    assert not np.array_equal(out, core.ga_next(pop, score, low, high, 4, 3, 0.5, 1.0, 0.5, 0.3, seed=1, gen=2))


def test_ga_next_validates_shapes():
    pop, score, low, high = _population(0)
    with pytest.raises(ValueError):
        core.ga_next(pop, score[:-1], low, high, 1, 3, 0.5, 0.5, 0.5, 0.3, seed=0, gen=0)
    with pytest.raises(ValueError):
        core.ga_next(pop, score, low, high, len(pop) + 1, 3, 0.5, 0.5, 0.5, 0.3, seed=0, gen=0)


@pytest.mark.parametrize("t", THREADS)
def test_classification_metrics_match_sklearn(t):
    rng = np.random.default_rng(0)
    y_true, y_pred = rng.integers(-1, 4, 20001), rng.integers(0, 5, 20001)
    assert core.accuracy(y_true, y_pred, t) == pytest.approx(skm.accuracy_score(y_true, y_pred), abs=1e-12)
    with pytest.warns(UserWarning):  # clase solo predicha: sklearn avisa y la ignora, como el kernel
        expected = skm.balanced_accuracy_score(y_true, y_pred)
    assert core.balanced_accuracy(y_true, y_pred, t) == pytest.approx(expected, abs=1e-12)
    np.testing.assert_array_equal(core.confusion_matrix(y_true, y_pred, t), skm.confusion_matrix(y_true, y_pred))
    np.testing.assert_array_equal(py.confusion_matrix(y_true, y_pred), skm.confusion_matrix(y_true, y_pred))


@pytest.mark.parametrize("t", THREADS)
def test_regression_metrics_match_sklearn(t):
    rng = np.random.default_rng(1)
    y_true, y_pred = rng.normal(size=10001), rng.normal(size=10001)
    np.testing.assert_allclose(core.mean_error(y_true, y_pred, 1, t), skm.mean_absolute_error(y_true, y_pred), rtol=1e-12)
    np.testing.assert_allclose(core.mean_error(y_true, y_pred, 2, t), skm.mean_squared_error(y_true, y_pred), rtol=1e-12)


def test_default_metrics_use_native_and_fall_back_to_sklearn():
    acc = _default_classification_metrics()["accuracy"]
    assert acc(np.array([1, 2, 3]), np.array([1, 2, 0])) == pytest.approx(2 / 3)
    assert acc(np.array(["a", "b"]), np.array(["a", "a"])) == 0.5  # etiquetas de texto: sklearn
    rmse = _default_regression_metrics()["rmse"]
    assert rmse(np.array([0.0, 0.0]), np.array([3.0, 4.0])) == pytest.approx(skm.root_mean_squared_error([0, 0], [3, 4]))


@pytest.mark.parametrize("k", [1, 5, 200])
def test_knn_predict_matches_python(k):
    rng = np.random.default_rng(2)
    X, y = rng.random((100, 5)), rng.random(100)
    Q = np.vstack([rng.random((30, 5)), X[:4]])
    pred = core.knn_predict(X, y, Q, k)
    np.testing.assert_allclose(pred, py.knn_predict(X, y, Q, k), rtol=1e-12)
    np.testing.assert_array_equal(pred[-4:], y[:4])  # punto conocido: su valor exacto
    for t in THREADS:
        np.testing.assert_array_equal(core.knn_predict(X, y, Q, k, t), pred)


def test_rastrigin_matches_python():
    pop = _population(4)[0]
    np.testing.assert_allclose(core.rastrigin(pop), py.rastrigin(pop), rtol=1e-12)
    assert core.rastrigin(np.zeros((1, 3), np.int32))[0] == 0.0


def test_env_var_forces_fallback():
    code = "import mloptimizer._native as n; print(n.AVAILABLE)"
    out = subprocess.run([sys.executable, "-c", code], env={**os.environ, "MLOPT_NATIVE": "0"},
                         capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "False"


@pytest.mark.parametrize("seed", [0, 1])
@pytest.mark.parametrize("n,n_trials,F,CR", [(3, 7, 0.7, 0.9), (4, 4, 0.5, 0.0), (61, 100, 1.2, 1.0)])
def test_de_next_matches_python_and_ignores_thread_count(seed, n, n_trials, F, CR):
    pop = np.random.default_rng(seed).random((n, 6))
    ref = py.de_next(pop, F, CR, n_trials, seed=seed, gen=3)
    for t in THREADS:
        np.testing.assert_array_equal(core.de_next(pop, F, CR, n_trials, seed=seed, gen=3, n_threads=t), ref)
    assert ref.shape == (n_trials, 6) and ((ref >= 0) & (ref <= 1)).all()
    # rand/1/bin con r1, r2, r3 distintos (N >= 4): cada trial difiere de su objetivo (jrand)
    assert n < 4 or ((ref != pop[np.arange(n_trials) % n]).sum(axis=1) >= 1).all()


def test_de_next_validates_input():
    for args in [(np.zeros(5), 0.7, 0.9, 1), (np.zeros((0, 3)), 0.7, 0.9, 1), (np.zeros((4, 3)), 0.7, 1.5, 1),
                 (np.zeros((4, 3)), 0.7, 0.9, -1)]:
        with pytest.raises(ValueError):
            core.de_next(*args, seed=0, gen=0)
        with pytest.raises(ValueError):
            py.de_next(*args, seed=0, gen=0)
