import numpy as np
from sklearn.base import clone
from mloptimizer.domain.evaluation.model_evaluation import score_metrics


def _fold_ids(splits, n):
    """Test-fold id per row if the splits partition the rows (KFold-like), else None."""
    fold = np.full(n, -1, dtype=np.int32)
    for f, (train_idx, test_idx) in enumerate(splits):
        if (fold[test_idx] != -1).any() or len(train_idx) + len(test_idx) != n:
            return None
        fold[test_idx] = f
    return fold if (fold >= 0).all() else None


def make_crossval_eval(cv):
    def eval_fn(estimator, X, y, metrics: dict):
        splits = list(cv.split(X, y))
        oof = None
        from mloptimizer.domain.model import HistRandomForestClassifier
        if isinstance(estimator, HistRandomForestClassifier):
            fold = _fold_ids(splits, len(y))
            if fold is not None:
                # CV nativa: todos los folds en una sola llamada OpenMP (forest_cv)
                oof = clone(estimator)._cv_predict(X, y, fold, len(splits))
        metric_results = {k: [] for k in metrics}
        for train_idx, test_idx in splits:
            if oof is not None:
                preds = oof[test_idx]
            else:
                model = clone(estimator)
                model.fit(X[train_idx], y[train_idx])
                preds = model.predict(X[test_idx])
            fold_metrics = score_metrics(y[test_idx], preds, metrics)
            for k in metric_results:
                metric_results[k].append(fold_metrics[k])
        return {k: np.mean(metric_results[k]) for k in metric_results}
    # El motor paralelo lo usa para repartir el trabajo por (individuo, fold)
    eval_fn.cv = cv
    return eval_fn
