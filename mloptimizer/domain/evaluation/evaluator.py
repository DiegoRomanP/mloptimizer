from sklearn.metrics import accuracy_score, balanced_accuracy_score
from sklearn.metrics import mean_absolute_error, mean_squared_error, root_mean_squared_error
from mloptimizer.infrastructure.tracking import Tracker
import numpy as np
import warnings

from sklearn.base import is_regressor, is_classifier


def _native_or(sklearn_fn, native_fn, kinds):
    """sklearn_fn, computed by the C++ kernel when the inputs are 1-D numeric arrays."""
    from mloptimizer import _native
    if not _native.AVAILABLE:
        return sklearn_fn

    def metric(y_true, y_pred):
        t, p = np.asarray(y_true), np.asarray(y_pred)
        if t.ndim == p.ndim == 1 and t.dtype.kind in kinds and p.dtype.kind in kinds:
            return native_fn(t, p)
        return sklearn_fn(y_true, y_pred)  # etiquetas no numéricas, multisalida, etc.
    metric.__name__ = sklearn_fn.__name__
    return metric


def _default_classification_metrics():
    from mloptimizer import _native
    return {
        "accuracy": _native_or(accuracy_score, _native.accuracy, "biu"),
        "balanced_accuracy": _native_or(balanced_accuracy_score, _native.balanced_accuracy, "biu")
    }


def _default_regression_metrics():
    from mloptimizer import _native
    return {
        "mae": _native_or(mean_absolute_error, lambda t, p: _native.mean_error(t, p, 1), "biuf"),
        "mse": _native_or(mean_squared_error, lambda t, p: _native.mean_error(t, p, 2), "biuf"),
        "rmse": _native_or(root_mean_squared_error, lambda t, p: _native.mean_error(t, p, 2) ** 0.5, "biuf")
    }


class Evaluator:
    """
    Evaluator class to evaluate the performance of a classifier

    Parameters
    ----------
    features : array-like
        The features to use to evaluate the classifier
    labels : array-like
        The labels to use to evaluate the classifier
    eval_function : function
        The evaluation function to use to evaluate the performance of the classifier
    fitness_score : str
        The fitness score to use to evaluate the performance of the classifier
    metrics : dict
        The metrics to use to evaluate the performance of the classifier
        Dictionary of the form {"metric_name": metric_function}
    tracker : Tracker
        The tracker to use to log the evaluations
    individual_utils : IndividualUtils
        The individual utils to use to get the classifier from the individual
    seed : int
        The random seed to use for reproducibility
    """

    def __init__(self, estimator_class, features: np.array, labels: np.array, eval_function, fitness_score=None,
                 metrics=None, tracker: Tracker = None, individual_utils=None, seed: int = 0):

        self.estimator_class = estimator_class
        if not is_classifier(self.estimator_class) and not is_regressor(self.estimator_class):
            raise ValueError(f"The estimator class {self.estimator_class} must be a classifier or a regressor")

        self.eval_function = eval_function
        self.fitness_score = fitness_score
        self.tracker = tracker
        self.features = features
        self.labels = labels
        self.individual_utils = individual_utils
        self.seed = seed

        if metrics is None:
            if is_classifier(self.estimator_class):
                self.metrics = _default_classification_metrics()
                if fitness_score is None:
                    self.fitness_score = "accuracy"
                else:
                    self.fitness_score = fitness_score
            elif is_regressor(self.estimator_class):
                self.metrics = _default_regression_metrics()
                if fitness_score is None:
                    self.fitness_score = "rmse"
                else:
                    self.fitness_score = fitness_score
        else:
            self.metrics = metrics

    def evaluate(self, clf, features, labels):
        """
        Evaluate the performance of a classifier

        Parameters
        ----------
        clf : object
            The classifier to evaluate
        features : array-like
            The features to use to evaluate the classifier
        labels : array-like
            The labels to use to evaluate the classifier

        Returns
        -------
        metrics : dict
            Dictionary of the form {"metric_name": metric_value}
        """
        # inspect.signature es caro; se cachea por función (eval_function puede reasignarse)
        if getattr(self, "_sig_cache", (None,))[0] is not self.eval_function:
            import inspect
            self._sig_cache = (self.eval_function, list(inspect.signature(self.eval_function).parameters))
        param_names = self._sig_cache[1]

        # Match old-style: features, labels, clf, metrics
        if param_names[:4] == ["features", "labels", "clf", "metrics"]:
            if "random_state" in param_names:
                return self.eval_function(features, labels, clf, self.metrics, random_state=self.seed)
            else:
                return self.eval_function(features, labels, clf, self.metrics)

        # Match new-style: clf, X, y, metrics
        elif param_names[:4] == ["estimator", "X", "y", "metrics"]:
            if "random_state" in param_names:
                return self.eval_function(clf, features, labels, self.metrics, random_state=self.seed)
            else:
                return self.eval_function(clf, features, labels, self.metrics)


        # Fallback for partial matches
        else:
            raise TypeError(
                f"The evaluation function `{self.eval_function.__name__}` does not match expected signatures.\n"
                "It should be either:\n"
                "  (features, labels, clf, metrics[, random_state]) [OLD STYLE], or\n"
                "  (clf, X, y, metrics[, random_state]) [NEW STYLE].\n"
                f"Found parameters: {param_names}"
            )

    def evaluate_individual(self, individual):
        clf = self.individual_utils.get_clf(individual)
        metrics = self.evaluate(clf=clf, features=self.features, labels=self.labels)
        if self.tracker is not None:
            self.tracker.log_evaluation(clf, metrics,
                                        fitness_score=metrics[self.fitness_score],
                                        greater_is_better=is_classifier(clf))
        return (metrics[self.fitness_score],)
