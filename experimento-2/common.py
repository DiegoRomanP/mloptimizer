"""Datos y métricas de Covertype compartidos por el notebook y por run_search.py."""
import numpy as np
from sklearn.datasets import fetch_covtype
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from sklearn.model_selection import train_test_split

SPLIT_SEED = 0   # particiones fijas: la varianza entre semillas viene solo de la búsqueda
N_TEST = 10_000  # el mismo conjunto de test para todos los tamaños de entrenamiento


def load_data(n_train):
    """Covertype: test estratificado fijo de 10k filas y un subconjunto estratificado de n_train del resto."""
    X, y = fetch_covtype(return_X_y=True)  # se descarga una vez y queda en ~/scikit_learn_data
    y = y - 1  # clases 0..6 (XGBoost exige etiquetas desde 0)
    X_pool, X_te, y_pool, y_te = train_test_split(X, y, test_size=N_TEST, stratify=y, random_state=SPLIT_SEED)
    X_tr, _, y_tr, _ = train_test_split(X_pool, y_pool, train_size=n_train, stratify=y_pool, random_state=SPLIT_SEED)
    return np.ascontiguousarray(X_tr), X_te, y_tr, y_te


def test_metrics(model, X_te, y_te):
    pred = model.predict(X_te)
    return {
        "test_bal_acc": float(balanced_accuracy_score(y_te, pred)),
        "test_acc": float(accuracy_score(y_te, pred)),
        "test_f1_macro": float(f1_score(y_te, pred, average="macro")),
    }
