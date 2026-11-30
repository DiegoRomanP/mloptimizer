"""Datos y métricas compartidos por el notebook y por run_ga.py."""
import os

import pandas as pd
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "wdbc.csv")
SPLIT_SEED = 0  # partición train/test fija: la varianza entre semillas viene solo de la búsqueda


def load_data(holdout=False):
    """Devuelve X_tr, X_te, y_tr, y_te. Sin holdout, train = todo el dataset (protocolo del paper)."""
    df = pd.read_csv(DATA)
    X, y = df.drop(columns="target").to_numpy(), df["target"].to_numpy()
    if not holdout:
        return X, None, y, None
    return train_test_split(X, y, test_size=0.2, stratify=y, random_state=SPLIT_SEED)


def test_metrics(model, X_te, y_te):
    pred = model.predict(X_te)
    proba = model.predict_proba(X_te)[:, 1]
    return {
        "test_bal_acc": float(balanced_accuracy_score(y_te, pred)),
        "test_acc": float(accuracy_score(y_te, pred)),
        "test_f1": float(f1_score(y_te, pred)),
        "test_auc": float(roc_auc_score(y_te, proba)),
    }
