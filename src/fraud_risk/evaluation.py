import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)


def get_fraud_proba(model, X_data) -> np.ndarray:
    return model.predict_proba(X_data)[:, 1]


def evaluate_predictions(
    model_name: str,
    y_true,
    fraud_proba: np.ndarray,
    threshold: float = 0.5,
) -> dict:
    y_pred = (fraud_proba >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()

    return {
        "model": model_name,
        "threshold": threshold,
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "pr_auc": average_precision_score(y_true, fraud_proba),
        "true_negatives": int(tn),
        "false_positives": int(fp),
        "false_negatives": int(fn),
        "true_positives": int(tp),
    }


def threshold_strategy_label(threshold: float) -> str:
    if threshold <= 0.30:
        return "Aggressive fraud control: higher recall, more false positives"
    if threshold <= 0.70:
        return "Balanced review strategy"
    return "Conservative strategy: fewer false positives, more missed fraud"


def build_threshold_strategy(
    model_name: str,
    y_true,
    fraud_proba: np.ndarray,
    thresholds: list[float],
) -> pd.DataFrame:
    rows = []
    for threshold in thresholds:
        row = evaluate_predictions(model_name, y_true, fraud_proba, threshold=threshold)
        row["strategy"] = threshold_strategy_label(threshold)
        rows.append(row)
    return pd.DataFrame(rows)
