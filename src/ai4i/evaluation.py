"""Classification metrics and uncertainty summaries."""
import numpy as np
from sklearn.metrics import (accuracy_score, average_precision_score, balanced_accuracy_score,
    confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score)

def calculate_metrics(y_true, y_pred, scores):
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    both = len(np.unique(y_true)) == 2
    return {"Accuracy": float(accuracy_score(y_true, y_pred)),
        "Balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "Precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "Recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "F1": float(f1_score(y_true, y_pred, zero_division=0)),
        "AP": float(average_precision_score(y_true, scores)) if both else None,
        "ROC_AUC": float(roc_auc_score(y_true, scores)) if both else None,
        "TN": int(tn), "FP": int(fp), "FN": int(fn), "TP": int(tp)}

def bootstrap_intervals(y_true, y_pred, n_boot=1000, seed=42):
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    rng = np.random.default_rng(seed)
    values = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(y_true), len(y_true))
        truth, pred = y_true[idx], y_pred[idx]
        tp = np.sum((truth == 1) & (pred == 1)); fp = np.sum((truth == 0) & (pred == 1)); fn = np.sum((truth == 1) & (pred == 0))
        values.append([2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0, tp/(tp+fn) if tp+fn else 0])
    bounds = np.quantile(np.asarray(values), [.025, .975], axis=0)
    return {"n_boot": n_boot, "F1_95_low": float(bounds[0, 0]), "F1_95_high": float(bounds[1, 0]),
            "Recall_95_low": float(bounds[0, 1]), "Recall_95_high": float(bounds[1, 1]),
            "note": "Fixed model and test records resampled; excludes new-site and retraining uncertainty."}
