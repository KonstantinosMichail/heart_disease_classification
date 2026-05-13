# Import metrics
from sklearn.metrics import (
    matthews_corrcoef,
    balanced_accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix
)

import numpy as np

# Define function to compute metrics
def compute_metrics(y_true, y_pred, y_prob):

    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()

    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0

    return {
        "MCC": matthews_corrcoef(y_true, y_pred),
        "AUC": roc_auc_score(y_true, y_prob),
        "BA": balanced_accuracy_score(y_true, y_pred),
        "F1": f1_score(y_true, y_pred),
        "Recall": recall_score(y_true, y_pred),
        "Precision": precision_score(y_true, y_pred),
        "Specificity": specificity,
        "PRAUC": average_precision_score(y_true, y_prob)
    }

# Define metric aggregation function
def aggregate_metrics(list_of_metric_dicts):

    if len(list_of_metric_dicts) == 0:
        return {}

    keys = list_of_metric_dicts[0].keys()
    summary = {}

    for k in keys:

        values = np.array([m[k] for m in list_of_metric_dicts])

        mean = np.mean(values)

        
        std = np.std(values, ddof=1) if len(values) > 1 else 0.0

        ci95 = 1.96 * std / np.sqrt(len(values)) if len(values) > 1 else 0.0

        summary[k] = {
            "mean": mean,
            "std": std,
            "ci95": ci95
        }

    return summary