from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score


def threshold_at_fpr(y_true: np.ndarray, scores: np.ndarray, target_fpr: float) -> float:
    """Choose the smallest score threshold whose benign FPR is <= target_fpr.

    This is intentionally computed on the validation split, never the test split.
    """
    if not 0 < target_fpr < 1:
        raise ValueError("target_fpr must be between 0 and 1")
    negatives = np.asarray(scores)[np.asarray(y_true) == 0]
    if negatives.size == 0:
        raise ValueError("y_true must contain at least one benign example")
    return float(np.quantile(negatives, 1.0 - target_fpr))


def classification_metrics(
    y_true: np.ndarray,
    scores: np.ndarray,
    threshold: float,
) -> dict[str, float | int]:
    """Return precision/recall/FPR and AUC metrics at a fixed threshold."""
    y_true = np.asarray(y_true)
    scores = np.asarray(scores)
    pred = scores >= threshold
    tp = int(np.sum((pred == 1) & (y_true == 1)))
    fp = int(np.sum((pred == 1) & (y_true == 0)))
    fn = int(np.sum((pred == 0) & (y_true == 1)))
    tn = int(np.sum((pred == 0) & (y_true == 0)))
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    fpr = fp / (fp + tn) if (fp + tn) else 0.0
    return {
        "threshold": float(threshold),
        "precision": precision,
        "recall": recall,
        "fpr": fpr,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "roc_auc": float(roc_auc_score(y_true, scores)),
        "average_precision": float(average_precision_score(y_true, scores)),
    }
