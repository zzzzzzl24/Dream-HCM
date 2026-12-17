"""Save binary confusion matrices for validation and external evaluation."""

import numpy as np


LABELS = (0, 1)
def confusion_counts(targets, probabilities, threshold):
    targets = np.asarray(targets, dtype=np.int64)
    probabilities = np.asarray(probabilities, dtype=np.float64)
    if targets.shape != probabilities.shape or targets.ndim != 1:
        raise ValueError("Targets and probabilities must be matching one-dimensional arrays")
    if not np.isin(targets, LABELS).all() or not np.isfinite(probabilities).all():
        raise ValueError("Invalid labels or probabilities")
    predicted = (probabilities >= threshold).astype(np.int64)
    matrix = np.zeros((2, 2), dtype=np.int64)
    np.add.at(matrix, (targets, predicted), 1)
    return matrix


def classification_metrics(targets, probabilities, threshold):
    """Return the reference Swin classification metrics at a chosen threshold."""
    from sklearn.metrics import average_precision_score, roc_auc_score

    targets = np.asarray(targets, dtype=np.int64)
    probabilities = np.asarray(probabilities, dtype=np.float64)
    matrix = confusion_counts(targets, probabilities, threshold)
    tn, fp, fn, tp = (int(value) for value in matrix.ravel())
    if len(targets) == 0:
        raise ValueError("Cannot evaluate an empty split")
    sensitivity = tp / (tp + fn) if tp + fn else None
    specificity = tn / (tn + fp) if tn + fp else None
    both_classes = len(np.unique(targets)) == 2
    return {
        "n": len(targets),
        "positives": int(targets.sum()),
        "auroc": float(roc_auc_score(targets, probabilities)) if both_classes else None,
        "auprc": float(average_precision_score(targets, probabilities)) if targets.sum() else None,
        "accuracy": float((tp + tn) / len(targets)),
        "sensitivity": sensitivity,
        "specificity": specificity,
        "balanced_accuracy": float((sensitivity + specificity) / 2)
        if sensitivity is not None and specificity is not None else None,
        "threshold": float(threshold),
        "tn": tn, "fp": fp, "fn": fn, "tp": tp,
    }



def select_youden_threshold(labels, scores):
    labels = np.asarray(labels, dtype=int)
    scores = np.asarray(scores, dtype=float)
    if len(np.unique(labels)) < 2:
        return 0.5
    best_threshold, best_j = 0.5, -np.inf
    for threshold in np.unique(scores):
        prediction = scores >= threshold
        tp = np.sum(prediction & (labels == 1))
        tn = np.sum(~prediction & (labels == 0))
        fp = np.sum(prediction & (labels == 0))
        fn = np.sum(~prediction & (labels == 1))
        sensitivity = tp / (tp + fn) if tp + fn else 0.0
        specificity = tn / (tn + fp) if tn + fp else 0.0
        j_statistic = sensitivity + specificity - 1
        if j_statistic > best_j:
            best_threshold, best_j = float(threshold), j_statistic
    return best_threshold

