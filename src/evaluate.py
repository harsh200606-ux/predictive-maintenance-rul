"""Regression, NASA and alert metrics."""
import numpy as np

from src.config import CRITICAL_RUL, WARNING_RUL


def nasa_score(y_true, y_pred) -> float:
    """PHM08 score: late predictions cost more. Lower is better."""
    d = np.asarray(y_pred, dtype=float) - np.asarray(y_true, dtype=float)
    penalty = np.where(d < 0, np.exp(-d / 13) - 1, np.exp(d / 10) - 1)
    return float(penalty.sum())


def alert_metrics(y_true, y_pred, threshold: int) -> dict:
    actual = np.asarray(y_true) <= threshold
    flagged = np.asarray(y_pred) <= threshold
    tp = int((actual & flagged).sum())
    fp = int((~actual & flagged).sum())
    fn = int((actual & ~flagged).sum())
    tn = int((~actual & ~flagged).sum())
    return {
        "precision": tp / (tp + fp) if tp + fp else 0.0,
        "recall": tp / (tp + fn) if tp + fn else 0.0,
        "false_alarm_rate": fp / (fp + tn) if fp + tn else 0.0,
    }


def evaluate(y_true, y_pred) -> dict:
    error = np.asarray(y_pred, dtype=float) - np.asarray(y_true, dtype=float)
    return {
        "rmse": float(np.sqrt(np.mean(error**2))),
        "mae": float(np.mean(np.abs(error))),
        "nasa_score": nasa_score(y_true, y_pred),
        "warning": alert_metrics(y_true, y_pred, WARNING_RUL),
        "critical": alert_metrics(y_true, y_pred, CRITICAL_RUL),
    }