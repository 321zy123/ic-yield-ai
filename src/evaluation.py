"""Evaluation helpers for the yield-prediction experiments."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    roc_auc_score,
)
from sklearn.model_selection import RepeatedStratifiedKFold


@dataclass(frozen=True)
class AlertMetrics:
    precision_at_alert: float
    recall_at_alert: float
    alert_rate: float


def alert_metrics(y_true, scores, alert_rate: float = 0.1) -> AlertMetrics:
    """Precision/recall when the highest-scoring ``alert_rate`` are flagged.

    This is an operating-point metric that is directly useful for yield
    monitoring: a limited review capacity means only a fraction of wafers can
    be examined.
    """

    y_true = np.asarray(y_true).astype(int)
    scores = np.asarray(scores, dtype=float)
    n = len(y_true)
    k = max(1, int(np.ceil(n * alert_rate)))
    order = np.argsort(-scores, kind="mergesort")[: min(k, n)]
    positives = int(y_true.sum())
    precision = float(y_true[order].mean()) if len(order) else 0.0
    recall = float(y_true[order].sum() / positives) if positives else 0.0
    return AlertMetrics(precision, recall, alert_rate)


def fold_metrics(y_true, scores, alert_rate: float = 0.1) -> dict:
    y_true = np.asarray(y_true).astype(int)
    scores = np.asarray(scores, dtype=float)
    alert = alert_metrics(y_true, scores, alert_rate=alert_rate)
    return {
        "ap": float(average_precision_score(y_true, scores)),
        "auc": float(roc_auc_score(y_true, scores)),
        "precision_at_10pct": alert.precision_at_alert,
        "recall_at_10pct": alert.recall_at_alert,
        "n_test": int(len(y_true)),
        "n_pos": int(y_true.sum()),
        "prevalence": float(y_true.mean()),
    }


def best_f1_threshold(y_true, scores) -> tuple[float, float]:
    """Return (threshold, F1) maximising F1 on given scores."""

    y_true = np.asarray(y_true).astype(int)
    scores = np.asarray(scores, dtype=float)
    precision, recall, thresholds = precision_recall_curve(y_true, scores)
    denom = precision[:-1] + recall[:-1]
    f1 = np.divide(
        2 * precision[:-1] * recall[:-1],
        denom,
        out=np.zeros_like(denom),
        where=denom > 0,
    )
    if len(thresholds) == 0:
        return 0.5, 0.0
    best = int(np.argmax(f1))
    return float(thresholds[best]), float(f1[best])


def binary_metrics_at_threshold(y_true, scores, threshold: float) -> dict:
    y_true = np.asarray(y_true).astype(int)
    y_pred = (np.asarray(scores) >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "threshold": float(threshold),
        "f1": float(f1_score(y_true, y_pred)),
        "precision": float(tp / (tp + fp)) if (tp + fp) else 0.0,
        "recall": float(tp / (tp + fn)) if (tp + fn) else 0.0,
        "tp": int(tp),
        "fp": int(fp),
        "tn": int(tn),
        "fn": int(fn),
    }


def run_repeated_cv(
    estimators: dict,
    X,
    y,
    *,
    n_splits: int = 5,
    n_repeats: int = 5,
    seed: int = 2026,
    alert_rate: float = 0.1,
    verbose: bool = True,
):
    """Evaluate every estimator with repeated stratified k-fold CV.

    Returns the per-fold metric table, per-fold predictions, and summary
    table.  Preprocessing is part of each estimator pipeline and is therefore
    fitted separately on each training fold.
    """

    X = np.asarray(X)
    y = np.asarray(y).astype(int)
    cv = RepeatedStratifiedKFold(n_splits=n_splits, n_repeats=n_repeats, random_state=seed)
    splits = list(cv.split(X, y))
    rows = []
    predictions = []
    for name, estimator in estimators.items():
        for split_id, (train_idx, test_idx) in enumerate(splits):
            repeat = split_id // n_splits
            fold = split_id % n_splits
            fitted = clone(estimator).fit(X[train_idx], y[train_idx])
            proba = fitted.predict_proba(X[test_idx])[:, 1]
            metrics = fold_metrics(y[test_idx], proba, alert_rate=alert_rate)
            metrics.update(
                {"model": name, "repeat": repeat, "fold": fold, "split_id": split_id}
            )
            rows.append(metrics)
            predictions.extend(
                {
                    "model": name,
                    "repeat": repeat,
                    "fold": fold,
                    "sample_index": int(index),
                    "y_true": int(target),
                    "y_prob": float(score),
                }
                for index, target, score in zip(test_idx, y[test_idx], proba)
            )
            if verbose:
                print(
                    f"[{name}] repeat {repeat + 1}/{n_repeats} fold {fold + 1}/{n_splits} "
                    f"AP={metrics['ap']:.3f} AUC={metrics['auc']:.3f}",
                    flush=True,
                )

    fold_table = pd.DataFrame(rows)
    prediction_table = pd.DataFrame(predictions)
    metric_columns = [
        "ap",
        "auc",
        "precision_at_10pct",
        "recall_at_10pct",
    ]
    summary = (
        fold_table.groupby("model")[metric_columns]
        .agg(["mean", "std"])
        .round(4)
    )
    summary.columns = [f"{metric}_{stat}" for metric, stat in summary.columns]
    summary = summary.reset_index()
    prevalence = float(y.mean())
    summary["prevalence"] = prevalence
    summary["ap_lift"] = summary["ap_mean"] / prevalence
    summary = summary.sort_values("ap_mean", ascending=False).reset_index(drop=True)
    return fold_table, prediction_table, summary


def pr_curve_data(y_true, scores):
    precision, recall, _ = precision_recall_curve(y_true, scores)
    return recall, precision
