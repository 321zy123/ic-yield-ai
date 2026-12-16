"""Chronological validation and operating-threshold selection.

SECOM rows are ordered by production time.  A random CV can be optimistic
because neighbouring wafers are correlated, so we additionally train on the
first 80% of the rows and test on the last 20%.  The decision threshold is
selected only on the training portion via 3-fold CV, then frozen for the
future test block.
"""

from __future__ import annotations

import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import StratifiedKFold, TimeSeriesSplit, cross_val_predict

warnings.filterwarnings("ignore")

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.data import load_secom
from src.evaluation import (
    best_f1_threshold,
    binary_metrics_at_threshold,
    fold_metrics,
)
from src.models import SEED, make_estimator


def main():
    features, y, timestamps = load_secom()
    X = features.to_numpy()
    n_train = int(len(y) * 0.8)
    X_train, X_test = X[:n_train], X[n_train:]
    y_train, y_test = y[:n_train], y[n_train:]
    print(
        f"Train: {n_train} wafers, {y_train.sum()} failures | "
        f"Test: {len(y_test)} wafers, {y_test.sum()} failures"
    )
    print(
        f"Train time: {timestamps.iloc[0]} -> {timestamps.iloc[n_train - 1]} | "
        f"Test time: {timestamps.iloc[n_train]} -> {timestamps.iloc[-1]}"
    )

    specs = {
        "LR": make_estimator("lr", k=100, seed=SEED),
        "RF": make_estimator("rf", k=100, seed=SEED),
        "XGBoost": make_estimator("xgb", k=100, seed=SEED),
        "MLP": make_estimator("mlp", k=50, seed=SEED),
        "1D-CNN": make_estimator("cnn", k=50, seed=SEED, ordered=True),
    }
    inner_cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=SEED)
    rows = []
    prediction_rows = []
    start = time.time()
    for name, estimator in specs.items():
        t0 = time.time()
        oof = cross_val_predict(
            clone(estimator),
            X_train,
            y_train,
            cv=inner_cv,
            method="predict_proba",
            n_jobs=1,
        )[:, 1]
        threshold, train_f1 = best_f1_threshold(y_train, oof)
        fitted = clone(estimator).fit(X_train, y_train)
        proba = fitted.predict_proba(X_test)[:, 1]
        metrics = fold_metrics(y_test, proba)
        metrics.update(
            {
                "model": name,
                "train_inner_f1": train_f1,
                **binary_metrics_at_threshold(y_test, proba, threshold),
            }
        )
        rows.append(metrics)
        prediction_rows.extend(
            {
                "model": name,
                "sample_index": int(n_train + i),
                "y_true": int(target),
                "y_prob": float(score),
                "threshold": float(threshold),
            }
            for i, (target, score) in enumerate(zip(y_test, proba))
        )
        print(
            f"{name}: AP={metrics['ap']:.3f} AUC={metrics['auc']:.3f} "
            f"thr={threshold:.3f} F1={metrics['f1']:.3f} "
            f"P={metrics['precision']:.3f} R={metrics['recall']:.3f} "
            f"({time.time() - t0:.0f}s)",
            flush=True,
        )

    table = pd.DataFrame(rows)
    output_dir = PROJECT_ROOT / "results"
    output_dir.mkdir(exist_ok=True)
    table.to_csv(output_dir / "temporal_metrics.csv", index=False)
    pd.DataFrame(prediction_rows).to_csv(
        output_dir / "temporal_predictions.csv", index=False
    )

    # Rolling-origin sanity check with the reference random forest.
    rolling_cv = TimeSeriesSplit(n_splits=4)
    rolling_rows = []
    rf = make_estimator("rf", k=100, seed=SEED)
    for fold, (train_idx, test_idx) in enumerate(rolling_cv.split(X)):
        fitted = clone(rf).fit(X[train_idx], y[train_idx])
        proba = fitted.predict_proba(X[test_idx])[:, 1]
        metrics = fold_metrics(y[test_idx], proba)
        metrics.update(
            {
                "model": "RF",
                "fold": fold,
                "train_size": int(len(train_idx)),
                "test_size": int(len(test_idx)),
            }
        )
        rolling_rows.append(metrics)
        print(
            f"Rolling fold {fold}: train={len(train_idx)} test={len(test_idx)} "
            f"AP={metrics['ap']:.3f} AUC={metrics['auc']:.3f}",
            flush=True,
        )
    pd.DataFrame(rolling_rows).to_csv(
        output_dir / "temporal_rolling_rf.csv", index=False
    )
    print(f"Done in {time.time() - start:.0f}s")


if __name__ == "__main__":
    main()
