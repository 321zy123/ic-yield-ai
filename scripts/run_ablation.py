"""Ablation study using the random forest as the reference model."""

from __future__ import annotations

import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.base import clone
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.impute import SimpleImputer
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.preprocessing import RobustScaler

warnings.filterwarnings("ignore")

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.data import load_secom
from src.evaluation import fold_metrics
from src.models import SEED, make_classifier


def build_rf(
    *,
    k=100,
    class_weight="balanced_subsample",
    add_indicator=True,
    smote=False,
):
    steps = [
        ("imputer", SimpleImputer(strategy="median", add_indicator=add_indicator)),
        ("scaler", RobustScaler()),
    ]
    if k is not None:
        steps.append(("selector", SelectKBest(f_classif, k=k)))
    if smote:
        steps.append(("smote", SMOTE(random_state=SEED)))
    steps.append(
        (
            "classifier",
            make_classifier(
                "rf",
                seed=SEED,
                rf_class_weight=class_weight,
            ),
        )
    )
    return ImbPipeline(steps)


def evaluate(name, estimator, X, y, splits):
    aps, aucs, r10, p10 = [], [], [], []
    for train_idx, test_idx in splits:
        fitted = clone(estimator).fit(X[train_idx], y[train_idx])
        proba = fitted.predict_proba(X[test_idx])[:, 1]
        metrics = fold_metrics(y[test_idx], proba)
        aps.append(metrics["ap"])
        aucs.append(metrics["auc"])
        r10.append(metrics["recall_at_10pct"])
        p10.append(metrics["precision_at_10pct"])
    return {
        "configuration": name,
        "ap_mean": np.mean(aps),
        "ap_std": np.std(aps),
        "auc_mean": np.mean(aucs),
        "auc_std": np.std(aucs),
        "recall_at_10pct": np.mean(r10),
        "precision_at_10pct": np.mean(p10),
    }


def main():
    features, y, _ = load_secom()
    X = features.to_numpy()
    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=SEED)
    splits = list(cv.split(X, y))
    configs = [
        ("特征选择 k=50", build_rf(k=50)),
        ("特征选择 k=100（主模型）", build_rf(k=100)),
        ("特征选择 k=150", build_rf(k=150)),
        ("特征选择 k=200", build_rf(k=200)),
        ("全部特征（k=None）", build_rf(k=None)),
        ("类别权重 None", build_rf(class_weight=None)),
        ("类别权重 balanced_subsample", build_rf(class_weight="balanced_subsample")),
        ("SMOTE 过采样（类别权重 None）", build_rf(class_weight=None, smote=True)),
        ("无缺失指示变量", build_rf(add_indicator=False)),
    ]
    rows = []
    start = time.time()
    for name, estimator in configs:
        t0 = time.time()
        rows.append(evaluate(name, estimator, X, y, splits))
        print(f"{name}: done in {time.time() - t0:.0f}s", flush=True)
    table = pd.DataFrame(rows).round(4)
    output_dir = PROJECT_ROOT / "results"
    output_dir.mkdir(exist_ok=True)
    table.to_csv(output_dir / "ablation.csv", index=False)
    print(table.to_string(index=False))
    print(f"Total {time.time() - start:.0f}s")


if __name__ == "__main__":
    main()
