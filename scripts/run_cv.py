"""Main repeated-CV benchmark (5 models x 5 repeats x 5 folds)."""

from __future__ import annotations

import sys
import time
import warnings
from pathlib import Path

import pandas as pd

warnings.filterwarnings("ignore")

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.data import load_secom
from src.evaluation import run_repeated_cv
from src.models import SEED, make_estimator


def main():
    features, y, _ = load_secom()
    X = features.to_numpy()

    # Feature counts were fixed in a preliminary experiment.  The deep models
    # use a smaller k because they have many more parameters than the trees.
    model_specs = {
        "LR": make_estimator("lr", k=100, seed=SEED),
        "RF": make_estimator("rf", k=100, seed=SEED),
        "XGBoost": make_estimator("xgb", k=100, seed=SEED),
        "MLP": make_estimator("mlp", k=50, seed=SEED),
        "1D-CNN": make_estimator("cnn", k=50, seed=SEED, ordered=True),
    }

    start = time.time()
    fold_table, predictions, summary = run_repeated_cv(
        model_specs,
        X,
        y,
        n_splits=5,
        n_repeats=5,
        seed=SEED,
        alert_rate=0.1,
    )
    output_dir = PROJECT_ROOT / "results"
    output_dir.mkdir(exist_ok=True)
    fold_table.to_csv(output_dir / "cv_fold_metrics.csv", index=False)
    predictions.to_csv(output_dir / "cv_predictions.csv", index=False)
    summary.to_csv(output_dir / "cv_summary.csv", index=False)
    print("\n=== Summary ===")
    print(summary.to_string(index=False))
    print(f"\nDone in {time.time() - start:.0f}s")


if __name__ == "__main__":
    main()
