"""Feature attribution for the reference random forest.

The model is trained on the first 80% of wafers; SHAP values and permutation
importance are computed on the held-out last 20% so that the explanation is
not calculated on training data.
"""

from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import shap
from sklearn.inspection import permutation_importance
from sklearn.pipeline import Pipeline

warnings.filterwarnings("ignore")

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.data import load_secom
from src.models import SEED, make_classifier, make_preprocessor


def main():
    features, y, _ = load_secom()
    X = features.to_numpy()
    n_train = int(len(y) * 0.8)
    X_train, X_test = X[:n_train], X[n_train:]
    y_train, y_test = y[:n_train], y[n_train:]

    prep = Pipeline(make_preprocessor(k=100))
    X_train_t = prep.fit_transform(X_train, y_train)
    X_test_t = prep.transform(X_test)

    model = make_classifier("rf", seed=SEED)
    model.fit(X_train_t, y_train)

    imputer = prep.named_steps["imputer"]
    selector = prep.named_steps["selector"]
    base_names = list(features.columns)
    names = base_names + [
        f"MI_{features.columns[j]}" for j in imputer.indicator_.features_
    ]
    selected_idx = selector.get_support(indices=True)
    selected_names = np.array([names[i] for i in selected_idx])

    print(f"Explaining {len(X_test)} holdout wafers with {len(selected_names)} features")
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_test_t)
    if isinstance(shap_values, list):
        shap_values = shap_values[1]
    elif np.ndim(shap_values) == 3:
        shap_values = shap_values[:, :, 1]
    shap_values = np.asarray(shap_values)
    print("SHAP values shape:", shap_values.shape)

    output_dir = PROJECT_ROOT / "results"
    output_dir.mkdir(exist_ok=True)
    np.savez_compressed(
        output_dir / "shap_analysis.npz",
        shap_values=shap_values,
        feature_values=X_test_t,
        feature_names=selected_names,
    )
    importance = pd.DataFrame(
        {
            "feature": selected_names,
            "mean_abs_shap": np.abs(shap_values).mean(axis=0),
            "mean_shap": shap_values.mean(axis=0),
        }
    ).sort_values("mean_abs_shap", ascending=False)
    importance.to_csv(output_dir / "shap_importance.csv", index=False)

    perm = permutation_importance(
        model,
        X_test_t,
        y_test,
        scoring="average_precision",
        n_repeats=5,
        random_state=SEED,
        n_jobs=1,
    )
    permutation = pd.DataFrame(
        {
            "feature": selected_names,
            "importance_mean": perm.importances_mean,
            "importance_std": perm.importances_std,
        }
    ).sort_values("importance_mean", ascending=False)
    permutation.to_csv(output_dir / "permutation_importance.csv", index=False)
    print("\nTop 15 SHAP features:")
    print(importance.head(15).to_string(index=False))
    print("\nTop 15 permutation features:")
    print(permutation.head(15).to_string(index=False))


if __name__ == "__main__":
    main()
