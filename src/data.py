"""Data loading utilities for the UCI SECOM dataset.

The dataset describes a semiconductor manufacturing process.  Each row is a
wafer, each column is an anonymised in-line sensor measurement, and the label
indicates whether the wafer passed (-1) or failed (1).
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = PROJECT_ROOT / "data" / "raw"
DATA_FILE = RAW_DIR / "secom.data"
LABEL_FILE = RAW_DIR / "secom_labels.data"


def load_secom(root: Path | str | None = None):
    """Return features (DataFrame), binary labels (ndarray), and timestamps.

    Parameters
    ----------
    root:
        Optional directory containing ``secom.data`` and ``secom_labels.data``.
        Defaults to ``data/raw``.
    """

    root = Path(root) if root is not None else RAW_DIR
    data_path = root / "secom.data"
    label_path = root / "secom_labels.data"
    if not data_path.exists() or not label_path.exists():
        raise FileNotFoundError(
            f"SECOM files not found in {root}. Run `python data/download_data.py` first."
        )

    features = pd.read_csv(data_path, sep=r"\s+", header=None)
    features.columns = [f"F{i:03d}" for i in range(features.shape[1])]
    labels = pd.read_csv(
        label_path,
        sep=r"\s+",
        header=None,
        names=["label", "time"],
    )
    y = (labels["label"] == 1).to_numpy(dtype=int)
    timestamps = pd.to_datetime(labels["time"], format="%d/%m/%Y %H:%M:%S")
    return features, y, timestamps


def basic_stats(features: pd.DataFrame, y, timestamps) -> dict:
    """Compute the descriptive statistics reported in the paper."""

    missing_per_column = features.isna().mean()
    return {
        "n_samples": int(features.shape[0]),
        "n_features": int(features.shape[1]),
        "n_fail": int(y.sum()),
        "n_pass": int((y == 0).sum()),
        "fail_rate": float(y.mean()),
        "missing_rate": float(features.isna().to_numpy().mean()),
        "constant_columns": int((features.nunique(dropna=True) <= 1).sum()),
        "columns_missing_gt_50pct": int((missing_per_column > 0.5).sum()),
        "columns_missing_gt_80pct": int((missing_per_column > 0.8).sum()),
        "start": str(timestamps.min()),
        "end": str(timestamps.max()),
    }
