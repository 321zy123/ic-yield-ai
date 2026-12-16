"""Preprocessing pipelines and model definitions.

All preprocessing steps live inside the pipeline so that they are fitted on
the training fold only.  This is important for the SECOM dataset because the
feature selection / missing-value statistics can otherwise leak information
from the test fold.
"""

from __future__ import annotations

import copy
import os
import random

import numpy as np
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin, clone
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import RobustScaler
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier


SEED = 2026


class SelectOrderedKBest(TransformerMixin, BaseEstimator):
    """Select the top-k features by univariate F-score and order by score.

    A 1D convolution needs a one-dimensional input.  The original SECOM
    columns are anonymised and have no spatial meaning, so we give the
    convolution a stable order by sorting the selected features by their
    training-fold F-score.
    """

    def __init__(self, k: int = 50):
        self.k = k

    def fit(self, X, y):
        X = np.asarray(X)
        scores, _ = f_classif(X, y)
        scores = np.nan_to_num(scores, nan=-np.inf, posinf=np.inf, neginf=-np.inf)
        self.scores_ = scores
        n_select = min(int(self.k), X.shape[1])
        self.indices_ = np.argsort(-scores)[:n_select]
        self.n_features_in_ = X.shape[1]
        return self

    def transform(self, X):
        return np.asarray(X)[:, self.indices_]


def make_selector(k: int, ordered: bool = False):
    if ordered:
        return SelectOrderedKBest(k=k)
    return SelectKBest(f_classif, k=k)


def make_preprocessor(
    k: int | None = 100,
    *,
    add_indicator: bool = True,
    ordered: bool = False,
):
    """Imputation + scaling + feature selection, all fitted on train only."""

    steps = [
        ("imputer", SimpleImputer(strategy="median", add_indicator=add_indicator)),
        ("scaler", RobustScaler()),
    ]
    if k is not None:
        steps.append(("selector", make_selector(k, ordered=ordered)))
    return steps


def make_classifier(
    name: str,
    *,
    seed: int = SEED,
    rf_class_weight: str | None = "balanced_subsample",
    mlp_hidden: tuple[int, int] = (128, 64),
    mlp_dropout: float = 0.3,
):
    name = name.lower()
    if name == "lr":
        return LogisticRegression(
            C=0.05,
            max_iter=3000,
            class_weight="balanced",
            random_state=seed,
        )
    if name == "rf":
        return RandomForestClassifier(
            n_estimators=800,
            min_samples_leaf=2,
            max_features="sqrt",
            class_weight=rf_class_weight,
            n_jobs=-1,
            random_state=seed,
        )
    if name == "xgb":
        return XGBClassifier(
            n_estimators=300,
            max_depth=3,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.5,
            scale_pos_weight=14.0,
            eval_metric="aucpr",
            tree_method="hist",
            n_jobs=-1,
            random_state=seed,
        )
    if name == "mlp":
        return TorchMLPClassifier(
            hidden=mlp_hidden,
            dropout=mlp_dropout,
            random_state=seed,
        )
    if name == "cnn":
        return TorchCNNClassifier(random_state=seed)
    if name == "svc":
        from sklearn.svm import SVC

        return SVC(C=1.0, class_weight="balanced", probability=True, random_state=seed)
    raise ValueError(f"Unknown model: {name}")


def make_estimator(
    name: str,
    *,
    k: int | None = 100,
    seed: int = SEED,
    ordered: bool = False,
    add_indicator: bool = True,
    rf_class_weight: str | None = "balanced_subsample",
    mlp_hidden: tuple[int, int] = (128, 64),
    mlp_dropout: float = 0.3,
):
    """Return a full preprocessing + classifier pipeline."""

    steps = make_preprocessor(k, add_indicator=add_indicator, ordered=ordered)
    steps.append(
        (
            "classifier",
            make_classifier(
                name,
                seed=seed,
                rf_class_weight=rf_class_weight,
                mlp_hidden=mlp_hidden,
                mlp_dropout=mlp_dropout,
            ),
        )
    )
    return ImbPipeline(steps)


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    import torch

    torch.manual_seed(seed)


def _pos_weight(y) -> "object":
    import torch

    y = np.asarray(y, dtype=float)
    positives = max(float(y.sum()), 1.0)
    negatives = float(len(y)) - positives
    return torch.tensor(negatives / positives, dtype=torch.float32)


def _make_loader(X, y, batch_size: int, shuffle: bool):
    import torch
    from torch.utils.data import DataLoader, TensorDataset

    dataset = TensorDataset(
        torch.tensor(np.asarray(X), dtype=torch.float32),
        torch.tensor(np.asarray(y), dtype=torch.float32),
    )
    # BatchNorm1d cannot train on a batch of size one.
    drop_last = len(dataset) % batch_size == 1
    return DataLoader(
        dataset,
        batch_size=min(batch_size, len(dataset)),
        shuffle=shuffle,
        drop_last=drop_last,
    )


def _train_fixed(model, X, y, *, epochs, batch_size, lr, weight_decay, seed):
    import torch
    import torch.nn as nn

    _set_seed(seed)
    loader = _make_loader(X, y, batch_size, shuffle=True)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=_pos_weight(y))
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    model.train()
    for _ in range(max(1, int(epochs))):
        for xb, yb in loader:
            optimizer.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            optimizer.step()
    return model


def _train_with_early_stopping(
    model,
    X_train,
    y_train,
    X_val,
    y_val,
    *,
    max_epochs,
    patience,
    batch_size,
    lr,
    weight_decay,
    seed,
):
    import torch
    import torch.nn as nn
    from sklearn.metrics import average_precision_score

    _set_seed(seed)
    loader = _make_loader(X_train, y_train, batch_size, shuffle=True)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=_pos_weight(y_train))
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    best_state = copy.deepcopy(model.state_dict())
    best_score = -np.inf
    best_epoch = 1
    bad_epochs = 0
    for epoch in range(1, max_epochs + 1):
        model.train()
        for xb, yb in loader:
            optimizer.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            optimizer.step()
        model.eval()
        with torch.no_grad():
            val_logits = model(torch.tensor(np.asarray(X_val), dtype=torch.float32))
            val_proba = torch.sigmoid(val_logits).cpu().numpy()
        if len(np.unique(y_val)) < 2:
            score = -np.inf
        else:
            score = average_precision_score(y_val, val_proba)
        if score > best_score + 1e-4:
            best_state = copy.deepcopy(model.state_dict())
            best_score = score
            best_epoch = epoch
            bad_epochs = 0
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                break
    model.load_state_dict(best_state)
    return best_epoch, best_score


class _TorchBase(BaseEstimator, ClassifierMixin):
    """Shared plumbing for the two PyTorch classifiers."""

    def __init__(
        self,
        *,
        network: str = "mlp",
        hidden=(128, 64),
        dropout: float = 0.3,
        width: int = 32,
        lr: float = 1e-3,
        weight_decay: float = 1e-4,
        batch_size: int = 64,
        max_epochs: int = 200,
        patience: int = 25,
        val_fraction: float = 0.2,
        random_state: int = SEED,
    ):
        self.network = network
        self.hidden = hidden
        self.dropout = dropout
        self.width = width
        self.lr = lr
        self.weight_decay = weight_decay
        self.batch_size = batch_size
        self.max_epochs = max_epochs
        self.patience = patience
        self.val_fraction = val_fraction
        self.random_state = random_state

    def _forward(self, model, x):
        return model(x)

    def fit(self, X, y):
        import torch
        import torch.nn as nn

        torch.set_num_threads(int(os.environ.get("TORCH_NUM_THREADS", "4")))
        X = np.asarray(X, dtype=np.float32)
        y = np.asarray(y, dtype=float)
        self.classes_ = np.unique(y)
        self.n_features_in_ = X.shape[1]
        if len(self.classes_) < 2:
            raise ValueError("At least two classes are required.")

        indices = np.arange(len(y))
        stratify = y if min(np.bincount(y.astype(int))) >= 2 else None
        train_idx, val_idx = train_test_split(
            indices,
            test_size=self.val_fraction,
            random_state=self.random_state,
            stratify=stratify,
        )
        # Let early stopping pick the training length, then refit on the full
        # training fold so the final model is not disadvantaged by using only
        # 80% of the available training data.
        probe = self._build(X.shape[1])
        best_epoch, _ = _train_with_early_stopping(
            probe,
            X[train_idx],
            y[train_idx],
            X[val_idx],
            y[val_idx],
            max_epochs=self.max_epochs,
            patience=self.patience,
            batch_size=self.batch_size,
            lr=self.lr,
            weight_decay=self.weight_decay,
            seed=self.random_state,
        )
        final_model = self._build(X.shape[1])
        _train_fixed(
            final_model,
            X,
            y,
            epochs=best_epoch,
            batch_size=self.batch_size,
            lr=self.lr,
            weight_decay=self.weight_decay,
            seed=self.random_state + 1,
        )
        self.model_ = final_model
        return self

    def predict_proba(self, X):
        import torch

        X = np.asarray(X, dtype=np.float32)
        self.model_.eval()
        with torch.no_grad():
            logits = self._forward(self.model_, torch.tensor(X))
            proba = torch.sigmoid(logits).cpu().numpy()
        return np.column_stack([1.0 - proba, proba])

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


class TorchMLPClassifier(_TorchBase):
    """Two-hidden-layer MLP trained with class-weighted BCE loss."""

    def __init__(
        self,
        *,
        hidden=(128, 64),
        dropout: float = 0.3,
        lr: float = 1e-3,
        weight_decay: float = 1e-4,
        batch_size: int = 64,
        max_epochs: int = 200,
        patience: int = 25,
        val_fraction: float = 0.2,
        random_state: int = SEED,
    ):
        super().__init__(
            network="mlp",
            hidden=hidden,
            dropout=dropout,
            lr=lr,
            weight_decay=weight_decay,
            batch_size=batch_size,
            max_epochs=max_epochs,
            patience=patience,
            val_fraction=val_fraction,
            random_state=random_state,
        )

    def _build(self, n_features: int):
        import torch.nn as nn

        class SqueezeLast(nn.Module):
            def forward(self, x):
                return x.squeeze(-1)

        layers = []
        previous = n_features
        for h in self.hidden:
            layers.extend(
                [
                    nn.Linear(previous, int(h)),
                    nn.BatchNorm1d(int(h)),
                    nn.ReLU(),
                    nn.Dropout(self.dropout),
                ]
            )
            previous = int(h)
        return nn.Sequential(*layers, nn.Linear(previous, 1), SqueezeLast())


class TorchCNNClassifier(_TorchBase):
    """A compact 1D-CNN over the ordered top-k feature vector."""

    def __init__(
        self,
        *,
        width: int = 32,
        dropout: float = 0.2,
        lr: float = 1e-3,
        weight_decay: float = 1e-4,
        batch_size: int = 64,
        max_epochs: int = 200,
        patience: int = 25,
        val_fraction: float = 0.2,
        random_state: int = SEED,
    ):
        super().__init__(
            network="cnn",
            width=width,
            dropout=dropout,
            lr=lr,
            weight_decay=weight_decay,
            batch_size=batch_size,
            max_epochs=max_epochs,
            patience=patience,
            val_fraction=val_fraction,
            random_state=random_state,
        )

    def _build(self, n_features: int):
        import torch.nn as nn

        class ConvNet(nn.Module):
            def __init__(self, net):
                super().__init__()
                self.net = net

            def forward(self, x):
                return self.net(x.unsqueeze(1)).squeeze(-1)

        w = int(self.width)
        net = nn.Sequential(
            nn.Conv1d(1, w, kernel_size=5, padding=2),
            nn.BatchNorm1d(w),
            nn.ReLU(),
            nn.Conv1d(w, w, kernel_size=3, padding=1),
            nn.BatchNorm1d(w),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Dropout(self.dropout),
            nn.Conv1d(w, 2 * w, kernel_size=3, padding=1),
            nn.BatchNorm1d(2 * w),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Linear(2 * w, 1),
        )
        return ConvNet(net)
