"""Loading and splitting the hand-landmark dataset."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from . import config


def load_dataset(path=None):
    """Load the assembled 16-class dataset (88 features per sample).

    Built by `python -m src.build_dataset` from the real recordings plus the
    synthesised signs.
    """
    path = path or config.DATASET_NPZ
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Run `python -m src.build_dataset` first."
        )

    data = np.load(path, allow_pickle=True)
    X = data["X"].astype(np.float32)
    y = data["y"].astype(np.int64)
    if X.shape[1] != config.NUM_FEATURES:
        raise ValueError(
            f"Expected {config.NUM_FEATURES} features, got {X.shape[1]}"
        )
    return X, y


def load_origins(path=None) -> np.ndarray:
    """Per-sample provenance tag: recorded / recorded (yours) / synthesised."""
    path = path or config.DATASET_NPZ
    return np.load(path, allow_pickle=True)["origins"]


def split(X, y, test_size=config.TEST_SIZE, random_state=config.RANDOM_STATE):
    """Stratified train/test split so every gesture keeps its class balance."""
    return train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )


def class_distribution(y, labels=None) -> pd.DataFrame:
    labels = labels or config.load_labels()
    counts = pd.Series(y).value_counts().sort_index()
    return pd.DataFrame(
        {
            "id": counts.index,
            "gesture": [labels[i] if i < len(labels) else str(i) for i in counts.index],
            "samples": counts.to_numpy(),
            "share": (counts / counts.sum()).round(4).to_numpy(),
        }
    ).reset_index(drop=True)
