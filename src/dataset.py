"""Loading and splitting the hand-landmark dataset."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from . import config


def load_dataset(csv_path=None):
    """Read the landmark CSV.

    Layout is `label, x0, y0, x1, y1, ... x20, y20` with no header row —
    42 features per sample, already wrist-relative and scale-normalised.
    """
    csv_path = csv_path or config.KEYPOINT_CSV
    if not csv_path.exists():
        raise FileNotFoundError(
            f"{csv_path} not found. Run `python -m src.download_data` first."
        )

    df = pd.read_csv(csv_path, header=None)
    if df.shape[1] != config.NUM_FEATURES + 1:
        raise ValueError(
            f"Expected {config.NUM_FEATURES + 1} columns, got {df.shape[1]}"
        )

    y = df.iloc[:, 0].to_numpy(dtype=np.int64)
    X = df.iloc[:, 1:].to_numpy(dtype=np.float32)
    return X, y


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
