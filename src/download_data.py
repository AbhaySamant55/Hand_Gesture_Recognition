"""Fetch the hand-landmark dataset so the repo stays small.

    python -m src.download_data
"""
from __future__ import annotations

import urllib.request

from . import config

KEYPOINT_URL = (
    "https://raw.githubusercontent.com/kinivi/"
    "hand-gesture-recognition-mediapipe/main/model/keypoint_classifier/keypoint.csv"
)
LABEL_URL = (
    "https://raw.githubusercontent.com/kinivi/"
    "hand-gesture-recognition-mediapipe/main/model/keypoint_classifier/"
    "keypoint_classifier_label.csv"
)


def _get(url: str, dest, label: str) -> None:
    if dest.exists():
        print(f"  {label}: already present ({dest.stat().st_size / 1024:.0f} KB)")
        return
    print(f"  {label}: downloading ...")
    dest.parent.mkdir(parents=True, exist_ok=True)
    urllib.request.urlretrieve(url, dest)
    print(f"  {label}: saved {dest.stat().st_size / 1024:.0f} KB -> {dest}")


def main() -> None:
    print("Hand gesture dataset")
    _get(KEYPOINT_URL, config.KEYPOINT_CSV, "keypoint.csv")
    _get(LABEL_URL, config.LABELS_CSV, "gesture_labels.csv")

    import pandas as pd
    df = pd.read_csv(config.KEYPOINT_CSV, header=None)
    print(f"\n{df.shape[0]} samples x {df.shape[1] - 1} features")
    print("Classes:", config.load_labels())
    print("\nNext:  python -m src.train")


if __name__ == "__main__":
    main()
