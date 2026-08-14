"""Import real MediaPipe landmarks extracted from HaGRID on Kaggle.

    python -m src.use_real_landmarks
    python -m src.use_real_landmarks --csv path/to/gesture_landmarks.csv

Produced by `notebooks/kaggle_real_landmarks_hagrid.ipynb`, which runs MediaPipe
over a real gesture image dataset. Every class present in that CSV **replaces**
its synthetic version, because grafted finger poses were the cause of the live
misreads: Thumbs Up, Call Me and Fist were all synthetic and all confusable.

Classes the CSV does not cover — the five two-handed signs, and Gun — keep
whatever they had. Record those yourself with:

    python -m src.collect_data --gesture Prayer
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from . import config
from .build_dataset import load_real_hands, load_recorded_extras
from .gestures import GESTURE_NAMES, GESTURES, RECORDED
from .landmarks import build_features
from .synth import PoseLibrary, synthesize_hand, synthesize_two_handed

DEFAULT_CSV = config.RAW_DIR / "gesture_landmarks.csv"


def load_real_landmark_csv(path):
    """(features, gesture names) from the notebook's CSV."""
    df = pd.read_csv(path)
    if "gesture" not in df.columns:
        raise SystemExit(f"{path} has no 'gesture' column — is this the file "
                         f"produced by kaggle_real_landmarks_hagrid.ipynb?")
    meta = [c for c in ("gesture", "hagrid_class") if c in df.columns]
    X = df.drop(columns=meta).to_numpy(dtype=np.float32)
    if X.shape[1] != config.NUM_FEATURES:
        raise SystemExit(f"expected {config.NUM_FEATURES} feature columns, "
                         f"found {X.shape[1]}")
    return X, df["gesture"].to_numpy()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--csv", default=str(DEFAULT_CSV))
    args = ap.parse_args()

    from pathlib import Path
    path = Path(args.csv)
    if not path.is_absolute() and not path.exists():
        path = config.RAW_DIR / path.name       # allow a bare filename
    if not path.exists():
        raise SystemExit(
            f"{path} not found.\n"
            f"Run notebooks/kaggle_real_landmarks_hagrid.ipynb on Kaggle and put "
            f"gesture_landmarks.csv in data/raw/.")

    X_real, names_real = load_real_landmark_csv(path)
    covered = sorted(set(names_real))
    print(f"Imported {len(X_real)} real landmark samples covering "
          f"{len(covered)} gestures:")
    for n, c in pd.Series(names_real).value_counts().sort_index().items():
        known = "" if n in GESTURES else "   (not in gestures.py — ignored)"
        print(f"   {n:<14} {c:>6}{known}")

    unknown = [n for n in covered if n not in GESTURES]
    if unknown:
        print(f"\n! ignoring unknown gestures: {unknown}")

    # ---------------------------------------------------- rebuild the dataset
    legacy_pts, legacy_y = load_real_hands()
    lib = PoseLibrary.from_landmarks(legacy_pts)
    user_recorded = load_recorded_extras()
    rng = np.random.default_rng(config.RANDOM_STATE)

    X_parts, y_parts, origin_parts, report = [], [], [], []
    for label, name in enumerate(GESTURE_NAMES):
        gesture = GESTURES[name]

        if name in user_recorded:                       # your own recordings win
            arr = user_recorded[name]
            Xc = np.stack([build_features(
                [row[i:i + 42].reshape(21, 2) for i in range(0, len(row), 42)])
                for row in arr])
            origin = "recorded (yours)"

        elif name in covered:                           # real HaGRID landmarks
            Xc = X_real[names_real == name]
            origin = "real (HaGRID)"

        elif name in RECORDED:                          # shipped recordings
            Xc = np.stack([build_features([p])
                           for p in legacy_pts[legacy_y == RECORDED[name]]])
            origin = "recorded"

        else:                                           # still synthesised
            n = config.SAMPLES_PER_SYNTHETIC_CLASS
            if gesture["hands_required"] == 2:
                Xc = np.stack([build_features(synthesize_two_handed(lib, gesture, rng))
                               for _ in range(n)])
            else:
                Xc = np.stack([build_features([synthesize_hand(
                    lib, gesture["spec"], rng,
                    orient=gesture.get("orient", "any"),
                    orient_jitter_deg=gesture.get("orient_jitter", 25.0))])
                    for _ in range(n)])
            origin = "synthesised"

        X_parts.append(Xc.astype(np.float32))
        y_parts.append(np.full(len(Xc), label))
        origin_parts.append(np.full(len(Xc), origin))
        report.append({"id": label, "gesture": name,
                       "hands": gesture["hands_required"],
                       "samples": len(Xc), "source": origin})

    X = np.concatenate(X_parts)
    y = np.concatenate(y_parts).astype(np.int64)
    origins = np.concatenate(origin_parts)

    print(f"\n{pd.DataFrame(report).to_string(index=False)}")
    real_share = np.mean([o != "synthesised" for o in origins])
    print(f"\nDataset: {len(X)} samples x {X.shape[1]} features, "
          f"{len(GESTURE_NAMES)} classes")
    print(f"  from real hands: {real_share:.1%} "
          f"(was {sum(1 for r in report if r['source'] == 'recorded') and ''}"
          f"much lower before this import)")

    np.savez_compressed(config.DATASET_NPZ, X=X, y=y, origins=origins,
                        labels=np.array(GESTURE_NAMES))
    print(f"\nSaved -> {config.DATASET_NPZ.relative_to(config.ROOT)} "
          f"({config.DATASET_NPZ.stat().st_size / 1e6:.1f} MB)")
    print("Next:  python -m src.train")


if __name__ == "__main__":
    main()
