"""Assemble the 16-class training set: real recordings plus synthesised signs.

    python -m src.build_dataset

Classes marked "recorded" in `gestures.py` use the 4,787 real captures shipped
in `data/raw/keypoint.csv`. The other 12 are assembled from real finger poses
by `synth.py`. Anything you record yourself with `src/collect_data.py` is
picked up here too and *replaces* the synthetic version of that class, so the
dataset improves as you record.

Output: `data/gesture_dataset.npz` with X (n, 88), y (n,), and a per-sample
origin tag so the training report can say how each class was sourced.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config
from .gestures import GESTURES, GESTURE_NAMES, RECORDED
from .handframe import matches_orientation
from .landmarks import build_features
from .synth import PoseLibrary, synthesize_hand, synthesize_two_handed


def load_real_hands() -> tuple[np.ndarray, np.ndarray]:
    """(n,21,2) landmark sets and their original labels from keypoint.csv."""
    df = pd.read_csv(config.KEYPOINT_CSV, header=None)
    y = df.iloc[:, 0].to_numpy(int)
    pts = df.iloc[:, 1:].to_numpy(float).reshape(-1, 21, 2)
    return pts, y


def load_recorded_extras() -> dict[str, np.ndarray]:
    """Any classes the user recorded themselves, keyed by gesture name.

    `collect_data.py` writes one CSV per gesture: rows of 21*2 (one hand) or
    21*2*2 (two hands) raw landmark coordinates.
    """
    out: dict[str, np.ndarray] = {}
    rec_dir = config.RAW_DIR / "recorded"
    if not rec_dir.exists():
        return out
    for path in sorted(rec_dir.glob("*.csv")):
        name = path.stem.replace("_", " ")
        if name not in GESTURES:
            print(f"  ! {path.name}: '{name}' is not a known gesture, skipping")
            continue
        arr = np.loadtxt(path, delimiter=",", ndmin=2)
        if arr.size:
            out[name] = arr
    return out


def main() -> None:
    print("Building the 16-class gesture dataset\n")

    real_pts, real_y = load_real_hands()
    print(f"Real recordings: {len(real_y)} hands from keypoint.csv")

    lib = PoseLibrary.from_landmarks(real_pts)
    print("\nPose library harvested from all real recordings:")
    print(lib.summary())
    missing = lib.missing()
    if missing:
        raise SystemExit(f"cannot synthesise, missing poses: {missing}")

    user_recorded = load_recorded_extras()
    if user_recorded:
        print(f"\nYour own recordings found for: {sorted(user_recorded)}")

    rng = np.random.default_rng(config.RANDOM_STATE)
    X_parts, y_parts, origin_parts = [], [], []
    report = []

    for label, name in enumerate(GESTURE_NAMES):
        gesture = GESTURES[name]

        # 1. a class you recorded yourself always wins
        if name in user_recorded:
            arr = user_recorded[name]
            feats = []
            for row in arr:
                hands = [row[i:i + 42].reshape(21, 2)
                         for i in range(0, len(row), 42)]
                feats.append(build_features(hands))
            Xc = np.stack(feats)
            origin = "recorded (yours)"

        # 2. otherwise, the shipped real captures if this class has them
        elif name in RECORDED:
            mask = real_y == RECORDED[name]
            selected = real_pts[mask]

            # some classes share a finger configuration and are separated by
            # orientation instead — see the note on "Fist" in gestures.py
            rule = gesture.get("real_filter")
            if rule:
                keep = np.array([
                    matches_orientation(p, rule["rule"], rule["finger"],
                                        rule["tol"])
                    for p in selected])
                print(f"  {name}: orientation filter kept "
                      f"{keep.sum()}/{len(selected)} recorded samples")
                selected = selected[keep]

            Xc = np.stack([build_features([p]) for p in selected])
            origin = "recorded"

            # top up a thin class so it is not swamped by the others
            need = gesture.get("min_samples", 0) - len(Xc)
            if need > 0:
                extra = np.stack([
                    build_features([synthesize_hand(
                        lib, gesture["spec"], rng,
                        orient=gesture.get("orient", "any"),
                        orient_jitter_deg=gesture.get("orient_jitter", 25.0))])
                    for _ in range(need)])
                print(f"  {name}: only {len(Xc)} recorded, adding {need} synthesised")
                Xc = np.concatenate([Xc, extra])
                origin = "recorded + synthesised"

        # 3. otherwise, assemble it from real finger poses
        else:
            n = config.SAMPLES_PER_SYNTHETIC_CLASS
            feats = []
            if gesture["hands_required"] == 2:
                for _ in range(n):
                    hands = synthesize_two_handed(lib, gesture, rng)
                    feats.append(build_features(hands))
            else:
                for _ in range(n):
                    hand = synthesize_hand(
                        lib, gesture["spec"], rng,
                        orient=gesture.get("orient", "any"),
                        orient_jitter_deg=gesture.get("orient_jitter", 25.0))
                    feats.append(build_features([hand]))
            Xc = np.stack(feats)
            origin = "synthesised"

        X_parts.append(Xc)
        y_parts.append(np.full(len(Xc), label))
        origin_parts.append(np.full(len(Xc), origin))
        report.append({"id": label, "gesture": name,
                       "hands": gesture["hands_required"],
                       "samples": len(Xc), "source": origin})

    X = np.concatenate(X_parts).astype(np.float32)
    y = np.concatenate(y_parts).astype(np.int64)
    origins = np.concatenate(origin_parts)

    print(f"\n{pd.DataFrame(report).to_string(index=False)}")
    print(f"\nDataset: {X.shape[0]} samples x {X.shape[1]} features, "
          f"{len(GESTURE_NAMES)} classes")

    two_handed = X[:, 84] > 0.5
    print(f"  two-handed samples: {two_handed.sum()} "
          f"({two_handed.mean():.1%})")

    config.DATASET_NPZ.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(config.DATASET_NPZ, X=X, y=y, origins=origins,
                        labels=np.array(GESTURE_NAMES))
    size = config.DATASET_NPZ.stat().st_size / 1e6
    print(f"\nSaved -> {config.DATASET_NPZ.relative_to(config.ROOT)} ({size:.1f} MB)")
    print("Next:  python -m src.train")


if __name__ == "__main__":
    main()
