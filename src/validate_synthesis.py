"""Does pose-grafted synthetic data actually transfer to real hands?

The 12 gestures added in `gestures.py` have no recorded data — they are
assembled from real finger poses by `synth.py`. That is only worth doing if
models trained on assembled hands work on real ones, so this script measures it
on the four gestures where real labels exist.

    python -m src.validate_synthesis

Protocol:
  1. split the real 4,787 recordings into train / test
  2. build the pose library from the **train** half only
  3. synthesise Open / Close / Pointer / OK purely from that library
  4. train a classifier on the synthetic hands alone
  5. score it against the **real, held-out** hands

Step 2 matters: harvesting finger poses from the same recordings used for
testing would leak, and the number would be meaningless.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from . import config
from .landmarks import normalize_landmarks
from .synth import PoseLibrary, synthesize_class

# The four recorded gestures, described the same way the new ones are.
KNOWN_SPECS = {
    "Open": dict(thumb="extended", index="extended", middle="extended",
                 ring="extended", pinky="extended"),
    "Close": dict(thumb="extended", index="curled", middle="curled",
                  ring="curled", pinky="curled"),
    "Pointer": dict(thumb="curled", index="extended", middle="curled",
                    ring="curled", pinky="curled"),
    "OK": dict(thumb="extended", index="curled", middle="extended",
               ring="extended", pinky="extended"),
}
N_PER_CLASS = 1200


def main() -> None:
    df = pd.read_csv(config.KEYPOINT_CSV, header=None)
    y = df.iloc[:, 0].to_numpy(int)
    X = df.iloc[:, 1:].to_numpy(float)
    pts = X.reshape(-1, 21, 2)
    names = list(KNOWN_SPECS)

    idx_train, idx_test = train_test_split(
        np.arange(len(y)), test_size=0.3,
        random_state=config.RANDOM_STATE, stratify=y)
    print(f"Real recordings: {len(y)}  ->  library {len(idx_train)} / "
          f"held-out test {len(idx_test)}\n")

    lib = PoseLibrary.from_landmarks(pts[idx_train])
    print("Pose library harvested from the training half:")
    print(lib.summary())
    missing = lib.missing()
    print(f"  missing combinations: {missing if missing else 'none'}\n")

    rng = np.random.default_rng(config.RANDOM_STATE)
    Xs, ys = [], []
    for label, name in enumerate(names):
        hands = synthesize_class(lib, KNOWN_SPECS[name], N_PER_CLASS, rng)
        Xs.append(np.stack([normalize_landmarks(h) for h in hands]))
        ys.append(np.full(N_PER_CLASS, label))
    X_synth = np.concatenate(Xs)
    y_synth = np.concatenate(ys)
    print(f"Synthesised {len(X_synth)} hands "
          f"({N_PER_CLASS} per class), never using the held-out recordings.\n")

    model = Pipeline([("scaler", StandardScaler()),
                      ("clf", SVC(C=10.0, gamma="scale",
                                  random_state=config.RANDOM_STATE))])
    model.fit(X_synth, y_synth)

    X_real_test, y_real_test = X[idx_test], y[idx_test]
    pred = model.predict(X_real_test)
    acc = accuracy_score(y_real_test, pred)

    print("=" * 62)
    print("TRAINED ON SYNTHETIC ONLY  ->  TESTED ON REAL HELD-OUT HANDS")
    print("=" * 62)
    print(f"accuracy: {acc:.4f}   (chance = {1 / len(names):.2f})\n")
    print(classification_report(y_real_test, pred, target_names=names, digits=4))

    # reference point: the same model trained on real data
    ref = Pipeline([("scaler", StandardScaler()),
                    ("clf", SVC(C=10.0, gamma="scale",
                                random_state=config.RANDOM_STATE))])
    ref.fit(X[idx_train], y[idx_train])
    ref_acc = accuracy_score(y_real_test, ref.predict(X_real_test))
    print(f"Same model trained on REAL data instead: {ref_acc:.4f}")
    print(f"Synthetic retains {acc / ref_acc:.1%} of real-data performance.")
    return acc, ref_acc


if __name__ == "__main__":
    main()
