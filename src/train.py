"""Train and compare gesture classifiers on MediaPipe hand landmarks.

Four candidates are cross-validated and the strongest one is saved for the
live demos. A Keras MLP is trained alongside them so the project shows both a
classical-ML and a deep-learning implementation of the same task.

    python -m src.train
"""
from __future__ import annotations

import json
import time

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from . import config
from .dataset import class_distribution, load_dataset, split


def build_candidates() -> dict[str, Pipeline]:
    """Each candidate is a full pipeline so scaling is never leaked across folds."""
    rs = config.RANDOM_STATE
    return {
        "logistic_regression": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=2000, C=10.0, random_state=rs)),
        ]),
        "random_forest": Pipeline([
            ("clf", RandomForestClassifier(
                n_estimators=400, min_samples_leaf=1, n_jobs=-1, random_state=rs)),
        ]),
        "svm_rbf": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", SVC(C=10.0, gamma="scale", probability=True, random_state=rs)),
        ]),
        "mlp": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", MLPClassifier(
                hidden_layer_sizes=(128, 64), alpha=1e-3, max_iter=600,
                early_stopping=True, n_iter_no_change=25, random_state=rs)),
        ]),
    }


def train_keras_mlp(X_train, y_train, X_test, y_test, num_classes: int):
    """A small dense network — the deep-learning counterpart to the sklearn models."""
    try:
        import tensorflow as tf
    except Exception as exc:
        # TensorFlow and mediapipe disagree on the protobuf version in some
        # environments; the sklearn models above are unaffected, and the
        # deep-learning track lives in notebooks/ which runs on Kaggle.
        print(f"  ! skipping the Keras model - TensorFlow unavailable "
              f"({exc.__class__.__name__}: {exc})")
        return None

    tf.random.set_seed(config.RANDOM_STATE)
    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(config.NUM_FEATURES,)),
        tf.keras.layers.Dense(128, activation="relu"),
        tf.keras.layers.Dropout(0.3),
        tf.keras.layers.Dense(64, activation="relu"),
        tf.keras.layers.Dropout(0.2),
        tf.keras.layers.Dense(num_classes, activation="softmax"),
    ])
    model.compile(
        optimizer=tf.keras.optimizers.Adam(1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            patience=20, restore_best_weights=True, monitor="val_accuracy"),
        tf.keras.callbacks.ReduceLROnPlateau(patience=8, factor=0.5, min_lr=1e-5),
    ]
    model.fit(
        X_train, y_train,
        validation_data=(X_test, y_test),
        epochs=200, batch_size=64, callbacks=callbacks, verbose=0,
    )
    loss, acc = model.evaluate(X_test, y_test, verbose=0)
    model.save(config.KERAS_MODEL_PATH)
    print(f"  keras_mlp            test accuracy {acc:.4f}")
    return float(acc)


def main() -> None:
    labels = config.load_labels()
    X, y = load_dataset()
    two_handed = X[:, 84] > 0.5
    print(f"Dataset: {X.shape[0]} samples x {X.shape[1]} features, "
          f"{len(np.unique(y))} gestures "
          f"({two_handed.sum()} two-handed, {two_handed.mean():.1%})\n")

    dist = class_distribution(y, labels)
    try:
        from .dataset import load_origins
        origins = load_origins()
        dist["source"] = [origins[y == i][0] for i in dist["id"]]
    except Exception:
        pass
    print(dist.to_string(index=False), "\n")

    X_train, X_test, y_train, y_test = split(X, y)
    print(f"Train {X_train.shape[0]} / Test {X_test.shape[0]}\n")

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=config.RANDOM_STATE)
    results, best_name, best_score, best_model = {}, None, -1.0, None

    print("Cross-validating candidates (5-fold, accuracy):")
    for name, pipe in build_candidates().items():
        t0 = time.perf_counter()
        scores = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="accuracy", n_jobs=-1)
        pipe.fit(X_train, y_train)
        y_pred = pipe.predict(X_test)
        test_acc = accuracy_score(y_test, y_pred)
        test_f1 = f1_score(y_test, y_pred, average="macro")
        elapsed = time.perf_counter() - t0

        results[name] = {
            "cv_accuracy_mean": float(scores.mean()),
            "cv_accuracy_std": float(scores.std()),
            "test_accuracy": float(test_acc),
            "test_macro_f1": float(test_f1),
            "train_seconds": round(elapsed, 2),
        }
        print(f"  {name:<20} cv {scores.mean():.4f} +/- {scores.std():.4f}   "
              f"test {test_acc:.4f}   macro-F1 {test_f1:.4f}   ({elapsed:.1f}s)")

        if scores.mean() > best_score:
            best_name, best_score, best_model = name, scores.mean(), pipe

    print(f"\nBest model: {best_name} (cv accuracy {best_score:.4f})")
    keras_acc = train_keras_mlp(X_train, y_train, X_test, y_test, len(np.unique(y)))

    y_pred = best_model.predict(X_test)
    print("\nClassification report for the saved model:\n")
    print(classification_report(y_test, y_pred, target_names=labels, digits=4))

    joblib.dump({"model": best_model, "labels": labels, "name": best_name},
                config.MODEL_PATH)
    print(f"Saved -> {config.MODEL_PATH.relative_to(config.ROOT)}")

    payload = {
        "dataset": {"samples": int(X.shape[0]), "features": int(X.shape[1]),
                    "classes": labels},
        "best_model": best_name,
        "candidates": results,
        "keras_mlp_test_accuracy": keras_acc,
        "final_test_accuracy": float(accuracy_score(y_test, y_pred)),
        "final_test_macro_f1": float(f1_score(y_test, y_pred, average="macro")),
        "classification_report": classification_report(
            y_test, y_pred, target_names=labels, output_dict=True),
    }
    config.METRICS_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Saved -> {config.METRICS_PATH.relative_to(config.ROOT)}")


if __name__ == "__main__":
    main()
