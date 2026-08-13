"""Evaluate the saved gesture model and write a confusion-matrix figure.

    python -m src.evaluate
"""
from __future__ import annotations

import json

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score,
                             classification_report, confusion_matrix, f1_score)

from . import config
from .dataset import load_dataset, split


def main() -> None:
    if not config.MODEL_PATH.exists():
        raise SystemExit("No model found. Run `python -m src.train` first.")

    bundle = joblib.load(config.MODEL_PATH)
    model, labels = bundle["model"], bundle["labels"]

    X, y = load_dataset()
    _, X_test, _, y_test = split(X, y)
    y_pred = model.predict(X_test)

    acc = accuracy_score(y_test, y_pred)
    macro_f1 = f1_score(y_test, y_pred, average="macro")
    print(f"Model: {bundle['name']}")
    print(f"Test accuracy : {acc:.4f}")
    print(f"Macro F1      : {macro_f1:.4f}\n")
    print(classification_report(y_test, y_pred, target_names=labels, digits=4))

    cm = confusion_matrix(y_test, y_pred)
    fig, axes = plt.subplots(1, 2, figsize=(20, 8.5))

    ConfusionMatrixDisplay(cm, display_labels=labels).plot(
        ax=axes[0], cmap="Greens", colorbar=False, values_format="d")
    axes[0].set_title("Confusion matrix (counts)")
    axes[0].tick_params(axis="x", rotation=55)
    for lbl in axes[0].get_xticklabels():
        lbl.set_ha("right")

    cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)
    # 16x16 percentages are unreadable, so annotate only the meaningful cells
    annot = np.where(cm_norm >= 0.01,
                     np.vectorize(lambda v: f"{v:.0%}")(cm_norm), "")
    sns.heatmap(cm_norm, annot=annot, fmt="", cmap="Greens", cbar=False,
                xticklabels=labels, yticklabels=labels, ax=axes[1],
                vmin=0, vmax=1, annot_kws={"fontsize": 7})
    axes[1].set_title("Confusion matrix (row-normalised, cells >= 1%)")
    axes[1].set_xlabel("Predicted")
    axes[1].set_ylabel("True")
    axes[1].tick_params(axis="x", rotation=55)
    for lbl in axes[1].get_xticklabels():
        lbl.set_ha("right")

    fig.suptitle(
        f"Hand Gesture Recognition — {bundle['name']} — accuracy {acc:.2%}",
        fontsize=13, weight="bold")
    fig.tight_layout()
    fig.savefig(config.CONFUSION_PATH, dpi=150)
    print(f"\nSaved -> {config.CONFUSION_PATH.relative_to(config.ROOT)}")

    # per-class recall, coloured by how each class was sourced
    from .gestures import GESTURES
    fig2, ax = plt.subplots(figsize=(11, 4.6))
    per_class = cm.diagonal() / cm.sum(axis=1)
    colors = ["#2CC985" if GESTURES[l]["source"].startswith("recorded")
              else "#4A9EDA" for l in labels]
    bars = ax.bar(labels, per_class, color=colors)
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("Recall")
    ax.set_title("Per-gesture recall on the held-out test set")
    ax.tick_params(axis="x", rotation=45)
    for lbl in ax.get_xticklabels():
        lbl.set_ha("right")
    for b, v in zip(bars, per_class):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.012, f"{v:.0%}",
                ha="center", fontsize=8)
    handles = [plt.Rectangle((0, 0), 1, 1, color="#2CC985"),
               plt.Rectangle((0, 0), 1, 1, color="#4A9EDA")]
    ax.legend(handles, ["recorded data", "synthesised"], fontsize=9,
              loc="lower right")
    fig2.tight_layout()
    out2 = config.REPORTS_DIR / "per_class_recall.png"
    fig2.savefig(out2, dpi=150)
    print(f"Saved -> {out2.relative_to(config.ROOT)}")

    (config.REPORTS_DIR / "evaluation.json").write_text(json.dumps({
        "model": bundle["name"],
        "test_accuracy": float(acc),
        "test_macro_f1": float(macro_f1),
        "confusion_matrix": cm.tolist(),
        "labels": labels,
        "per_class_recall": {l: float(v) for l, v in zip(labels, per_class)},
    }, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
