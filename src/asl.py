"""Live ASL letter recognition — MediaPipe finds the hand, a CNN reads the letter.

The landmark classifier in `train.py` recognises 16 whole-hand *gestures*. This
is the other track: the Sign Language MNIST CNN trained in
`notebooks/kaggle_sign_language_cnn.ipynb`, which reads 24 static ASL letters
straight from pixels (J and Z are excluded — they need motion).

### Why ONNX rather than the .keras file

The CNN is a Keras model, but TensorFlow requires `protobuf >= 5.28` while
mediapipe pins `protobuf < 5`, so they cannot share an environment — and this
feature needs *both* (mediapipe to locate the hand, the CNN to read it).

The model is therefore converted once to ONNX and run with `onnxruntime`, which
has no such conflict. The conversion drops the training-time augmentation layer
first: `tf2onnx` otherwise traces its random-rotation ops into the graph, which
makes the model non-deterministic and fails to load at all (onnxruntime has no
kernel for `StatelessRandomUniformV2`). The exported graph was checked against
the original Keras outputs — max absolute difference 3e-07 — and runs in about
0.6 ms per frame.

To regenerate it, see `scripts/export_asl_onnx.py`.
"""
from __future__ import annotations

import json

import numpy as np

from . import config

# Sign Language MNIST covers 24 letters; J and Z require motion and are absent.
DEFAULT_LETTERS = "ABCDEFGHIKLMNOPQRSTUVWXY"


def landmark_model_path():
    return config.MODELS_DIR / "asl_landmark_classifier.joblib"


def onnx_path():
    return config.MODELS_DIR / "sign_language_cnn.onnx"


def metrics_path():
    return config.REPORTS_DIR / "sign_language_metrics.json"


def is_available() -> bool:
    return landmark_model_path().exists() or onnx_path().exists()


class ASLLandmarkRecognizer:
    """Reads ASL letters from hand joints rather than pixels.

    Preferred over the CNN whenever it is available. The CNN sees a 28x28
    greyscale patch, so it inevitably keys on lighting and background — feed it
    a flat bright crop and it answers "H" at 98% confidence. Joint positions
    carry none of that, which is why the 16-gesture classifier built on the same
    representation works on a live camera and the CNN does not.

    Trained by `notebooks/kaggle_asl_landmarks.ipynb`.
    """

    def __init__(self, bundle: dict):
        self.model = bundle["model"]
        self.letters = bundle["labels"]
        self.test_accuracy = (bundle.get("cross_dataset_accuracy")
                              or bundle.get("same_source_accuracy"))
        self.cross_dataset = bundle.get("cross_dataset_accuracy") is not None
        self.kind = "landmarks"

    @classmethod
    def load(cls) -> "ASLLandmarkRecognizer":
        import joblib
        return cls(joblib.load(landmark_model_path()))

    def predict(self, bgr_frame, points):
        """Same signature as the CNN recogniser; the frame is unused."""
        from .landmarks import build_features

        hands = points if isinstance(points, (list, tuple)) else [points]
        if not len(hands):
            return None
        x = build_features([hands[0]]).reshape(1, -1).astype(np.float32)
        probs = (self.model.predict_proba(x)[0]
                 if hasattr(self.model, "predict_proba")
                 else np.eye(len(self.letters))[int(self.model.predict(x)[0])])
        k = int(np.argmax(probs))
        return self.letters[k], float(probs[k]), probs, None


def load_best():
    """The landmark model if it exists, otherwise the ONNX CNN."""
    if landmark_model_path().exists():
        return ASLLandmarkRecognizer.load()
    return ASLRecognizer.load()


class ASLRecognizer:
    """Crops the hand out of a frame and classifies it as an ASL letter."""

    def __init__(self, session, letters, test_accuracy=None):
        self.session = session
        self.letters = letters
        self.test_accuracy = test_accuracy
        self._input = session.get_inputs()[0].name

    @classmethod
    def load(cls) -> "ASLRecognizer":
        if not is_available():
            raise FileNotFoundError(
                f"{onnx_path()} not found. Train the CNN with "
                f"notebooks/kaggle_sign_language_cnn.ipynb, put "
                f"sign_language_cnn.keras in models/, then run "
                f"python scripts/export_asl_onnx.py"
            )
        try:
            import onnxruntime as ort
        except ImportError as exc:
            raise ImportError(
                "onnxruntime is required for ASL letters. pip install onnxruntime"
            ) from exc

        letters, acc = list(DEFAULT_LETTERS), None
        if metrics_path().exists():
            try:
                m = json.loads(metrics_path().read_text(encoding="utf-8"))
                letters = m.get("letters", letters)
                acc = m.get("test_accuracy")
            except json.JSONDecodeError:
                pass

        session = ort.InferenceSession(
            str(onnx_path()), providers=["CPUExecutionProvider"])
        return cls(session, letters, acc)

    # ------------------------------------------------------------- cropping
    # A crop with almost no variation in it is background, not a hand. The CNN
    # maps flat bright input to "H" with 97% confidence, which is exactly the
    # failure mode this guard prevents.
    MIN_STD = 12.0

    @staticmethod
    def crop_hand(bgr_frame: np.ndarray, points: np.ndarray,
                  margin: float = 0.15,
                  stretch_contrast: bool = True) -> np.ndarray | None:
        """Square, grayscale 28x28 crop around the hand, matching the dataset.

        Sign Language MNIST images are tight, high-contrast crops in which the
        hand fills the frame. A raw webcam crop is neither, so two corrections
        are applied: a small margin (0.15, not 0.35) so the hand dominates, and
        a per-crop contrast stretch to span the full 0-255 range the way the
        dataset images do.
        """
        import cv2

        h, w = bgr_frame.shape[:2]
        xs, ys = points[:, 0], points[:, 1]
        x0, x1 = float(xs.min()), float(xs.max())
        y0, y1 = float(ys.min()), float(ys.max())

        side = max(x1 - x0, y1 - y0) * (1.0 + margin)
        if side < 8:
            return None
        cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0

        left = int(round(cx - side / 2))
        top = int(round(cy - side / 2))
        right, bottom = left + int(round(side)), top + int(round(side))

        # pad rather than clamp, so a hand at the frame edge is not distorted
        pad_l, pad_t = max(0, -left), max(0, -top)
        pad_r, pad_b = max(0, right - w), max(0, bottom - h)
        crop = bgr_frame[max(0, top):min(h, bottom), max(0, left):min(w, right)]
        if crop.size == 0:
            return None
        if any((pad_l, pad_t, pad_r, pad_b)):
            crop = cv2.copyMakeBorder(crop, pad_t, pad_b, pad_l, pad_r,
                                      cv2.BORDER_REPLICATE)

        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        small = cv2.resize(gray, (28, 28), interpolation=cv2.INTER_AREA)

        if stretch_contrast:
            lo, hi = float(small.min()), float(small.max())
            if hi - lo > 1e-6:
                small = ((small.astype(np.float32) - lo) * (255.0 / (hi - lo)))
                small = small.astype(np.uint8)
        return small

    # ------------------------------------------------------------- predict
    def predict_patch(self, patch28: np.ndarray) -> np.ndarray:
        x = patch28.astype(np.float32).reshape(1, 28, 28, 1) / 255.0
        return self.session.run(None, {self._input: x})[0][0]

    def predict(self, bgr_frame: np.ndarray, points: np.ndarray):
        """Return (letter, confidence, probabilities, patch) or None.

        Returns None when the crop carries too little structure to be a hand —
        without that check the network answers "H" at 97% confidence for any
        flat bright patch, which is what a washed-out webcam crop looks like.
        """
        patch = self.crop_hand(bgr_frame, points)
        if patch is None or float(patch.std()) < self.MIN_STD:
            return None
        probs = self.predict_patch(patch)
        k = int(np.argmax(probs))
        return self.letters[k], float(probs[k]), probs, patch
