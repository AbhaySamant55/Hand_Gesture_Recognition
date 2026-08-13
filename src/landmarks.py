"""MediaPipe hand-landmark extraction and the feature normalisation used by the model.

The normalisation has to be identical at training time and at inference time,
otherwise the live webcam predictions will not match the offline accuracy.
It is deliberately kept in one place for that reason:

  1. take the 21 (x, y) landmarks in pixel coordinates
  2. translate them so the wrist (landmark 0) sits at the origin  -> position invariant
  3. flatten to 42 numbers and divide by the largest absolute value -> scale invariant
"""
from __future__ import annotations

import numpy as np

try:  # mediapipe is only needed for live/camera use, not for training on the CSV
    import mediapipe as mp
except ImportError:  # pragma: no cover
    mp = None

from . import config


def normalize_landmarks(points: np.ndarray) -> np.ndarray:
    """Turn raw (21, 2) landmark pixel coordinates into a 42-dim feature vector."""
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    pts = pts - pts[0]                      # wrist-relative
    flat = pts.flatten()
    max_abs = np.abs(flat).max()
    if max_abs > 0:
        flat = flat / max_abs               # scale-normalised to [-1, 1]
    return flat


def _palm_length(points: np.ndarray) -> float:
    """Wrist to middle-finger MCP — the natural size unit for a hand."""
    d = float(np.linalg.norm(points[9] - points[0]))
    return d if d > 1e-9 else 1.0


def build_features(hands) -> np.ndarray:
    """Combine one or two hands into the model's 88-dim input vector.

    Two-handed signs need more than the two hands side by side: `Prayer` and
    `Cross` use almost the same finger poses and are told apart entirely by
    where the hands sit relative to each other. So the layout is

        [ 0:42]  hand A, wrist-centred and scale-normalised
        [42:84]  hand B, same treatment (all zeros when only one hand)
        [   84]  1.0 if a second hand is present
        [85:87]  B's wrist minus A's wrist, in units of A's palm length
        [   87]  B's palm length over A's

    Hands are ordered by wrist x, so "A" is always the left one on screen and
    the encoding does not depend on MediaPipe's left/right classification,
    which flips whenever the preview is mirrored.
    """
    feats = np.zeros(88, dtype=np.float64)
    hands = [np.asarray(h, dtype=np.float64).reshape(21, 2)
             for h in (hands or []) if h is not None]
    if not hands:
        return feats

    hands = sorted(hands, key=lambda h: h[0][0])[:2]

    feats[0:42] = normalize_landmarks(hands[0])
    if len(hands) == 1:
        return feats

    feats[42:84] = normalize_landmarks(hands[1])
    feats[84] = 1.0

    palm_a = _palm_length(hands[0])
    feats[85:87] = (hands[1][0] - hands[0][0]) / palm_a
    feats[87] = _palm_length(hands[1]) / palm_a
    return feats


def landmarks_to_array(hand_landmarks, image_width: int, image_height: int) -> np.ndarray:
    """Convert a MediaPipe NormalizedLandmarkList to (21, 2) pixel coordinates."""
    return np.array(
        [
            [
                min(int(lm.x * image_width), image_width - 1),
                min(int(lm.y * image_height), image_height - 1),
            ]
            for lm in hand_landmarks.landmark
        ],
        dtype=np.float64,
    )


class HandLandmarker:
    """Thin, reusable wrapper around MediaPipe Hands.

    Usage:
        with HandLandmarker() as hl:
            result = hl.process(bgr_frame)
    """

    def __init__(
        self,
        max_num_hands: int = config.MAX_NUM_HANDS,
        min_detection_confidence: float = config.MIN_DETECTION_CONFIDENCE,
        min_tracking_confidence: float = config.MIN_TRACKING_CONFIDENCE,
        static_image_mode: bool = False,
    ):
        if mp is None:
            raise ImportError(
                "mediapipe is not installed. Run: pip install mediapipe"
            )
        self._mp_hands = mp.solutions.hands
        self._drawing = mp.solutions.drawing_utils
        self._styles = mp.solutions.drawing_styles
        self.hands = self._mp_hands.Hands(
            static_image_mode=static_image_mode,
            max_num_hands=max_num_hands,
            min_detection_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence,
        )

    def process(self, bgr_image: np.ndarray):
        """Return (features, hand_points, raw_result) for every hand detected.

        features    88-dim vector ready for the classifier, or None if no hand
        hand_points list of (21,2) pixel-coordinate arrays, ordered left to right
        """
        import cv2

        rgb = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2RGB)
        rgb.flags.writeable = False
        result = self.hands.process(rgb)

        if not result.multi_hand_landmarks:
            return None, None, result

        h, w = bgr_image.shape[:2]
        points = [landmarks_to_array(hand, w, h)
                  for hand in result.multi_hand_landmarks]
        points = sorted(points, key=lambda p: p[0][0])[:2]
        return build_features(points), points, result

    def draw(self, bgr_image: np.ndarray, result) -> np.ndarray:
        """Draw the hand skeleton onto a copy of the frame."""
        annotated = bgr_image.copy()
        if result and result.multi_hand_landmarks:
            for hand_landmarks in result.multi_hand_landmarks:
                self._drawing.draw_landmarks(
                    annotated,
                    hand_landmarks,
                    self._mp_hands.HAND_CONNECTIONS,
                    self._styles.get_default_hand_landmarks_style(),
                    self._styles.get_default_hand_connections_style(),
                )
        return annotated

    def close(self):
        self.hands.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
