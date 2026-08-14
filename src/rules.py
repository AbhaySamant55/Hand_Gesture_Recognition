"""Geometric gesture recognition — measure the hand, then match it to a definition.

The learned classifier in `train.py` reaches 96% on its own test set, but 10 of
its 16 classes were trained on *synthesised* samples, and the synthetic
distribution does not match a real webcam closely enough for fine distinctions.
Thumbs Up and Call Me differ by one finger — the little finger — and the model
confused them live even though that finger is measurable at ~96% accuracy.

So this module does not learn the distinction; it measures it.

    landmarks -> per-finger extended/curled scores + hand orientation
              -> score every gesture definition -> ranked list

Nothing here is trained, so nothing can be distorted by synthetic data. Every
threshold below was calibrated against the 4,787 real recordings, and each
decision is inspectable: `explain()` shows exactly which finger disagreed.

### Choosing the measurements

Four candidate definitions of "extended" were scored on the recorded hands by
how cleanly they separate the two states (AUC, 0.5 = useless):

    finger   wrist_dist   ratio   curl_angle   tip_vs_pip
    index      0.9917    0.9757     0.9666       0.9444
    middle     0.9878    0.9652     0.9544       0.9216
    ring       0.9803    0.9758     0.9586       0.9328
    pinky      0.9787    0.9788     0.9633       0.9214

`wrist_dist` — fingertip distance from the wrist over knuckle distance from the
wrist — wins for the long fingers, so it is the primary signal, blended with
`ratio` for stability.

The thumb does not fold like the others and none of those metrics work well on
it (best AUC 0.79). `tip_beyond_index` measures how far past the index knuckle
the thumb reaches and scores 0.7957, so it is used instead — but the thumb
remains the least reliable finger, and gestures separated *only* by the thumb
are correspondingly less certain. That limitation is real and is surfaced rather
than hidden.
"""
from __future__ import annotations

import numpy as np

from .handframe import FINGERS, MCP_IDS, TIP_IDS, WRIST, to_palm_frame

# Calibrated on the recorded hands: (threshold, curled_mean, extended_mean).
# The gap between the means sets how sharply the soft score switches over.
FINGER_CALIBRATION = {
    "index": (1.558, 0.984, 2.015),
    "middle": (1.599, 0.824, 2.243),
    "ring": (1.565, 0.751, 2.266),
    "pinky": (1.498, 0.769, 2.061),
}
# Same, for the backup `ratio` metric — calibrated per finger rather than with
# one shared threshold, which previously scored a clearly straight finger at
# only 0.67 and dragged the blend down.
RATIO_CALIBRATION = {
    "index": (0.9268, 0.5075, 0.9833),
    "middle": (0.9760, 0.5562, 0.9845),
    "ring": (0.9645, 0.5742, 0.9856),
    "pinky": (0.9777, 0.5894, 0.9879),
}
THUMB_CALIBRATION = (0.850, 1.004, 1.346)

# wrist_dist has the higher AUC on every long finger, so it leads.
WRIST_DIST_WEIGHT = 0.8
# How sharply a measurement switches from "curled" to "extended". Larger is
# more decisive; 6.0 left a clearly open hand scoring only 0.85.
SHARPNESS = 9.0


def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30, 30)))


def _soft(value: float, threshold: float, low: float, high: float) -> float:
    """Map a measurement to P(extended), centred on the calibrated threshold."""
    spread = max(abs(high - low), 1e-6)
    return float(_sigmoid((value - threshold) / (spread / SHARPNESS)))


# ------------------------------------------------------------------ metrics
def _wrist_dist(local: np.ndarray, finger: str) -> float:
    d_mcp = float(np.linalg.norm(local[MCP_IDS[finger]] - local[WRIST]))
    d_tip = float(np.linalg.norm(local[TIP_IDS[finger]] - local[WRIST]))
    return d_tip / d_mcp if d_mcp > 1e-9 else 0.0


def _ratio(local: np.ndarray, finger: str) -> float:
    pts = local[FINGERS[finger]]
    chain = float(np.linalg.norm(np.diff(pts, axis=0), axis=1).sum())
    return float(np.linalg.norm(pts[-1] - pts[0]) / chain) if chain > 1e-9 else 0.0


def _thumb_out(local: np.ndarray) -> float:
    d_index = float(np.linalg.norm(local[MCP_IDS["index"]] - local[WRIST]))
    d_thumb = float(np.linalg.norm(local[TIP_IDS["thumb"]] - local[WRIST]))
    return d_thumb / d_index if d_index > 1e-9 else 0.0


def finger_scores(points: np.ndarray) -> dict[str, float]:
    """P(extended) for each of the five fingers, from image-space landmarks."""
    local = to_palm_frame(points)
    scores = {}
    for finger, (thr, low, high) in FINGER_CALIBRATION.items():
        wd = _soft(_wrist_dist(local, finger), thr, low, high)
        rt = _soft(_ratio(local, finger), *RATIO_CALIBRATION[finger])
        scores[finger] = WRIST_DIST_WEIGHT * wd + (1 - WRIST_DIST_WEIGHT) * rt
    thr, low, high = THUMB_CALIBRATION
    scores["thumb"] = _soft(_thumb_out(local), thr, low, high)
    return scores


def thumb_protrusion(points: np.ndarray) -> float:
    """How far the thumb tip sits from the other fingertips, in palm lengths.

    This is what separates a thumbs-up from a fist, and orientation is not.
    Measured on the recorded hands:

        thumb tucked (Point)        0.360
        fist, thumb pointing up     0.603
        fist, any other rotation    0.718
        open palm, thumb spread     1.651

    A fist rotated so its thumb happens to point upward is still a fist — the
    thumb has not moved relative to the hand. Splitting those two on rotation
    alone (which an earlier version did) turns every fist into a thumbs-up.
    """
    local = to_palm_frame(points)
    tips = np.stack([local[TIP_IDS[f]]
                     for f in ("index", "middle", "ring", "pinky")])
    palm = float(np.linalg.norm(local[MCP_IDS["middle"]] - local[WRIST]))
    if palm < 1e-9:
        return 0.0
    return float(np.linalg.norm(local[TIP_IDS["thumb"]] - tips.mean(axis=0)) / palm)


def thumb_index_angle(points: np.ndarray) -> float:
    """Angle between the thumb and index directions, in degrees.

    Separates Gun from Point: both have the index out, but a Gun holds the
    thumb roughly perpendicular to it, while a pointing hand keeps the thumb
    alongside or tucked. The thumb extension metric alone is too weak (AUC
    0.79) to carry that distinction.
    """
    pts = np.asarray(points)
    v_thumb = pts[TIP_IDS["thumb"]] - pts[MCP_IDS["thumb"]]
    v_index = pts[TIP_IDS["index"]] - pts[MCP_IDS["index"]]
    n1, n2 = np.linalg.norm(v_thumb), np.linalg.norm(v_index)
    if n1 < 1e-9 or n2 < 1e-9:
        return 0.0
    cos = np.clip(float(np.dot(v_thumb, v_index) / (n1 * n2)), -1.0, 1.0)
    return float(np.degrees(np.arccos(cos)))


def pointing_direction(points: np.ndarray, finger: str = "thumb") -> float:
    """Degrees from wrist to fingertip. -90 is straight up, +90 straight down."""
    v = np.asarray(points)[TIP_IDS[finger]] - np.asarray(points)[WRIST]
    return float(np.degrees(np.arctan2(v[1], v[0])))


def _direction_score(angle: float, target: float, tol: float) -> float:
    """1.0 pointing exactly at `target`, tapering to 0 beyond `tol` degrees."""
    diff = abs((angle - target + 180.0) % 360.0 - 180.0)
    if diff <= tol:
        return 1.0
    return float(max(0.0, 1.0 - (diff - tol) / 60.0))


_TARGETS = {"point_up": -90.0, "point_down": 90.0,
            "point_left": 180.0, "point_right": 0.0}


# ---------------------------------------------------------------- matching
def score_one_hand(points: np.ndarray, gesture: dict) -> tuple[float, dict]:
    """How well a single hand matches a gesture definition, in [0, 1]."""
    scores = finger_scores(points)
    spec = gesture["spec"]

    per_finger, total, counted = {}, 1.0, 0
    for finger, want in spec.items():
        p = scores[finger]
        if want == "any":                      # this gesture does not care
            per_finger[finger] = {"p_extended": p, "wanted": want, "match": None}
            continue
        match = p if want == "extended" else (1.0 - p)
        # never let one finger zero the whole product outright
        match = 0.02 + 0.98 * match
        per_finger[finger] = {"p_extended": p, "wanted": want, "match": match}
        total *= match
        counted += 1

    # geometric mean keeps the score comparable across gestures
    total = total ** (1.0 / max(counted, 1))
    detail = {"fingers": per_finger}

    orient = gesture.get("orient", "any")
    orient_score = 1.0
    if orient != "any":
        mode, ref = orient
        angle = pointing_direction(points, ref)
        orient_score = _direction_score(angle, _TARGETS[mode],
                                        gesture.get("orient_jitter", 25.0) + 20.0)
        total *= 0.35 + 0.65 * orient_score
    detail["orientation"] = orient_score

    # Some gestures are defined partly by what they are NOT. Fist, Thumbs Up and
    # Thumbs Down share a finger configuration and differ only by rotation, so
    # Fist has to actively reject a vertical thumb or it wins every tie.
    excludes = gesture.get("orient_exclude") or []
    if isinstance(excludes, dict):
        excludes = [excludes]
    worst = 0.0
    for rule in excludes:
        mode, ref = rule["orient"]
        angle = pointing_direction(points, ref)
        worst = max(worst, _direction_score(angle, _TARGETS[mode],
                                            rule.get("tol", 40.0)))
    if excludes:
        total *= 1.0 - 0.95 * worst
        detail["exclusion_conflict"] = worst

    # How far the thumb stands clear of the fist — the real Fist / Thumbs Up
    # discriminator. Soft-edged so a borderline hand degrades rather than flips.
    tp = gesture.get("thumb_protrusion")
    if tp:
        measured = thumb_protrusion(points)
        lo, hi = tp.get("min", -np.inf), tp.get("max", np.inf)
        if lo <= measured <= hi:
            prot_score = 1.0
        else:
            miss = (lo - measured) if measured < lo else (measured - hi)
            prot_score = float(max(0.0, 1.0 - miss / 0.35))
        total *= 0.10 + 0.90 * prot_score
        detail["thumb_protrusion"] = {"measured": measured, "score": prot_score}

    # An explicit angle between two fingers, where extension alone is ambiguous.
    ta = gesture.get("thumb_index_angle")
    if ta:
        measured = thumb_index_angle(points)
        lo, hi = ta["min"], ta["max"]
        if lo <= measured <= hi:
            angle_score = 1.0
        else:
            miss = (lo - measured) if measured < lo else (measured - hi)
            angle_score = float(max(0.0, 1.0 - miss / 45.0))
        total *= 0.30 + 0.70 * angle_score
        detail["thumb_index_angle"] = {"measured": measured, "score": angle_score}

    return float(total), detail


def score_two_hands(hands: list[np.ndarray], gesture: dict) -> tuple[float, dict]:
    """Both hands must match their own spec, and sit correctly relative to
    each other. The layout term is what separates Prayer from Cross."""
    if len(hands) < 2:
        return 0.0, {}

    left, right = sorted(hands, key=lambda h: h[0][0])[:2]
    best, detail = 0.0, {}
    # the definition does not say which physical hand plays which role
    for a, b in ((left, right), (right, left)):
        s_a, d_a = score_one_hand(a, gesture["hands"][0])
        s_b, d_b = score_one_hand(b, gesture["hands"][1])
        shape = (s_a * s_b) ** 0.5

        palm = float(np.linalg.norm(a[9] - a[0])) or 1.0
        offset = (b[0] - a[0]) / palm
        want = np.asarray(gesture["offset"], dtype=float)
        layout = float(np.exp(-np.linalg.norm(offset - want) ** 2 / (2 * 1.1 ** 2)))

        combined = shape * (0.35 + 0.65 * layout)
        if combined > best:
            best = combined
            detail = {"hand_a": d_a, "hand_b": d_b, "layout": layout,
                      "offset": offset.tolist(), "wanted_offset": want.tolist()}
    return float(best), detail


class RuleClassifier:
    """Ranks every gesture definition against the hands currently on screen."""

    def __init__(self, gestures: dict | None = None):
        if gestures is None:
            from .gestures import GESTURES
            gestures = GESTURES
        self.gestures = gestures
        self.labels = list(gestures)

    def scores(self, hands: list[np.ndarray]) -> np.ndarray:
        """Un-normalised match score per gesture, aligned with self.labels."""
        out = np.zeros(len(self.labels))
        if not hands:
            return out
        n = len(hands)
        for i, name in enumerate(self.labels):
            g = self.gestures[name]
            if g.get("rule_exempt"):
                continue                      # no geometric definition exists
            if g["hands_required"] != n:
                continue                      # wrong number of hands on screen
            if n == 2:
                out[i] = score_two_hands(hands, g)[0]
            else:
                out[i] = score_one_hand(hands[0], g)[0]
        return out

    def predict_proba(self, hands: list[np.ndarray], sharpness: float = 9.0
                      ) -> np.ndarray:
        """Scores turned into a distribution, so the UI can show confidence."""
        s = self.scores(hands)
        if s.max() <= 0:
            return np.full(len(self.labels), 1.0 / len(self.labels))
        e = np.exp((s - s.max()) * sharpness)
        e[s <= 0] = 0.0
        total = e.sum()
        return e / total if total > 0 else np.full(len(self.labels), 1.0 / len(self.labels))

    def predict(self, hands: list[np.ndarray]) -> tuple[str, float]:
        p = self.predict_proba(hands)
        k = int(np.argmax(p))
        return self.labels[k], float(p[k])

    def explain(self, hands: list[np.ndarray], name: str) -> dict:
        """Why a gesture did or did not match — used to debug a misread."""
        g = self.gestures[name]
        if g["hands_required"] == 2:
            score, detail = score_two_hands(hands, g)
        else:
            score, detail = score_one_hand(hands[0], g) if hands else (0.0, {})
        return {"gesture": name, "score": score, **detail}
