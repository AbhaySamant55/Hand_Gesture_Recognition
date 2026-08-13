"""Palm-frame decomposition — the geometry shared by synthesis and rule checks.

MediaPipe returns 21 landmarks in image pixels, so the same gesture looks
completely different depending on where the hand is, how big it is, how it is
rotated, and whether it is a left or a right hand. This module factors all four
out, expressing a hand as:

    palm frame  (where/how big/which way up/which chirality)
  + finger poses (joint offsets, in palm-relative coordinates)

Everything downstream works on that decomposition. Two hands recorded at
different angles become directly comparable, which is what makes it possible to
graft a finger pose from one real hand onto another (see `synth.py`).
"""
from __future__ import annotations

import numpy as np

WRIST = 0
# MediaPipe hand topology: each finger is a chain rooted at a palm landmark.
FINGERS: dict[str, list[int]] = {
    "thumb": [1, 2, 3, 4],
    "index": [5, 6, 7, 8],
    "middle": [9, 10, 11, 12],
    "ring": [13, 14, 15, 17 - 1],   # 13,14,15,16
    "pinky": [17, 18, 19, 20],
}
FINGERS["ring"] = [13, 14, 15, 16]
FINGER_NAMES = list(FINGERS)
PALM_IDS = [0, 1, 5, 9, 13, 17]
TIP_IDS = {"thumb": 4, "index": 8, "middle": 12, "ring": 16, "pinky": 20}
MCP_IDS = {"thumb": 1, "index": 5, "middle": 9, "ring": 13, "pinky": 17}


def chirality(points: np.ndarray) -> float:
    """+1 or -1 depending on which face of the hand the camera sees.

    Cross product of (wrist -> index MCP) and (wrist -> pinky MCP). A left hand
    and a right hand of the same gesture have opposite signs, as does either
    hand seen palm-in versus palm-out.
    """
    v1 = points[5] - points[0]
    v2 = points[17] - points[0]
    cross = v1[0] * v2[1] - v1[1] * v2[0]
    return 1.0 if cross >= 0 else -1.0


def palm_frame(points: np.ndarray):
    """Return (origin, rotation 2x2, scale, chirality) for a (21,2) hand."""
    points = np.asarray(points, dtype=np.float64).reshape(21, 2)
    origin = points[WRIST].copy()

    axis = points[9] - points[WRIST]          # wrist -> middle MCP
    scale = float(np.linalg.norm(axis))
    if scale < 1e-9:
        scale = 1.0
        axis = np.array([0.0, -1.0])
    e1 = axis / np.linalg.norm(axis)          # "up" the hand
    e2 = np.array([-e1[1], e1[0]])            # perpendicular

    chi = chirality(points)
    if chi < 0:                                # mirror so poses are comparable
        e2 = -e2

    R = np.stack([e1, e2], axis=1)            # columns are the basis vectors
    return origin, R, scale, chi


def to_palm_frame(points: np.ndarray) -> np.ndarray:
    """(21,2) image points -> (21,2) palm-relative, rotation/scale/mirror free."""
    points = np.asarray(points, dtype=np.float64).reshape(21, 2)
    origin, R, scale, _ = palm_frame(points)
    return (points - origin) @ R / scale


def from_palm_frame(local: np.ndarray, origin, R, scale) -> np.ndarray:
    """Inverse of `to_palm_frame`."""
    return np.asarray(local, dtype=np.float64).reshape(21, 2) @ R.T * scale + origin


def finger_offsets(local: np.ndarray, finger: str) -> np.ndarray:
    """Joint-to-joint offsets along one finger, in palm-frame units."""
    ids = FINGERS[finger]
    pts = local[ids]
    return np.diff(pts, axis=0)               # (3, 2)


def apply_finger_offsets(local: np.ndarray, finger: str,
                         offsets: np.ndarray) -> None:
    """Rebuild a finger chain from its root using the given offsets (in place)."""
    ids = FINGERS[finger]
    pos = local[ids[0]].copy()
    for k, off in enumerate(offsets):
        pos = pos + off
        local[ids[k + 1]] = pos


def finger_extension(local: np.ndarray, finger: str) -> float:
    """How straight a finger is: tip distance from its root over its bone length.

    ~1.0 when fully extended, well under 1 when curled. Scale-free because
    everything is already in palm units.
    """
    ids = FINGERS[finger]
    pts = local[ids]
    chain = np.linalg.norm(np.diff(pts, axis=0), axis=1).sum()
    direct = np.linalg.norm(pts[-1] - pts[0])
    return float(direct / chain) if chain > 1e-9 else 0.0


def finger_states(points: np.ndarray) -> dict[str, float]:
    """Extension ratio per finger for a hand given in image coordinates."""
    local = to_palm_frame(points)
    return {f: finger_extension(local, f) for f in FINGER_NAMES}


def pointing_angle(points: np.ndarray, finger: str = "thumb") -> float:
    """Degrees from the wrist to a fingertip: -90 is straight up, +90 down.

    Used to separate gestures that share a finger configuration and differ only
    in how the hand is rotated — a fist with the thumb up is a Thumbs Up.
    """
    points = np.asarray(points, dtype=np.float64).reshape(21, 2)
    v = points[TIP_IDS[finger]] - points[WRIST]
    return float(np.degrees(np.arctan2(v[1], v[0])))


def _angle_within(angle: float, target: float, tol: float) -> bool:
    diff = (angle - target + 180.0) % 360.0 - 180.0
    return abs(diff) <= tol


def matches_orientation(points: np.ndarray, rule: str, finger: str = "thumb",
                        tol: float = 40.0) -> bool:
    """Test a hand against 'up' / 'down' / 'not_vertical' for one finger."""
    angle = pointing_angle(points, finger)
    up = _angle_within(angle, -90.0, tol)
    down = _angle_within(angle, 90.0, tol)
    if rule == "up":
        return up
    if rule == "down":
        return down
    if rule == "not_vertical":
        return not (up or down)
    raise ValueError(f"unknown orientation rule {rule!r}")
