"""Build training samples for new gestures out of real recorded hands.

Recording 15 gestures by hand is hours of work, and a hand model written from
scratch produces landmarks that do not look like MediaPipe output — train on
those and the live webcam accuracy collapses. This module takes a third route.

The shipped dataset already contains 4,787 real hands. Between them they cover
every finger in both states: `Open` has five extended fingers, `Close` has four
curled ones plus an extended thumb, `Pointer` an extended index against curled
neighbours, `OK` a curled index. Decomposed into a palm frame (`handframe.py`),
those become a **library of real finger poses**.

A new gesture is then assembled rather than invented:

    palm     <- a real hand's palm and MCP layout
    thumb    <- a real extended thumb, grafted onto that palm
    index    <- a real curled index
    ...      etc, per the gesture's finger spec
    rotation <- sampled to match the class's orientation

Every joint offset in the result came from a real MediaPipe detection, carrying
its real proportions and real jitter. Only the *combination* is synthetic. How
well that transfers is not assumed — `validate_synthesis.py` trains purely on
synthesised versions of the four known gestures and scores against the real
recordings, and the number it produces is in the README.
"""
from __future__ import annotations

import numpy as np

from .handframe import (FINGER_NAMES, FINGERS, MCP_IDS, TIP_IDS,
                        apply_finger_offsets, chirality, finger_extension,
                        finger_offsets, to_palm_frame)

EXTENDED_MIN = 0.90     # extension ratio above this counts as a straight finger
CURLED_MAX = 0.78       # below this counts as curled
STATES = ("extended", "curled")


class PoseLibrary:
    """Real palms, and real per-finger poses sorted into extended / curled."""

    def __init__(self):
        self.palms: list[np.ndarray] = []          # (21,2) palm-frame hands
        self.fingers: dict[str, dict[str, list]] = {
            f: {s: [] for s in STATES} for f in FINGER_NAMES
        }

    @classmethod
    def from_landmarks(cls, points_list) -> "PoseLibrary":
        lib = cls()
        for pts in points_list:
            local = to_palm_frame(pts)
            lib.palms.append(local)
            for finger in FINGER_NAMES:
                ratio = finger_extension(local, finger)
                if ratio >= EXTENDED_MIN:
                    state = "extended"
                elif ratio <= CURLED_MAX:
                    state = "curled"
                else:
                    continue                        # ambiguous, don't pollute
                lib.fingers[finger][state].append(finger_offsets(local, finger))
        return lib

    def summary(self) -> str:
        rows = [f"  palms: {len(self.palms)}"]
        for finger in FINGER_NAMES:
            counts = {s: len(self.fingers[finger][s]) for s in STATES}
            rows.append(f"  {finger:<7} extended {counts['extended']:>5}   "
                        f"curled {counts['curled']:>5}")
        return "\n".join(rows)

    def missing(self) -> list[tuple[str, str]]:
        return [(f, s) for f in FINGER_NAMES for s in STATES
                if not self.fingers[f][s]]


def _rotation(theta: float) -> np.ndarray:
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[c, -s], [s, c]])


# image y grows downward, so "up" is -pi/2
_DIRECTIONS = {
    "point_up": -np.pi / 2,
    "point_down": np.pi / 2,
    "point_right": 0.0,
    "point_left": np.pi,
}


def _pose_hand(lib: PoseLibrary, spec: dict[str, str], rng,
               noise: float, mirror: bool | None) -> np.ndarray:
    """Graft the requested finger poses onto a real palm, in palm-frame units."""
    local = lib.palms[rng.integers(len(lib.palms))].copy()

    for finger, state in spec.items():
        pool = lib.fingers[finger][state]
        if not pool:
            raise ValueError(f"no real {state} pose available for {finger}")
        offsets = pool[rng.integers(len(pool))]
        # small per-joint jitter so repeats are not identical
        offsets = offsets + rng.normal(0, noise * 0.5, offsets.shape)
        apply_finger_offsets(local, finger, offsets)

    if mirror is None:
        mirror = bool(rng.integers(2))
    if mirror:
        local[:, 1] = -local[:, 1]
    return local


def _orient_angle(local: np.ndarray, orient, rng, jitter_deg: float) -> float:
    """Global rotation that satisfies an orientation constraint."""
    if orient == "any":
        return rng.uniform(0, 2 * np.pi)

    mode, ref_finger = orient
    target = local[TIP_IDS[ref_finger]] - local[0]
    if np.linalg.norm(target) < 1e-9:
        return rng.uniform(0, 2 * np.pi)
    current = np.arctan2(target[1], target[0])
    theta = _DIRECTIONS[mode] - current
    return theta + np.radians(rng.normal(0, jitter_deg))


def synthesize_hand(lib: PoseLibrary, spec: dict[str, str], rng,
                    orient: str | tuple = "any",
                    orient_jitter_deg: float = 25.0,
                    noise: float = 0.012,
                    mirror: bool | None = None,
                    extra_rotation_deg: float = 0.0,
                    scale: float | None = None) -> np.ndarray:
    """Assemble one (21,2) hand in image-like coordinates, wrist at the origin.

    spec        {finger: "extended" | "curled"} for all five fingers
    orient      "any" for a uniformly random rotation, or (mode, finger) with
                mode in point_up / point_down / point_left / point_right
    """
    local = _pose_hand(lib, spec, rng, noise, mirror)
    theta = _orient_angle(local, orient, rng, orient_jitter_deg)
    theta += np.radians(extra_rotation_deg)

    pts = local @ _rotation(theta).T
    pts = pts * (scale if scale is not None else rng.uniform(0.8, 1.25))
    pts = pts + rng.normal(0, noise, pts.shape)        # detector jitter
    return pts - pts[0]


def synthesize_two_handed(lib: PoseLibrary, gesture: dict, rng,
                          noise: float = 0.012) -> list[np.ndarray]:
    """Assemble a two-handed sign: a list of two (21,2) hands in a shared frame.

    Each hand is posed and rotated independently, then the second is translated
    to sit `offset` palm-lengths away from the first. The pair is finally
    rotated together, so the whole sign can be tilted without changing the
    relationship between the hands.
    """
    jitter = gesture.get("orient_jitter", 12.0)
    base_scale = rng.uniform(0.85, 1.2)

    hands = []
    for hand_spec in gesture["hands"]:
        local = _pose_hand(lib, hand_spec["spec"], rng, noise,
                           hand_spec.get("mirror"))
        theta = _orient_angle(local, hand_spec["orient"], rng, jitter)
        theta += np.radians(hand_spec.get("rotate", 0.0))
        pts = (local @ _rotation(theta).T) * base_scale
        hands.append(pts - pts[0])

    ox, oy = gesture["offset"]
    ox += rng.normal(0, 0.09)
    oy += rng.normal(0, 0.09)
    hands[1] = hands[1] + np.array([ox, oy]) * base_scale

    # tilt the whole sign, then place it and add detector jitter
    tilt = _rotation(np.radians(rng.normal(0, 10.0)))
    hands = [h @ tilt.T + rng.normal(0, noise, h.shape) for h in hands]
    return hands


def synthesize_class(lib: PoseLibrary, spec: dict[str, str], n: int, rng,
                     **kwargs) -> np.ndarray:
    return np.stack([synthesize_hand(lib, spec, rng, **kwargs) for _ in range(n)])
