"""The gesture vocabulary: 16 signs, 11 one-handed and 5 two-handed.

Each gesture is declared, not drawn. A declaration says which fingers are
straight or curled, which way the hand points, and — for two-handed signs —
where the second hand sits relative to the first. `synth.py` turns that into
training samples by grafting real recorded finger poses onto real palms.

`source` records where a class's data comes from and is reported in the README:
  "recorded"    4,787 real MediaPipe captures shipped with the repo
  "synthesised" assembled from real finger poses (see validate_synthesis.py)

Recording real data for any class replaces the synthetic version — see
`src/collect_data.py`.
"""
from __future__ import annotations

import numpy as np

# ----------------------------------------------------------- finger shorthand
E, C = "extended", "curled"


def _spec(thumb, index, middle, ring, pinky) -> dict[str, str]:
    return {"thumb": thumb, "index": index, "middle": middle,
            "ring": ring, "pinky": pinky}


# ============================================================ one-handed signs
ONE_HANDED: dict[str, dict] = {
    "Open Palm": {
        "spec": _spec(E, E, E, E, E), "orient": "any",
        "source": "recorded", "real_label": 0,
        "about": "All five fingers extended. The universal stop / hello sign.",
    },
    "Fist": {
        "spec": _spec(E, C, C, C, C), "orient": "any",
        "source": "recorded", "real_label": 1,
        # Fist, Thumbs Up and Thumbs Down have the *same* finger configuration
        # and differ only by rotation, so the recorded `Close` captures are
        # split between them by where the thumb points. Without this the three
        # classes overlap: 43.5% of the raw Fist recordings are thumbs-up.
        "real_filter": {"rule": "not_vertical", "finger": "thumb", "tol": 40.0},
        "about": "Fingers curled into the palm, thumb along the outside, "
                 "held so the thumb is not pointing straight up or down.",
    },
    "Point": {
        "spec": _spec(C, E, C, C, C), "orient": "any",
        "source": "recorded", "real_label": 2,
        "about": "Index extended, everything else curled.",
    },
    "OK": {
        "spec": _spec(E, C, E, E, E), "orient": "any",
        "source": "recorded", "real_label": 3,
        "about": "Thumb and index form a ring, other three fingers extended.",
    },
    "Peace": {
        "spec": _spec(C, E, E, C, C), "orient": ("point_up", "index"),
        "source": "synthesised",
        "about": "Index and middle extended in a V, held upright.",
    },
    "Thumbs Up": {
        "spec": _spec(E, C, C, C, C), "orient": ("point_up", "thumb"),
        "orient_jitter": 20.0, "source": "recorded", "real_label": 1,
        # the thumb-up half of the recorded Close captures — real data, not
        # synthesised, recovered by partitioning on orientation
        "real_filter": {"rule": "up", "finger": "thumb", "tol": 40.0},
        "about": "A fist rotated so the extended thumb points upward.",
    },
    "Thumbs Down": {
        "spec": _spec(E, C, C, C, C), "orient": ("point_down", "thumb"),
        "orient_jitter": 20.0, "source": "recorded", "real_label": 1,
        "real_filter": {"rule": "down", "finger": "thumb", "tol": 40.0},
        "min_samples": 900,     # only ~43 recorded, so top up with synthesis
        "about": "The same hand shape as Thumbs Up, inverted. Only the global "
                 "rotation separates the two — which is exactly why the "
                 "features keep orientation instead of normalising it away.",
    },
    "Rock On": {
        "spec": _spec(C, E, C, C, E), "orient": ("point_up", "index"),
        "source": "synthesised",
        "about": "Index and little finger extended, middle and ring curled.",
    },
    "Call Me": {
        "spec": _spec(E, C, C, C, E), "orient": ("point_up", "thumb"),
        "orient_jitter": 35.0, "source": "synthesised",
        "about": "Thumb and little finger extended, the classic phone shape.",
    },
    "Three": {
        "spec": _spec(C, E, E, E, C), "orient": ("point_up", "middle"),
        "source": "synthesised",
        "about": "Index, middle and ring extended.",
    },
    "Gun": {
        "spec": _spec(E, E, C, C, C), "orient": ("point_up", "index"),
        "orient_jitter": 40.0, "source": "synthesised",
        "about": "Thumb up and index forward in an L shape.",
    },
}

# ============================================================ two-handed signs
# `offset` is where the second hand's wrist sits relative to the first hand's
# wrist, measured in multiples of the first hand's palm length. `rotate` is an
# extra rotation applied to that hand, in degrees.
TWO_HANDED: dict[str, dict] = {
    "Prayer": {
        "hands": [
            {"spec": _spec(E, E, E, E, E), "orient": ("point_up", "middle"),
             "rotate": -6.0, "mirror": False},
            {"spec": _spec(E, E, E, E, E), "orient": ("point_up", "middle"),
             "rotate": 6.0, "mirror": True},
        ],
        "offset": (0.55, 0.0), "orient_jitter": 12.0,
        "source": "synthesised",
        "about": "Both palms flat and pressed together, fingers upward.",
    },
    "Heart": {
        "hands": [
            {"spec": _spec(E, E, C, C, C), "orient": ("point_up", "index"),
             "rotate": 52.0, "mirror": False},
            {"spec": _spec(E, E, C, C, C), "orient": ("point_up", "index"),
             "rotate": -52.0, "mirror": True},
        ],
        "offset": (0.95, 0.0), "orient_jitter": 12.0,
        "source": "synthesised",
        "about": "Two curved hands angled toward each other so the index "
                 "fingers and thumbs meet in a heart.",
    },
    "Time Out": {
        "hands": [
            {"spec": _spec(E, E, E, E, E), "orient": ("point_up", "middle"),
             "rotate": 0.0, "mirror": False},
            {"spec": _spec(E, E, E, E, E), "orient": ("point_right", "middle"),
             "rotate": 0.0, "mirror": True},
        ],
        "offset": (-0.75, -1.15), "orient_jitter": 10.0,
        "source": "synthesised",
        "about": "One flat hand upright, the other laid across the top of it "
                 "to form a T.",
    },
    "Frame": {
        "hands": [
            {"spec": _spec(E, E, C, C, C), "orient": ("point_up", "index"),
             "rotate": 0.0, "mirror": False},
            {"spec": _spec(E, E, C, C, C), "orient": ("point_down", "index"),
             "rotate": 0.0, "mirror": True},
        ],
        "offset": (1.15, -1.15), "orient_jitter": 12.0,
        "source": "synthesised",
        "about": "Two L-shaped hands at opposite corners, framing a rectangle.",
    },
    "Cross": {
        "hands": [
            {"spec": _spec(C, E, C, C, C), "orient": ("point_up", "index"),
             "rotate": 42.0, "mirror": False},
            {"spec": _spec(C, E, C, C, C), "orient": ("point_up", "index"),
             "rotate": -42.0, "mirror": True},
        ],
        "offset": (0.85, 0.0), "orient_jitter": 12.0,
        "source": "synthesised",
        "about": "Two pointing hands crossed into an X.",
    },
}

# ------------------------------------------------------------------ registry
GESTURES: dict[str, dict] = {}
for _name, _g in ONE_HANDED.items():
    GESTURES[_name] = {**_g, "hands_required": 1}
for _name, _g in TWO_HANDED.items():
    GESTURES[_name] = {**_g, "hands_required": 2}

GESTURE_NAMES: list[str] = list(GESTURES)
NUM_GESTURES = len(GESTURE_NAMES)

# gestures that ship with real recordings, mapped to their label in keypoint.csv
RECORDED = {name: g["real_label"] for name, g in GESTURES.items()
            if g.get("source") == "recorded"}


def summary_table() -> "list[dict]":
    rows = []
    for name, g in GESTURES.items():
        if g["hands_required"] == 1:
            up = [f for f, s in g["spec"].items() if s == "extended"]
        else:
            up = ["both hands"]
        rows.append({
            "gesture": name,
            "hands": g["hands_required"],
            "source": g["source"],
            "extended": ", ".join(up),
            "about": g["about"],
        })
    return rows


if __name__ == "__main__":
    import pandas as pd
    df = pd.DataFrame(summary_table())
    print(f"{NUM_GESTURES} gestures "
          f"({sum(1 for g in GESTURES.values() if g['hands_required'] == 1)} one-handed, "
          f"{sum(1 for g in GESTURES.values() if g['hands_required'] == 2)} two-handed)\n")
    print(df[["gesture", "hands", "source", "extended"]].to_string(index=False))
