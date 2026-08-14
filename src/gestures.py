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
# A = "don't care": used where a finger genuinely varies between people and
# insisting on a state does more harm than good. Real Point recordings are
# split between thumb-tucked and thumb-alongside, so demanding "curled" there
# mislabelled a third of them.
E, C, A = "extended", "curled", "any"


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
        # thumb "extended" here means lying alongside the fist rather than
        # folded across the palm — recorded fists score 0.960 on that measure
        # against 0.282 for a pointing hand, so it usefully separates the two
        "spec": _spec(E, C, C, C, C), "orient": "any",
        "source": "recorded", "real_label": 1,
        # Fist and Thumbs Up share a finger configuration. They are separated by
        # how far the thumb stands clear of the curled fingers, NOT by rotation:
        # a fist turned so its thumb points upward is still a fist. Measured
        # protrusion is 0.60-0.72 for recorded fists against 1.65 for a spread
        # thumb, so 0.95 sits comfortably between them.
        "thumb_protrusion": {"max": 0.95},
        "about": "All four fingers curled into the palm with the thumb held "
                 "against them, in any orientation.",
    },
    "Point": {
        "spec": _spec(A, E, C, C, C), "orient": "any",
        "source": "recorded", "real_label": 2,
        # the thumb is deliberately unconstrained here; Gun is separated from
        # Point by the thumb-to-index angle instead, which is measurable
        "about": "Index extended, the other fingers curled. The thumb may be "
                 "tucked or resting alongside.",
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
    # NOTE: the shipped recordings contain no genuine thumbs-up. Every "Close"
    # capture is a fist; the ones whose thumb points upward have *lower* thumb
    # protrusion (0.603) than the rest (0.718), i.e. they are rotated fists.
    # These two are therefore synthesised, and the thumb_protrusion floor is
    # what actually distinguishes them from Fist. Record real examples with
    #     python -m src.collect_data --gesture "Thumbs Up"
    # to replace the synthetic version.
    "Thumbs Up": {
        "spec": _spec(E, C, C, C, C), "orient": ("point_up", "thumb"),
        "orient_jitter": 20.0, "source": "synthesised",
        "thumb_protrusion": {"min": 0.95},
        "about": "A closed fist with the thumb extended clear of it, pointing "
                 "up. The thumb must stand away from the fingers — a fist "
                 "merely rotated thumb-upward is still a Fist.",
    },
    "Thumbs Down": {
        "spec": _spec(E, C, C, C, C), "orient": ("point_down", "thumb"),
        "orient_jitter": 20.0, "source": "synthesised",
        "thumb_protrusion": {"min": 0.95},
        "about": "The same shape as Thumbs Up, inverted.",
    },
    "Rock On": {
        "spec": _spec(C, E, C, C, E), "orient": ("point_up", "index"),
        "source": "synthesised",
        "about": "Index and little finger extended, middle and ring curled.",
    },
    "Call Me": {
        "spec": _spec(E, C, C, C, E), "orient": ("point_up", "thumb"),
        "orient_jitter": 35.0, "source": "synthesised",
        # both the extended little finger and a genuinely protruding thumb are
        # required, so a plain fist cannot drift into this class
        "thumb_protrusion": {"min": 0.95},
        "about": "Thumb and little finger extended, the classic phone shape.",
    },
    "Three": {
        "spec": _spec(C, E, E, E, C), "orient": ("point_up", "middle"),
        "source": "synthesised",
        "about": "Index, middle and ring extended.",
    },
    "Four": {
        "spec": _spec(C, E, E, E, E), "orient": ("point_up", "middle"),
        "source": "synthesised",
        "about": "All four fingers extended with the thumb folded in.",
    },
    "Gun": {
        "spec": _spec(E, E, C, C, C), "orient": ("point_up", "index"),
        "orient_jitter": 40.0, "source": "synthesised",
        # the L shape is the whole point: thumb roughly square to the index.
        # Thumb extension alone (AUC 0.79) cannot separate this from Point.
        "thumb_index_angle": {"min": 45.0, "max": 135.0},
        "thumb_protrusion": {"min": 0.85},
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

# A catch-all for hands that are not making any of the defined signs. Without
# it every stray hand position is forced into one of the real classes. It has no
# geometric definition — "not any of the others" is not a shape — so the rule
# engine skips it and relies on its confidence threshold instead, while the
# learned model can use it as a genuine class when HaGRID data is imported.
NO_GESTURE = {
    "spec": _spec(A, A, A, A, A), "orient": "any",
    "source": "synthesised", "rule_exempt": True, "hands_required": 1,
    "about": "No recognised sign — a hand that is visible but idle.",
}

# ------------------------------------------------------------------ registry
GESTURES: dict[str, dict] = {}
for _name, _g in ONE_HANDED.items():
    GESTURES[_name] = {**_g, "hands_required": 1}
for _name, _g in TWO_HANDED.items():
    GESTURES[_name] = {**_g, "hands_required": 2}
GESTURES["No Gesture"] = dict(NO_GESTURE)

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
