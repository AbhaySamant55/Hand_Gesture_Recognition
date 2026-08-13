"""Record your own examples of any gesture, one or two hands.

Twelve of the sixteen gestures ship with synthesised data. Anything you record
here **replaces** the synthetic version of that class when you next run
`build_dataset`, so a few minutes of recording turns a synthesised class into a
recorded one.

    python -m src.collect_data                  # start on the first gesture
    python -m src.collect_data --gesture Peace  # start on a specific one

Keys:
    SPACE (hold)  record frames for the selected gesture
    n / p         next / previous gesture
    d             delete everything recorded for this gesture
    q or ESC      quit

Then:
    python -m src.build_dataset
    python -m src.train
"""
from __future__ import annotations

import argparse

import cv2
import numpy as np

from . import config
from .gestures import GESTURES, GESTURE_NAMES
from .landmarks import HandLandmarker

REC_DIR = config.RAW_DIR / "recorded"


def csv_path(name: str):
    return REC_DIR / f"{name.replace(' ', '_')}.csv"


def count_recorded(name: str) -> int:
    path = csv_path(name)
    if not path.exists():
        return 0
    with open(path, "r", encoding="utf-8") as fh:
        return sum(1 for line in fh if line.strip())


def append_sample(name: str, hands: list[np.ndarray]) -> None:
    """One row = the raw landmark coordinates of every hand, concatenated."""
    REC_DIR.mkdir(parents=True, exist_ok=True)
    row = np.concatenate([h.reshape(-1) for h in hands])
    with open(csv_path(name), "a", encoding="utf-8") as fh:
        fh.write(",".join(f"{v:.6f}" for v in row) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gesture", help="gesture to start on")
    parser.add_argument("--camera", type=int, default=0)
    args = parser.parse_args()

    index = 0
    if args.gesture:
        matches = [i for i, n in enumerate(GESTURE_NAMES)
                   if n.lower() == args.gesture.lower()]
        if not matches:
            raise SystemExit(f"Unknown gesture {args.gesture!r}. "
                             f"Choose from: {GESTURE_NAMES}")
        index = matches[0]

    print(f"{len(GESTURE_NAMES)} gestures. Hold SPACE to record, "
          f"n/p to change gesture, q to quit.\n")
    for i, name in enumerate(GESTURE_NAMES):
        g = GESTURES[name]
        print(f"  {i:>2} {name:<13} {g['hands_required']} hand(s)  "
              f"[{g['source']}]  recorded so far: {count_recorded(name)}")

    cap = cv2.VideoCapture(args.camera, cv2.CAP_DSHOW)
    if not cap.isOpened():
        raise SystemExit(f"Could not open camera {args.camera}")

    session = {n: 0 for n in GESTURE_NAMES}
    with HandLandmarker(max_num_hands=2) as landmarker:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frame = cv2.flip(frame, 1)

            features, points, result = landmarker.process(frame)
            view = landmarker.draw(frame, result)
            n_hands = len(points) if points is not None else 0

            name = GESTURE_NAMES[index]
            gesture = GESTURES[name]
            needed = gesture["hands_required"]
            ready = points is not None and n_hands == needed

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord("n"):
                index = (index + 1) % len(GESTURE_NAMES)
                continue
            if key == ord("p"):
                index = (index - 1) % len(GESTURE_NAMES)
                continue
            if key == ord("d"):
                csv_path(name).unlink(missing_ok=True)
                session[name] = 0
                print(f"deleted recordings for {name}")
                continue
            if key == 32 and ready:                      # SPACE
                append_sample(name, points)
                session[name] += 1

            # ---------------------------------------------------------- HUD
            h = view.shape[0]
            cv2.rectangle(view, (0, 0), (view.shape[1], 78), (0, 0, 0), -1)
            cv2.putText(view, f"{index}: {name}", (12, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 140), 2)
            cv2.putText(view,
                        f"needs {needed} hand(s) | detected {n_hands} | "
                        f"saved {count_recorded(name)} (+{session[name]} this run)",
                        (12, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                        (220, 220, 220), 1)

            if ready:
                msg, color = "HOLD SPACE TO RECORD", (0, 255, 140)
            elif n_hands == 0:
                msg, color = "no hand detected", (0, 165, 255)
            else:
                msg, color = f"show {needed} hand(s), seeing {n_hands}", (0, 165, 255)
            cv2.putText(view, msg, (12, h - 18), cv2.FONT_HERSHEY_SIMPLEX,
                        0.7, color, 2)
            cv2.putText(view, gesture["about"][:64], (12, h - 44),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (170, 170, 170), 1)

            cv2.imshow("Collect gesture data", view)

    cap.release()
    cv2.destroyAllWindows()

    total = sum(session.values())
    print(f"\nRecorded {total} new samples this session:")
    for name, n in session.items():
        if n:
            print(f"  {name:<13} +{n}  (total {count_recorded(name)})")
    if total:
        print("\nNext:  python -m src.build_dataset && python -m src.train")


if __name__ == "__main__":
    main()
