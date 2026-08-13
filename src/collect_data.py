"""Record your own gestures from the webcam and append them to the dataset.

Run it, hold a gesture, and press the number key of the class you are recording.
Every frame captured while the key is held down is appended to keypoint.csv in
exactly the same format as the shipped data, so `python -m src.train` picks it
up with no further changes.

    python -m src.collect_data
    python -m src.collect_data --label "Thumbs Up"

Keys:
    0-9    record a sample for that class id
    n      register a new class name (typed in the terminal)
    q/ESC  quit
"""
from __future__ import annotations

import argparse
import csv

import cv2

from . import config
from .landmarks import HandLandmarker


def append_sample(label_id: int, features) -> None:
    with open(config.KEYPOINT_CSV, "a", newline="", encoding="utf-8") as fh:
        csv.writer(fh).writerow([label_id, *[f"{v}" for v in features]])


def register_label(name: str) -> int:
    labels = config.load_labels()
    if name in labels:
        return labels.index(name)
    labels.append(name)
    config.LABELS_CSV.write_text("\n".join(labels) + "\n", encoding="utf-8")
    return len(labels) - 1


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--label", help="register/select this class name on startup")
    parser.add_argument("--camera", type=int, default=0)
    args = parser.parse_args()

    if args.label:
        register_label(args.label)

    labels = config.load_labels()
    print("Classes:", {i: n for i, n in enumerate(labels)})
    print("Hold a gesture and press its number key to record. 'n' = new class, 'q' = quit.")

    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        raise SystemExit(f"Could not open camera {args.camera}")

    counts = {i: 0 for i in range(len(labels))}
    with HandLandmarker() as landmarker:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frame = cv2.flip(frame, 1)
            features, _, result = landmarker.process(frame)
            view = landmarker.draw(frame, result)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord("n"):
                cap.release()
                cv2.destroyAllWindows()
                name = input("New class name: ").strip()
                if name:
                    new_id = register_label(name)
                    labels = config.load_labels()
                    counts.setdefault(new_id, 0)
                    print(f"Registered '{name}' as class {new_id}")
                cap = cv2.VideoCapture(args.camera)
                continue
            if ord("0") <= key <= ord("9") and features is not None:
                cls = key - ord("0")
                if cls < len(labels):
                    append_sample(cls, features)
                    counts[cls] = counts.get(cls, 0) + 1

            banner = "  ".join(
                f"{i}:{n}={counts.get(i, 0)}" for i, n in enumerate(labels)
            )
            cv2.putText(view, banner, (10, 25), cv2.FONT_HERSHEY_SIMPLEX,
                        0.55, (0, 255, 0), 2)
            cv2.putText(view, "hand: " + ("yes" if features is not None else "no"),
                        (10, view.shape[0] - 15), cv2.FONT_HERSHEY_SIMPLEX,
                        0.6, (0, 255, 255), 2)
            cv2.imshow("Collect gesture data", view)

    cap.release()
    cv2.destroyAllWindows()
    total = sum(counts.values())
    print(f"Recorded {total} new samples: {counts}")
    if total:
        print("Now re-train with:  python -m src.train")


if __name__ == "__main__":
    main()
