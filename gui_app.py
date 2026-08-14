"""Desktop GUI for real-time hand gesture recognition (CustomTkinter + OpenCV).

Live webcam feed on the left with the MediaPipe hand skeleton drawn on top,
per-class confidence bars and a prediction readout on the right.

    python gui_app.py

The camera runs on a worker thread and hands finished frames to the Tk main
loop through a one-slot buffer, so a slow render never backs up the capture.
"""
from __future__ import annotations

import sys
import threading
import time
from collections import Counter, deque
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import cv2
import customtkinter as ctk
import joblib
import numpy as np
from PIL import Image

from src import config
from src.landmarks import HandLandmarker

ACCENT = "#2CC985"
IDLE_COLOR = "#3B3B3B"
DANGER = "#E5534B"


class GestureApp(ctk.CTk):
    VIDEO_W, VIDEO_H = 640, 480
    TOP_N = 6                      # confidence rows shown, of 16 gestures

    def __init__(self):
        super().__init__()
        ctk.set_appearance_mode("dark")
        ctk.set_default_color_theme("green")

        self.title("Hand Gesture Recognition — Real-Time Demo")
        self.geometry("1080x660")
        self.minsize(940, 600)
        self.protocol("WM_DELETE_WINDOW", self.on_close)

        self.bundle = self._load_model()
        self.labels: list[str] = self.bundle["labels"] if self.bundle else config.load_labels()
        self.asl = self._load_asl()
        self.mode = "gesture"          # or "asl"

        # The geometric classifier is the default. The learned model reaches 96%
        # on its own test set, but 10 of its classes were trained on synthesised
        # samples and it confuses Thumbs Up with Call Me on a real webcam. The
        # rule engine measures the little finger instead of inferring it.
        from src.rules import RuleClassifier
        self.rules = RuleClassifier()
        self.classifier = "geometric"  # or "learned"

        # shared state between the capture thread and the UI thread
        self._frame_lock = threading.Lock()
        self._latest = None            # (rgb_frame, probs | None)
        self._running = False
        self._thread: threading.Thread | None = None
        self._fps_times: deque[float] = deque(maxlen=30)
        self._smooth: deque[int] = deque(maxlen=5)
        self._mirror = True
        self._threshold = 0.60

        self._build_ui()
        self.after(30, self._refresh)

    # ------------------------------------------------------------------ model
    def _load_model(self):
        if not config.MODEL_PATH.exists():
            return None
        try:
            return joblib.load(config.MODEL_PATH)
        except Exception as exc:
            print("Failed to load model:", exc)
            return None

    def _load_asl(self):
        """The ASL letter model — landmark-based if available, else the CNN."""
        try:
            from src.asl import is_available, load_best
            if not is_available():
                return None
            model = load_best()
            print(f"ASL letters: {getattr(model, 'kind', 'cnn')} model, "
                  f"{len(model.letters)} classes")
            return model
        except Exception as exc:
            print("ASL letters unavailable:", exc)
            return None

    def active_labels(self) -> list[str]:
        """Names for whichever classifier is currently producing probabilities.

        These must line up exactly: the geometric engine and the learned model
        can disagree on how many classes exist (a gesture added to gestures.py
        is known to the rules immediately, but only to the model after a
        retrain), and indexing one list with the other's argmax crashes.
        """
        if self.mode == "asl" and self.asl:
            return self.asl.letters
        if self.classifier == "geometric":
            return self.rules.labels
        return self.labels

    # --------------------------------------------------------------------- ui
    def _build_ui(self):
        self.grid_columnconfigure(0, weight=3)
        self.grid_columnconfigure(1, weight=2)
        self.grid_rowconfigure(1, weight=1)

        header = ctk.CTkFrame(self, corner_radius=0, height=58)
        header.grid(row=0, column=0, columnspan=2, sticky="ew")
        header.grid_propagate(False)
        ctk.CTkLabel(
            header, text="  Hand Gesture Recognition",
            font=ctk.CTkFont(size=21, weight="bold"),
        ).pack(side="left", padx=14, pady=12)
        self.header_info = ctk.CTkLabel(
            header, text="Geometric rules  ·  calibrated on real hands  ",
            font=ctk.CTkFont(size=13), text_color="#9A9A9A")
        self.header_info.pack(side="right", padx=14)

        if self.asl is not None:
            self.mode_switch = ctk.CTkSegmentedButton(
                header, values=["16 Gestures", "24 ASL Letters"],
                command=self._set_mode)
            self.mode_switch.set("16 Gestures")
            self.mode_switch.pack(side="right", padx=10)

        # ------------------------------------------------------- video panel
        left = ctk.CTkFrame(self, corner_radius=10)
        left.grid(row=1, column=0, sticky="nsew", padx=(12, 6), pady=12)
        left.grid_rowconfigure(0, weight=1)
        left.grid_columnconfigure(0, weight=1)

        self.video_label = ctk.CTkLabel(left, text="Camera is off\n\nPress “Start Camera”",
                                        font=ctk.CTkFont(size=16), text_color="#7A7A7A")
        self.video_label.grid(row=0, column=0, sticky="nsew", padx=10, pady=10)

        controls = ctk.CTkFrame(left, fg_color="transparent")
        controls.grid(row=1, column=0, sticky="ew", padx=10, pady=(0, 10))
        self.start_btn = ctk.CTkButton(controls, text="Start Camera", width=130,
                                       command=self.toggle_camera)
        self.start_btn.pack(side="left")
        self.mirror_switch = ctk.CTkSwitch(controls, text="Mirror", command=self._toggle_mirror)
        self.mirror_switch.select()
        self.mirror_switch.pack(side="left", padx=16)
        self.clf_switch = ctk.CTkSwitch(controls, text="Geometric",
                                        command=self._toggle_classifier)
        self.clf_switch.select()
        self.clf_switch.pack(side="left", padx=(0, 12))
        self.hands_label = ctk.CTkLabel(controls, text="hands: 0",
                                        text_color="#9A9A9A")
        self.hands_label.pack(side="left", padx=6)
        self.fps_label = ctk.CTkLabel(controls, text="— FPS", text_color="#9A9A9A")
        self.fps_label.pack(side="right")

        # ------------------------------------------------------- result panel
        right = ctk.CTkFrame(self, corner_radius=10)
        right.grid(row=1, column=1, sticky="nsew", padx=(6, 12), pady=12)
        right.grid_columnconfigure(0, weight=1)

        ctk.CTkLabel(right, text="PREDICTION", font=ctk.CTkFont(size=12, weight="bold"),
                     text_color="#8A8A8A").grid(row=0, column=0, sticky="w", padx=18, pady=(16, 2))
        self.pred_label = ctk.CTkLabel(right, text="—", font=ctk.CTkFont(size=38, weight="bold"))
        self.pred_label.grid(row=1, column=0, sticky="w", padx=18)
        self.conf_label = ctk.CTkLabel(right, text="show a hand to the camera",
                                       font=ctk.CTkFont(size=13), text_color="#9A9A9A")
        self.conf_label.grid(row=2, column=0, sticky="w", padx=18, pady=(0, 14))

        self.section_label = ctk.CTkLabel(
            right, text=f"TOP {self.TOP_N} OF {len(self.labels)} GESTURES",
            font=ctk.CTkFont(size=12, weight="bold"), text_color="#8A8A8A")
        self.section_label.grid(row=3, column=0, sticky="w", padx=18, pady=(4, 6))

        # 16 static bars would not fit, so a fixed set of rows is relabelled
        # each frame to show whichever gestures currently rank highest.
        bars = ctk.CTkFrame(right, fg_color="transparent")
        bars.grid(row=4, column=0, sticky="ew", padx=18)
        bars.grid_columnconfigure(1, weight=1)
        self.bar_names, self.bars, self.bar_values = [], [], []
        for i in range(self.TOP_N):
            name = ctk.CTkLabel(bars, text="—", width=104, anchor="w",
                                font=ctk.CTkFont(size=13))
            name.grid(row=i, column=0, sticky="w", pady=4)
            bar = ctk.CTkProgressBar(bars, height=13, progress_color=ACCENT)
            bar.set(0)
            bar.grid(row=i, column=1, sticky="ew", padx=8, pady=4)
            val = ctk.CTkLabel(bars, text="0%", width=46, anchor="e",
                               font=ctk.CTkFont(size=12), text_color="#9A9A9A")
            val.grid(row=i, column=2, sticky="e", pady=4)
            self.bar_names.append(name)
            self.bars.append(bar)
            self.bar_values.append(val)

        thr = ctk.CTkFrame(right, fg_color="transparent")
        thr.grid(row=5, column=0, sticky="ew", padx=18, pady=(20, 6))
        thr.grid_columnconfigure(0, weight=1)
        self.thr_label = ctk.CTkLabel(thr, text=f"Confidence threshold: {self._threshold:.2f}",
                                      font=ctk.CTkFont(size=12), text_color="#8A8A8A")
        self.thr_label.grid(row=0, column=0, sticky="w")
        slider = ctk.CTkSlider(thr, from_=0.0, to=0.99, command=self._set_threshold)
        slider.set(self._threshold)
        slider.grid(row=1, column=0, sticky="ew", pady=(4, 0))

        right.grid_rowconfigure(6, weight=1)
        self.status = ctk.CTkLabel(right, text=self._initial_status(),
                                   font=ctk.CTkFont(size=12), text_color="#8A8A8A",
                                   wraplength=300, justify="left")
        self.status.grid(row=7, column=0, sticky="sw", padx=18, pady=14)

    def _initial_status(self) -> str:
        if self.bundle is None:
            return ("No trained model found.\nRun:  python -m src.train")
        return f"Model loaded · {len(self.labels)} gestures"

    def _set_mode(self, value: str):
        self.mode = "asl" if "ASL" in value else "gesture"
        self._smooth.clear()
        self._clear_bars()
        n = len(self.active_labels())
        self.section_label.configure(
            text=f"TOP {self.TOP_N} OF {n} "
                 f"{'LETTERS' if self.mode == 'asl' else 'GESTURES'}")
        if self.mode == "asl":
            acc = (f" · {self.asl.test_accuracy:.1%} test acc"
                   if self.asl.test_accuracy else "")
            self.header_info.configure(text=f"Sign Language CNN (ONNX){acc}  ")
            self.status.configure(
                text="ASL letters: one hand, held still and well lit. "
                     "J and Z are excluded — they need motion.")
        else:
            name = self.bundle["name"].replace("_", " ").title() if self.bundle else "-"
            self.header_info.configure(text=f"MediaPipe landmarks  ·  {name}  ")
            self.status.configure(text=self._initial_status())

    def _toggle_classifier(self):
        on = bool(self.clf_switch.get())
        self.classifier = "geometric" if on else "learned"
        self.clf_switch.configure(text="Geometric" if on else "Learned model")
        self._smooth.clear()
        self._clear_bars()
        if self.mode == "gesture":
            self.header_info.configure(
                text=("Geometric rules  ·  calibrated on real hands  "
                      if on else
                      f"MediaPipe landmarks  ·  "
                      f"{self.bundle['name'].replace('_', ' ').title()}  "))

    def _toggle_mirror(self):
        self._mirror = bool(self.mirror_switch.get())

    def _set_threshold(self, value):
        self._threshold = float(value)
        self.thr_label.configure(text=f"Confidence threshold: {self._threshold:.2f}")

    # ---------------------------------------------------------------- camera
    def toggle_camera(self):
        if self._running:
            self._stop_camera()
        else:
            self._start_camera()

    def _start_camera(self):
        if self.bundle is None:
            self.status.configure(text="Train a model first:  python -m src.train",
                                  text_color=DANGER)
            return
        self._running = True
        self._thread = threading.Thread(target=self._capture_loop, daemon=True)
        self._thread.start()
        self.start_btn.configure(text="Stop Camera", fg_color=DANGER, hover_color="#C0392B")
        self.status.configure(text="Camera running", text_color="#8A8A8A")

    def _stop_camera(self):
        self._running = False
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
        with self._frame_lock:
            self._latest = None
        self.start_btn.configure(text="Start Camera", fg_color=ACCENT, hover_color="#25A56A")
        self.video_label.configure(image=None, text="Camera is off\n\nPress “Start Camera”")
        self.video_label.image = None
        self.pred_label.configure(text="—", text_color="white")
        self.conf_label.configure(text="show a hand to the camera")
        self._clear_bars()
        self.hands_label.configure(text="hands: 0")
        self.fps_label.configure(text="— FPS")

    def _capture_loop(self):
        cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.VIDEO_W)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.VIDEO_H)
        if not cap.isOpened():
            self._running = False
            self.after(0, lambda: self.status.configure(
                text="Could not open the webcam.", text_color=DANGER))
            return

        model = self.bundle["model"]
        with HandLandmarker() as landmarker:
            while self._running:
                ok, frame = cap.read()
                if not ok:
                    break
                if self._mirror:
                    frame = cv2.flip(frame, 1)

                features, points, result = landmarker.process(frame)
                annotated = landmarker.draw(frame, result)
                n_hands = len(points) if points is not None else 0

                probs = None
                if self.mode == "asl" and self.asl is not None:
                    # the CNN reads one cropped hand, not the landmark vector
                    if points:
                        out = self.asl.predict(frame, points[0])
                        if out is not None:
                            _, _, probs, patch = out
                            if patch is not None:      # only the CNN has one
                                self._draw_patch_preview(annotated, patch)
                elif self.classifier == "geometric":
                    if points:
                        probs = self.rules.predict_proba(points)
                elif features is not None:
                    x = features.reshape(1, -1).astype(np.float32)
                    if hasattr(model, "predict_proba"):
                        probs = model.predict_proba(x)[0]
                    else:  # fall back to a one-hot vector
                        probs = np.zeros(len(self.labels))
                        probs[int(model.predict(x)[0])] = 1.0

                rgb = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
                with self._frame_lock:
                    self._latest = (rgb, probs, n_hands)
                self._fps_times.append(time.perf_counter())
        cap.release()

    @staticmethod
    def _draw_patch_preview(frame, patch, size=112):
        """Show the 28x28 crop the CNN actually sees, in the frame corner."""
        preview = cv2.resize(patch, (size, size), interpolation=cv2.INTER_NEAREST)
        preview = cv2.cvtColor(preview, cv2.COLOR_GRAY2BGR)
        h, w = frame.shape[:2]
        x0, y0 = w - size - 10, 10
        frame[y0:y0 + size, x0:x0 + size] = preview
        cv2.rectangle(frame, (x0 - 1, y0 - 1), (x0 + size, y0 + size),
                      (44, 201, 133), 2)
        cv2.putText(frame, "CNN input", (x0, y0 + size + 16),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (44, 201, 133), 1)

    # ------------------------------------------------------------- ui update
    def _refresh(self):
        with self._frame_lock:
            payload = self._latest
            self._latest = None

        if payload is not None:
            rgb, probs, n_hands = payload
            img = ctk.CTkImage(Image.fromarray(rgb),
                               size=(self.VIDEO_W, self.VIDEO_H))
            self.video_label.configure(image=img, text="")
            self.video_label.image = img
            self.hands_label.configure(text=f"hands: {n_hands}")
            self._update_prediction(probs)

            if len(self._fps_times) >= 2:
                span = self._fps_times[-1] - self._fps_times[0]
                if span > 0:
                    self.fps_label.configure(
                        text=f"{(len(self._fps_times) - 1) / span:.0f} FPS")

        self.after(15, self._refresh)

    def _clear_bars(self):
        for name, bar, val in zip(self.bar_names, self.bars, self.bar_values):
            name.configure(text="—", text_color="#7A7A7A")
            bar.set(0)
            val.configure(text="0%")

    def _update_prediction(self, probs):
        if probs is None:
            self._smooth.clear()
            self.pred_label.configure(text="—", text_color="white")
            self.conf_label.configure(text="no hand detected")
            self._clear_bars()
            return

        labels = self.active_labels()

        # relabel the fixed rows with whichever classes rank highest now
        order = np.argsort(probs)[::-1][:self.TOP_N]
        for slot, idx in enumerate(order):
            p = float(probs[idx])
            self.bar_names[slot].configure(
                text=labels[idx] if idx < len(labels) else str(idx),
                text_color="white" if slot == 0 else "#9A9A9A")
            self.bars[slot].set(p)
            self.bar_values[slot].configure(text=f"{p * 100:.0f}%")

        top = int(np.argmax(probs))
        if top >= len(labels):          # classifier and label list out of step
            return
        conf = float(probs[top])
        if conf < self._threshold:
            self.pred_label.configure(text="uncertain", text_color="#9A9A9A")
            self.conf_label.configure(text=f"best guess {labels[top]} · {conf:.0%}")
            return

        # majority vote over the last few frames kills single-frame flicker
        self._smooth.append(top)
        stable = Counter(self._smooth).most_common(1)[0][0]
        self.pred_label.configure(text=labels[stable], text_color=ACCENT)
        self.conf_label.configure(text=f"confidence {conf:.1%}")

    def on_close(self):
        self._running = False
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        self.destroy()


if __name__ == "__main__":
    GestureApp().mainloop()
