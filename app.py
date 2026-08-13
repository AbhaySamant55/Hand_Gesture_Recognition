"""Streamlit web UI for hand gesture recognition.

Take a webcam snapshot or upload a photo; the app runs MediaPipe, draws the
hand skeleton and shows the predicted gesture with per-class confidences.

    streamlit run app.py

For a continuous real-time feed use the desktop GUI instead:  python gui_app.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import cv2
import joblib
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

from src import config

st.set_page_config(page_title="Hand Gesture Recognition", page_icon="✋", layout="wide")


@st.cache_resource
def load_model():
    if not config.MODEL_PATH.exists():
        return None
    return joblib.load(config.MODEL_PATH)


@st.cache_resource
def load_landmarker():
    from src.landmarks import HandLandmarker
    return HandLandmarker(static_image_mode=True, min_detection_confidence=0.5)


def predict(image_bgr, bundle, landmarker):
    features, points, result = landmarker.process(image_bgr)
    annotated = landmarker.draw(image_bgr, result)
    if features is None:
        return None, None, annotated, 0
    model = bundle["model"]
    x = features.reshape(1, -1).astype(np.float32)
    probs = (model.predict_proba(x)[0] if hasattr(model, "predict_proba")
             else np.eye(len(bundle["labels"]))[int(model.predict(x)[0])])
    return int(np.argmax(probs)), probs, annotated, len(points)


st.title("✋ Hand Gesture Recognition")
st.caption(
    "MediaPipe hand landmarks → 88-dim feature vector → classifier. "
    "**16 gestures, 5 of them two-handed.** Position- and scale-invariant, so "
    "it works at any distance from the camera."
)

bundle = load_model()
if bundle is None:
    st.error("No trained model found. Run `python -m src.train` first.")
    st.stop()

labels = bundle["labels"]

with st.sidebar:
    st.header("Model")
    st.metric("Algorithm", bundle["name"].replace("_", " ").title())
    st.metric("Gestures", len(labels))
    if config.METRICS_PATH.exists():
        import json
        m = json.loads(config.METRICS_PATH.read_text())
        st.metric("Test accuracy", f"{m['final_test_accuracy']:.2%}")
        st.metric("Macro F1", f"{m['final_test_macro_f1']:.4f}")
        with st.expander("All candidates"):
            st.dataframe(
                pd.DataFrame(m["candidates"]).T[["cv_accuracy_mean", "test_accuracy"]]
                .rename(columns={"cv_accuracy_mean": "CV acc", "test_accuracy": "Test acc"})
                .style.format("{:.4f}"),
                use_container_width=True,
            )
    st.divider()
    st.write("**Gesture vocabulary**")
    from src.gestures import GESTURES
    st.dataframe(
        pd.DataFrame([{
            "gesture": n,
            "hands": GESTURES[n]["hands_required"],
            "data": "recorded" if GESTURES[n]["source"].startswith("recorded")
                    else "synth",
        } for n in labels]),
        use_container_width=True, hide_index=True, height=300)
    st.divider()
    st.info("For a live video feed, run `python gui_app.py`.")

tab_cam, tab_upload = st.tabs(["📷 Camera snapshot", "📁 Upload an image"])

image_bgr = None
with tab_cam:
    shot = st.camera_input("Make a gesture and take a photo")
    if shot is not None:
        pil = Image.open(shot).convert("RGB")
        image_bgr = cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)

with tab_upload:
    up = st.file_uploader("Choose a photo of a hand", type=["jpg", "jpeg", "png", "bmp"])
    if up is not None:
        pil = Image.open(up).convert("RGB")
        image_bgr = cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)

if image_bgr is not None:
    with st.spinner("Detecting hands ..."):
        idx, probs, annotated, n_hands = predict(image_bgr, bundle, load_landmarker())

    left, right = st.columns([3, 2])
    with left:
        st.image(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB),
                 caption=f"Detected landmarks — {n_hands} hand(s)",
                 use_container_width=True)

    with right:
        if idx is None:
            st.warning(
                "No hand detected. Try better lighting, or move your hand so the "
                "whole palm is inside the frame."
            )
        else:
            st.success(f"### {labels[idx]}")
            c1, c2 = st.columns(2)
            c1.metric("Confidence", f"{probs[idx]:.1%}")
            c2.metric("Hands seen", n_hands)

            from src.gestures import GESTURES
            st.caption(GESTURES[labels[idx]]["about"])
            needed = GESTURES[labels[idx]]["hands_required"]
            if needed != n_hands:
                st.warning(
                    f"'{labels[idx]}' is a {needed}-hand sign but {n_hands} "
                    f"hand(s) were detected — the prediction is unreliable.")

            st.write("**Top 6 of 16 gestures**")
            top = np.argsort(probs)[::-1][:6]
            df = pd.DataFrame({"gesture": [labels[i] for i in top],
                               "confidence": probs[top]}).set_index("gesture")
            st.bar_chart(df, height=260)
            st.dataframe(
                df.style.format("{:.2%}").background_gradient(cmap="Greens"),
                use_container_width=True,
            )
else:
    st.info("Take a snapshot or upload an image to get a prediction.")

if config.CONFUSION_PATH.exists():
    with st.expander("📊 Model evaluation"):
        st.image(str(config.CONFUSION_PATH), use_container_width=True)
        per_class = config.REPORTS_DIR / "per_class_recall.png"
        if per_class.exists():
            st.image(str(per_class), use_container_width=True)
