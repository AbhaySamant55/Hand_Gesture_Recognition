# ✋ Hand Gesture Recognition

Real-time hand gesture recognition from a webcam, built on **MediaPipe hand
landmarks** instead of raw pixels. Ships with a desktop GUI, a web UI, a data
collection tool so you can add your own gestures, and a Kaggle GPU notebook for
the deep-learning variant.

**Test accuracy: 99.69%** (macro-F1 0.9975) on a held-out split of 4,787 samples.

---

## Why landmarks instead of raw images?

A CNN trained on hand *photos* has to learn to ignore skin tone, sleeves,
lighting and background before it can even start learning the gesture. MediaPipe
already solves the hard part — it returns 21 (x, y) joint positions for the hand.
Classifying those 42 numbers is a much easier problem, and it comes with real
advantages:

| | Raw-image CNN | Landmark classifier (this project) |
|---|---|---|
| Model size | 10–100 MB | **~1 MB** |
| Inference | needs a GPU to be smooth | **real-time on CPU (~30 FPS)** |
| Training data needed | thousands of images per class | ~300 samples per class |
| Robust to background / lighting | learned, imperfectly | **structurally invariant** |

The feature vector is made position- and scale-invariant in
[`src/landmarks.py`](src/landmarks.py):

1. take the 21 `(x, y)` landmarks in pixel coordinates
2. subtract the wrist landmark → the hand's **position** in frame stops mattering
3. flatten to 42 values and divide by the largest absolute value → the hand's
   **distance from the camera** stops mattering

The same function is used for training and for live inference, so offline
accuracy actually transfers to the webcam.

---

## Results

Four classifiers were 5-fold cross-validated on the training split; the winner
is saved for the demos.

| Model | CV accuracy | Test accuracy | Macro F1 |
|---|---|---|---|
| Logistic Regression | 0.8739 ± 0.0083 | 0.8789 | 0.9018 |
| Random Forest | 0.9948 ± 0.0012 | 0.9927 | 0.9942 |
| **SVM (RBF)** ← saved | **0.9958 ± 0.0013** | **0.9969** | **0.9975** |
| MLP (scikit-learn) | 0.9953 ± 0.0027 | 0.9969 | 0.9975 |

Per-gesture performance on the test set:

| Gesture | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| Open | 0.9903 | 1.0000 | 0.9951 | 305 |
| Close | 1.0000 | 0.9968 | 0.9984 | 315 |
| Pointer | 1.0000 | 0.9926 | 0.9963 | 271 |
| OK | 1.0000 | 1.0000 | 1.0000 | 67 |

The near-perfect scores are a fair reflection of the task, not a leak: the split
is stratified and the four gestures are geometrically very distinct once the hand
is reduced to joint positions. The honest limitation is **class imbalance** —
"OK" has only 337 samples against ~1,500 for the others — which is exactly what
`src/collect_data.py` is for.

![Confusion matrix](reports/confusion_matrix.png)

---

## Quick start

`mediapipe` pins `protobuf < 5` while `tensorflow` needs `protobuf >= 5.28`, so
the two cannot live in the same environment. This project doesn't need
TensorFlow — use a dedicated virtual environment:

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows;  source .venv/bin/activate on macOS/Linux
pip install -r requirements.txt
```

```bash
python -m src.download_data     # fetch the landmark dataset (~3.6 MB)
python -m src.train             # cross-validate, pick the best model, save it
python -m src.evaluate          # confusion matrix + per-class recall figures
```

### Desktop GUI — live webcam

```bash
python gui_app.py
```

A CustomTkinter window with the live camera feed, the hand skeleton drawn on
top, per-class confidence bars, an adjustable confidence threshold and an FPS
counter. Capture runs on a worker thread and hands frames to the Tk main loop
through a one-slot buffer, so a slow repaint never backs up the camera.
Predictions are majority-voted over the last 5 frames to stop single-frame
flicker.

### Web UI — snapshot or upload

```bash
streamlit run app.py
```

---

## Add your own gestures

```bash
python -m src.collect_data --label "Thumbs Up"
```

Hold the gesture, press the number key of its class, and every captured frame is
appended to `data/raw/keypoint.csv` in the same format as the shipped data.
Press `n` to register a new class name. Then just re-run `python -m src.train` —
no other changes needed.

---

## Deep-learning track (Kaggle GPU)

[`notebooks/kaggle_sign_language_cnn.ipynb`](notebooks/kaggle_sign_language_cnn.ipynb)
trains a CNN on the **Sign Language MNIST** dataset (27,455 training images, 24
static ASL letters) — the image-based counterpart to the landmark model here.

1. open the notebook on [kaggle.com/code](https://www.kaggle.com/code)
2. **Add Input** → search `datamunge/sign-language-mnist`
3. **Settings → Accelerator → GPU T4 x2**, then Run All

---

## Project layout

```
01-hand-gesture-recognition/
├── app.py                    # Streamlit web UI
├── gui_app.py                # CustomTkinter desktop GUI (live webcam)
├── requirements.txt
├── data/raw/
│   ├── keypoint.csv          # 4,787 landmark samples
│   └── gesture_labels.csv    # class names
├── models/
│   └── gesture_classifier.joblib
├── notebooks/
│   └── kaggle_sign_language_cnn.ipynb
├── reports/                  # metrics.json, confusion matrix, recall chart
└── src/
    ├── config.py             # paths + hyper-parameters
    ├── landmarks.py          # MediaPipe wrapper + feature normalisation
    ├── dataset.py            # loading and stratified splitting
    ├── download_data.py
    ├── collect_data.py       # record your own gestures
    ├── train.py              # cross-validate 4 models, save the best
    └── evaluate.py           # confusion matrix + figures
```

---

## Tech stack

Python · MediaPipe · OpenCV · scikit-learn · CustomTkinter · Streamlit ·
TensorFlow/Keras (Kaggle notebook) · Matplotlib · seaborn

## Dataset

Hand landmark samples from the
[kinivi/hand-gesture-recognition-mediapipe](https://github.com/kinivi/hand-gesture-recognition-mediapipe)
project (Apache-2.0): 4,787 samples across Open, Close, Pointer and OK.

## License

MIT — see [LICENSE](LICENSE).
