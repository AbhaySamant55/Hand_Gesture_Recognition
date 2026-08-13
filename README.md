# ✋ Hand Gesture Recognition

Real-time recognition of **16 hand gestures — 11 one-handed and 5 two-handed** —
from a webcam, built on **MediaPipe hand landmarks** instead of raw pixels.
Ships with a desktop GUI, a web UI, a recording tool, and a Kaggle GPU notebook.

**Test accuracy: 96.28%** (macro-F1 0.9656) over 16 classes.

---

## The gesture vocabulary

| Gesture | Hands | Data | Description |
|---|---|---|---|
| Open Palm | 1 | recorded | All five fingers extended |
| Fist | 1 | recorded | Fingers curled, thumb not vertical |
| Point | 1 | recorded | Index extended |
| OK | 1 | recorded | Thumb and index form a ring |
| Thumbs Up | 1 | recorded | Fist rotated, thumb upward |
| Thumbs Down | 1 | recorded + synth | Fist rotated, thumb downward |
| Peace | 1 | synthesised | Index and middle in a V |
| Rock On | 1 | synthesised | Index and little finger extended |
| Call Me | 1 | synthesised | Thumb and little finger extended |
| Three | 1 | synthesised | Index, middle and ring extended |
| Gun | 1 | synthesised | Thumb up, index forward |
| **Prayer** | **2** | synthesised | Palms pressed together, fingers up |
| **Heart** | **2** | synthesised | Two curved hands forming a heart |
| **Time Out** | **2** | synthesised | Flat hand across an upright one, a T |
| **Frame** | **2** | synthesised | Two L-shapes framing a rectangle |
| **Cross** | **2** | synthesised | Two pointing hands crossed into an X |

---

## Why landmarks instead of raw pixels?

A CNN trained on hand *photos* must learn to ignore skin tone, sleeves, lighting
and background before it can start learning the gesture. MediaPipe already
solves that — it returns 21 joint positions per hand.

| | Raw-image CNN | Landmark classifier (this project) |
|---|---|---|
| Model size | 10–100 MB | **~2 MB** |
| Inference | needs a GPU to be smooth | **real-time on CPU (~30 FPS)** |
| Training data | thousands of images per class | ~1,000 landmark samples |
| Background / lighting | learned, imperfectly | **structurally invariant** |

### The 88-dimensional feature vector

Two-handed signs need more than two hands side by side. `Prayer` and `Cross`
use nearly identical finger poses and are told apart entirely by *where the
hands sit relative to each other*, so that relationship is encoded explicitly:

```
[ 0:42]  hand A — 21 (x,y) landmarks, wrist-centred, max-abs normalised
[42:84]  hand B — same treatment (all zeros when only one hand is visible)
[   84]  1.0 if a second hand is present
[85:87]  B's wrist minus A's wrist, in units of A's palm length
[   87]  B's palm length over A's
```

Hands are ordered by wrist x, so "A" is always the left one on screen. That
avoids depending on MediaPipe's left/right classification, which flips as soon
as the preview is mirrored.

Subtracting the wrist makes the encoding **position-invariant**; dividing by the
largest absolute value makes it **scale-invariant**, so distance from the camera
stops mattering. Rotation is deliberately *not* normalised away — Thumbs Up and
Thumbs Down are the same hand shape and only rotation separates them.

---

## Where the training data comes from

Recording 16 gestures by hand is hours of work. Writing a hand model from
scratch produces landmarks that do not look like MediaPipe output, and models
trained on those collapse on a real webcam. This project takes a third route.

The shipped dataset has **4,787 real recordings**. Between them they cover every
finger in both states — `Open Palm` has five extended fingers, `Fist` four
curled ones plus an extended thumb, `Point` an extended index against curled
neighbours, `OK` a curled index. Decomposed into a palm-relative frame
(`src/handframe.py`), that becomes a **library of real finger poses**.

A new gesture is then *assembled* rather than invented:

```
palm     <- a real hand's palm and knuckle layout
thumb    <- a real extended thumb, grafted onto that palm
index    <- a real curled index
...        per the gesture's finger spec
rotation <- sampled to match the class
```

Every joint offset came from a real MediaPipe detection, carrying its real
proportions and real jitter. Only the *combination* is synthetic.

### Does that actually transfer? — measured, not assumed

`python -m src.validate_synthesis` builds a pose library from **70% of the real
recordings**, synthesises the four gestures that have real labels using only
that library, trains on the synthetic hands alone, and scores against the
**held-out 30% of real recordings**:

| | Accuracy on real held-out hands |
|---|---|
| Trained on **synthetic only** | **0.9040** |
| Trained on real data | 0.9972 |
| Chance | 0.25 |

Synthesis retains **90.6%** of real-data performance. That is the honest
justification for the 10 classes that have no recordings — and the reason
`src/collect_data.py` exists, since recording a class replaces its synthetic
version automatically.

Freshly generated samples the model has never seen, for the 10 synthesised
classes: **94.8%** overall, with all five two-handed signs at 98.8–100%.

---

## A bug this process caught

`Fist` was declared as *thumb extended, four fingers curled*. So were `Thumbs
Up` and `Thumbs Down` — **identical finger specifications**, differing only by
rotation.

Checking the recorded data showed why that mattered: **43.5% of the 1,572 real
`Fist` captures have the thumb pointing straight up.** They *are* thumbs-up
gestures. The three classes were being trained on overlapping data, and the
model was separating them by noticing which samples were recorded and which
were synthesised — a shortcut that would have evaporated the moment all three
came from a live camera.

The fix was to stop treating orientation as incidental and partition the
recordings by it:

| Class | Rule on the recorded captures | Samples |
|---|---|---|
| Thumbs Up | thumb within 40° of straight up | 684 real |
| Thumbs Down | thumb within 40° of straight down | 43 real + 857 synthesised |
| Fist | everything else | 845 real |

That turned Thumbs Up from a synthesised class into a **recorded** one, and the
three are now separated by real data on both sides. Overall accuracy barely
moved (95.92% → 96.28%), but the earlier number was partly measuring the wrong
thing.

---

## Results

Five-fold cross-validated on the training split; the winner is saved.

| Model | CV accuracy | Test accuracy | Macro F1 |
|---|---|---|---|
| Logistic Regression | 0.8087 | 0.8147 | 0.8256 |
| Random Forest | 0.9255 | 0.9262 | 0.9320 |
| SVM (RBF) | 0.9406 | 0.9486 | 0.9526 |
| **MLP (scikit-learn)** ← saved | **0.9549** | **0.9628** | **0.9656** |

Sixteen classes are a much harder problem than the original four, where every
model cleared 99%: logistic regression drops to 0.81, and the gap between a
linear boundary and a small neural net widens to 15 points.

Per-class F1 on the held-out test set:

| Gesture | F1 | | Gesture | F1 |
|---|---|---|---|---|
| OK | 1.0000 | | Cross | 0.9666 |
| Frame | 0.9982 | | Heart | 0.9597 |
| Time Out | 0.9964 | | Call Me | 0.9556 |
| Open Palm | 0.9934 | | Rock On | 0.9329 |
| Point | 0.9908 | | Gun | 0.9287 |
| Prayer | 0.9876 | | Three | 0.9231 |
| Thumbs Up | 0.9817 | | Peace | 0.8866 |
| Thumbs Down | 0.9755 | | Fist | 0.9735 |

The two-handed signs score highest — two hands in a fixed spatial relationship
is a very distinctive signal. The weakest is `Peace` (0.8866), which shares an
extended index and middle with `Three` and `Rock On`.

![Per-gesture recall](reports/per_class_recall.png)

### What is and is not verified

- **Verified:** the four originally-recorded gestures, on real held-out
  recordings. The synthesis→real transfer measurement above. The feature
  normaliser, checked to be numerically identical to the one that produced the
  shipped data.
- **Not verified:** the 10 synthesised classes against *real* webcam captures of
  those specific poses — there is no recorded data for them to test against.
  The 90.4% transfer figure is the evidence that they should work; it is not a
  substitute for measuring them. Record a class with
  `python -m src.collect_data --gesture Peace` and it becomes real data.

---

## Quick start

`mediapipe` pins `protobuf < 5` while `tensorflow` needs `protobuf >= 5.28`, so
the two cannot share an environment. This project doesn't need TensorFlow — the
deep-learning notebook runs on Kaggle:

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows;  source .venv/bin/activate elsewhere
pip install -r requirements.txt
```

```bash
python -m src.download_data       # fetch the real recordings (~3.6 MB)
python -m src.build_dataset       # real + synthesised -> 19,644 samples
python -m src.train               # cross-validate, save the best
python -m src.evaluate            # confusion matrix + recall figures
python -m src.validate_synthesis  # reproduce the transfer measurement
```

### Desktop GUI — live webcam

```bash
python gui_app.py
```

CustomTkinter window with the live feed, both hand skeletons drawn on top, a
detected-hand counter, an adjustable confidence threshold and an FPS readout.
Sixteen static confidence bars would not fit, so six rows are relabelled each
frame with whichever gestures currently rank highest. Capture runs on a worker
thread and hands frames to the Tk main loop through a one-slot buffer, so a slow
repaint never backs up the camera. Predictions are majority-voted over the last
5 frames to stop single-frame flicker.

### Web UI

```bash
streamlit run app.py
```

### Record your own

```bash
python -m src.collect_data --gesture Peace
```

Hold SPACE to record, `n`/`p` to change gesture, `d` to discard a class. It
knows how many hands each sign needs and refuses to record until it sees them.
Re-run `build_dataset` and `train` and that class is now backed by your data.

---

## Deep-learning track (Kaggle GPU)

[`notebooks/kaggle_sign_language_cnn.ipynb`](notebooks/kaggle_sign_language_cnn.ipynb)
trains a CNN on **Sign Language MNIST** (27,455 images, 24 static ASL letters) —
the image-based counterpart to the landmark model here.

1. open on [kaggle.com/code](https://www.kaggle.com/code), **Add Input** →
   `datamunge/sign-language-mnist`
2. **Settings → Accelerator → GPU T4 x2** → Run All

---

## Project layout

```
01-hand-gesture-recognition/
├── app.py                    # Streamlit web UI
├── gui_app.py                # CustomTkinter desktop GUI (live webcam)
├── data/
│   ├── raw/keypoint.csv      # 4,787 real recordings
│   ├── raw/recorded/         # anything you record yourself
│   └── gesture_dataset.npz   # assembled 16-class set (19,644 x 88)
├── models/gesture_classifier.joblib
├── notebooks/kaggle_sign_language_cnn.ipynb
├── reports/                  # metrics.json, confusion matrix, recall chart
└── src/
    ├── config.py             # paths + hyper-parameters
    ├── gestures.py           # the 16-gesture vocabulary
    ├── handframe.py          # palm-frame decomposition, finger geometry
    ├── synth.py              # pose-grafting sample generation
    ├── landmarks.py          # MediaPipe wrapper + the 88-dim encoding
    ├── build_dataset.py      # real + synthesised -> training set
    ├── dataset.py            # loading and stratified splitting
    ├── train.py              # cross-validate 4 models, save the best
    ├── evaluate.py           # confusion matrix + figures
    ├── validate_synthesis.py # the synthesis→real transfer measurement
    ├── collect_data.py       # record your own gestures
    └── download_data.py
```

## Tech stack

Python · MediaPipe · OpenCV · scikit-learn · NumPy · CustomTkinter · Streamlit ·
TensorFlow/Keras (Kaggle notebook) · Matplotlib · seaborn

## Dataset

Real hand landmark recordings from
[kinivi/hand-gesture-recognition-mediapipe](https://github.com/kinivi/hand-gesture-recognition-mediapipe)
(Apache-2.0). The other classes are assembled from those recordings as described
above.

## License

MIT — see [LICENSE](LICENSE).
