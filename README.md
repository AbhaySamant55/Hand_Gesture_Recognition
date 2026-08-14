# ✋ Hand Gesture Recognition

Real-time recognition of **17 hand gestures — 12 one-handed and 5 two-handed** —
from a webcam, built on **MediaPipe hand landmarks** instead of raw pixels.
Ships with a desktop GUI, a web UI, a recording tool, and a Kaggle GPU notebook.

**Test accuracy: 92.60%** (macro-F1 0.9282) over 18 classes — the 17 gestures
plus a **No Gesture** class, so an idle hand is not forced into a real sign.

---

## The gesture vocabulary

![The 17 gestures](assets/gesture-vocabulary.png)

| Gesture | Hands | Data | Description |
|---|---|---|---|
| Open Palm | 1 | recorded | All five fingers extended |
| Fist | 1 | recorded | Fingers curled, thumb not vertical |
| Point | 1 | recorded | Index extended |
| OK | 1 | recorded | Thumb and index form a ring |
| Thumbs Up | 1 | synthesised | Fist with the thumb clear of it, pointing up |
| Thumbs Down | 1 | synthesised | The same shape, inverted |
| Peace | 1 | synthesised | Index and middle in a V |
| Rock On | 1 | synthesised | Index and little finger extended |
| Call Me | 1 | synthesised | Thumb and little finger extended |
| Three | 1 | synthesised | Index, middle and ring extended |
| Four | 1 | synthesised | Four fingers extended, thumb folded in |
| Gun | 1 | synthesised | Thumb up, index forward |
| **Prayer** | **2** | synthesised | Palms pressed together, fingers up |
| **Heart** | **2** | synthesised | Two curved hands forming a heart |
| **Time Out** | **2** | synthesised | Flat hand across an upright one, a T |
| **Frame** | **2** | synthesised | Two L-shapes framing a rectangle |
| **Cross** | **2** | synthesised | Two pointing hands crossed into an X |
| *No Gesture* | 1 | synthesised | A visible but idle hand — the negative class |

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

Recording 17 gestures by hand is hours of work. Writing a hand model from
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

## Two bugs this process caught, and one wrong turn

### Thumbs Up read as Call Me

Live on a webcam, a thumbs-up was being called Call Me. Those two differ by
**exactly one finger** — the little finger — and Call Me was synthesised while
Thumbs Up was not, so the model had learned the difference between two *data
sources* rather than between two hands.

Four ways of measuring "is this finger extended?" were scored against the real
recordings by how cleanly they separate the two states (AUC, 0.5 = useless):

| finger | wrist_dist | ratio | curl_angle | tip_vs_pip |
|---|---|---|---|---|
| index | **0.9917** | 0.9757 | 0.9666 | 0.9444 |
| middle | **0.9878** | 0.9652 | 0.9544 | 0.9216 |
| ring | **0.9803** | 0.9758 | 0.9586 | 0.9328 |
| pinky | 0.9787 | **0.9788** | 0.9633 | 0.9214 |

The little finger is detectable at ~96%, so the distinction was always
measurable — the classifier simply had no clean data teaching it. That is what
`src/rules.py` is for (below).

### The wrong turn: Fist read as Thumbs Up

The first fix assumed a recorded fist whose thumb points upward *is* a
thumbs-up, and split the recordings on thumb orientation. That was wrong, and
measuring it said so:

| | thumb protrusion |
|---|---|
| Point (thumb tucked) | 0.360 |
| **Fist, thumb pointing up** | **0.603** |
| **Fist, any other rotation** | **0.718** |
| Open palm (thumb spread) | 1.651 |

The thumb-up fists have *lower* protrusion than ordinary fists — effect size
0.42. They are not thumbs-up at all, just fists that happen to be rotated. The
shipped recordings contain **no genuine thumbs-up**, and splitting on rotation
turned every fist into one.

Orientation was never the discriminator. **Protrusion** is: how far the thumb
stands clear of the curled fingers. A fist rotated thumb-upward is still a fist
because the thumb has not moved relative to the hand. `Fist` now requires
protrusion below 0.95 and `Thumbs Up` above it, with the threshold sitting
between the measured 0.72 and 1.65.

---

## The geometric classifier

Because 12 of the 18 classes are synthesised, the learned model inherits their
distribution — which is what produced the misreads above. `src/rules.py`
therefore **measures** the hand instead of learning it, and is what the GUI uses
by default:

```
landmarks -> per-finger extended/curled scores + orientation + thumb protrusion
          -> score every gesture definition -> ranked list
```

Nothing is trained, so nothing can be distorted by synthetic data, and every
decision is inspectable — `explain()` reports exactly which finger disagreed.
Every threshold was calibrated against the 4,787 real recordings.

On those recordings:

| Recorded gesture | Correct |
|---|---|
| Open Palm | 96.7% |
| OK | 94.7% |
| Fist | 90.0% |
| Point | 87.7% |
| **Overall** | **92.2%** |

and on the specific failures: real fists now read as Fist 94.6% of the time,
with only 1.9% leaking to Thumbs Up and 1.3% to Call Me.

The thumb remains the weakest signal — none of the extension metrics exceed
AUC 0.79 for it, because it does not fold like the other fingers. Gestures
separated *only* by the thumb are correspondingly less certain, which is why
`Gun` is distinguished from `Point` by the **thumb-to-index angle** instead.

The **Geometric** switch in the GUI toggles between this and the learned model.

---

## Results

Five-fold cross-validated on the training split; the winner is saved.

| Model | CV accuracy | Test accuracy | Macro F1 |
|---|---|---|---|
| Logistic Regression | 0.7074 | 0.7073 | 0.7189 |
| Random Forest | 0.8600 | 0.8624 | 0.8655 |
| SVM (RBF) | 0.8874 | 0.8954 | 0.8970 |
| **MLP (scikit-learn)** ← saved | **0.9142** | **0.9260** | **0.9282** |

Eighteen classes are a far harder problem than the original four, where every
model cleared 99%. Logistic regression falls to 0.71 and the gap between a
linear boundary and a small neural net opens to 22 points — the classes are no
longer separable by a hyperplane in the raw feature space.

Per-class F1 on the held-out test set:

| Gesture | F1 | | Gesture | F1 |
|---|---|---|---|---|
| OK | 1.0000 | | Thumbs Down | 0.9470 |
| Time Out | 1.0000 | | Rock On | 0.9324 |
| Prayer | 0.9946 | | Gun | 0.8959 |
| Frame | 0.9928 | | Peace | 0.8679 |
| Open Palm | 0.9869 | | Call Me | 0.8657 |
| Fist | 0.9842 | | Four | 0.8651 |
| Point | 0.9800 | | Thumbs Up | 0.8636 |
| Cross | 0.9749 | | Three | 0.8508 |
| Heart | 0.9715 | | No Gesture | 0.7333 |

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
python -m src.build_dataset       # real + synthesised -> 24,387 samples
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

## ASL letters — the second track

![The ASL alphabet](assets/asl-alphabet.png)

A separate model reads the **24 static letters of the ASL alphabet**. Note the
motion arrows on **J** and **Z** in the chart above: both letters are *defined*
by movement — J traces a hook, Z a zigzag — so no single frame can represent
them, and every still-image model excludes them. That is why the count is 24
and not 26.

Two implementations are provided, and the second exists because the first does
not survive contact with a webcam:

| | Sign Language MNIST CNN | Landmark classifier |
|---|---|---|
| Notebook | `kaggle_sign_language_cnn.ipynb` | `kaggle_asl_landmarks.ipynb` |
| Input | 28×28 grey pixels | 21 hand joints |
| Reported accuracy | 99.9% | measured against a *different photographer* |
| Live behaviour | poor | the one to use |

**That 99.9% is misleading, and worth understanding.** Sign Language MNIST was
generated from roughly 1,700 photographs by cropping and augmenting them, so
its train and test splits are augmented copies of the same source images — the
figure measures memorisation of one photo session. At 28×28 the network also has
little to go on but brightness: feeding it a flat bright image returns "H" with
98% confidence, which is exactly what a washed-out webcam crop looks like.

The landmark version applies the same fix that makes the gesture model work —
classify joint positions, which carry no skin tone, sleeve or lighting
information — and reports a cross-photographer score instead. Expect a lower
headline number and prefer it.

`M`, `N`, `S`, `T` and `E` remain the weak letters either way: all are a fist
with the thumb in slightly different places, so the fingers occlude one another
and 2D joint estimates get unreliable.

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
│   └── gesture_dataset.npz   # assembled 18-class set (24,387 x 88)
├── assets/                   # gesture and ASL reference charts
├── models/
│   ├── gesture_classifier.joblib
│   └── sign_language_cnn.onnx   # ASL CNN, converted for onnxruntime
├── notebooks/
│   ├── kaggle_sign_language_cnn.ipynb    # ASL letters from pixels
│   ├── kaggle_asl_landmarks.ipynb        # ASL letters from landmarks
│   └── kaggle_real_landmarks_hagrid.ipynb# real landmarks for the gestures
├── reports/                  # metrics.json, confusion matrix, recall chart
├── scripts/export_asl_onnx.py
└── src/
    ├── config.py             # paths + hyper-parameters
    ├── gestures.py           # the gesture vocabulary and its definitions
    ├── handframe.py          # palm-frame decomposition, finger geometry
    ├── rules.py              # the geometric classifier (GUI default)
    ├── synth.py              # pose-grafting sample generation
    ├── landmarks.py          # MediaPipe wrapper + the 88-dim encoding
    ├── asl.py                # ASL letters: landmark model, ONNX CNN fallback
    ├── build_dataset.py      # real + synthesised -> training set
    ├── use_real_landmarks.py # import HaGRID landmarks over the synthetic data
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
