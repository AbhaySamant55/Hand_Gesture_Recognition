"""Central paths and hyper-parameters for the hand gesture recognition project."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"

KEYPOINT_CSV = RAW_DIR / "keypoint.csv"          # 4,787 real single-hand captures
LABELS_CSV = RAW_DIR / "gesture_labels.csv"
DATASET_NPZ = DATA_DIR / "gesture_dataset.npz"   # real + synthesised, 16 classes

MODEL_PATH = MODELS_DIR / "gesture_classifier.joblib"
KERAS_MODEL_PATH = MODELS_DIR / "gesture_mlp.keras"
METRICS_PATH = REPORTS_DIR / "metrics.json"
CONFUSION_PATH = REPORTS_DIR / "confusion_matrix.png"

# MediaPipe Hands — two, so the two-handed signs can be seen at all
MAX_NUM_HANDS = 2
MIN_DETECTION_CONFIDENCE = 0.7
MIN_TRACKING_CONFIDENCE = 0.5

# 21 landmarks x (x, y)
NUM_LANDMARKS = 21
PER_HAND_FEATURES = NUM_LANDMARKS * 2            # 42
# two hands, plus a presence flag, a relative offset (x, y) and a scale ratio
NUM_FEATURES = PER_HAND_FEATURES * 2 + 4         # 88

SAMPLES_PER_SYNTHETIC_CLASS = 1400

RANDOM_STATE = 42
TEST_SIZE = 0.2

for _d in (MODELS_DIR, REPORTS_DIR, RAW_DIR):
    _d.mkdir(parents=True, exist_ok=True)


def load_labels() -> list[str]:
    """Gesture class names, ordered by their integer id."""
    from .gestures import GESTURE_NAMES
    return list(GESTURE_NAMES)
