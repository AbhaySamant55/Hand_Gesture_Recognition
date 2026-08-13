"""Central paths and hyper-parameters for the hand gesture recognition project."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"

KEYPOINT_CSV = RAW_DIR / "keypoint.csv"
LABELS_CSV = RAW_DIR / "gesture_labels.csv"

MODEL_PATH = MODELS_DIR / "gesture_classifier.joblib"
KERAS_MODEL_PATH = MODELS_DIR / "gesture_mlp.keras"
METRICS_PATH = REPORTS_DIR / "metrics.json"
CONFUSION_PATH = REPORTS_DIR / "confusion_matrix.png"

# MediaPipe Hands
MAX_NUM_HANDS = 1
MIN_DETECTION_CONFIDENCE = 0.7
MIN_TRACKING_CONFIDENCE = 0.5

# 21 landmarks x (x, y)
NUM_LANDMARKS = 21
NUM_FEATURES = NUM_LANDMARKS * 2

RANDOM_STATE = 42
TEST_SIZE = 0.2

for _d in (MODELS_DIR, REPORTS_DIR, RAW_DIR):
    _d.mkdir(parents=True, exist_ok=True)


def load_labels() -> list[str]:
    """Gesture class names, ordered by their integer id."""
    if LABELS_CSV.exists():
        text = LABELS_CSV.read_text(encoding="utf-8-sig")
        return [ln.strip() for ln in text.splitlines() if ln.strip()]
    return ["Open", "Close", "Pointer", "OK"]
