"""Convert the Kaggle-trained Sign Language CNN to ONNX for live use.

    # from an environment that HAS TensorFlow (not the mediapipe one)
    python scripts/export_asl_onnx.py

Why this exists: mediapipe pins protobuf<5 and TensorFlow needs protobuf>=5.28,
so they cannot share an environment. Live ASL recognition needs both — mediapipe
to locate the hand and the CNN to read it. Converting once to ONNX lets
`onnxruntime` run the model inside the mediapipe environment.

Two details that matter:

1. The training-time augmentation layer is stripped first. It is a no-op at
   inference, but tf2onnx traces its random-rotation ops into the graph, which
   makes the exported model non-deterministic — and onnxruntime cannot load it
   at all, since it has no kernel for StatelessRandomUniformV2.
2. The exported graph is checked against the original Keras outputs before it
   is accepted, so a silently wrong conversion cannot slip through.
"""
from __future__ import annotations

import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
KERAS_MODEL = ROOT / "models" / "sign_language_cnn.keras"
ONNX_MODEL = ROOT / "models" / "sign_language_cnn.onnx"
TOLERANCE = 1e-5


def main() -> None:
    if not KERAS_MODEL.exists():
        raise SystemExit(
            f"{KERAS_MODEL} not found. Train it with "
            f"notebooks/kaggle_sign_language_cnn.ipynb and download the .keras "
            f"file into models/."
        )

    try:
        import tensorflow as tf
    except Exception as exc:
        raise SystemExit(
            f"TensorFlow is required to convert ({exc.__class__.__name__}: {exc}).\n"
            f"Run this from an environment that has it — mediapipe's cannot."
        )

    print(f"loading {KERAS_MODEL.name}")
    model = tf.keras.models.load_model(KERAS_MODEL, compile=False)

    # ---- strip the augmentation block -----------------------------------
    skip = 1
    if model.layers[1].__class__.__name__ == "Sequential":
        skip = 2
        print("stripping the augmentation layer (inference no-op, but tf2onnx "
              "would trace its RNG ops into the graph)")
    inputs = tf.keras.Input(shape=model.input_shape[1:], name="image")
    x = inputs
    for layer in model.layers[skip:]:
        x = layer(x)
    clean = tf.keras.Model(inputs, x, name="sign_language_cnn_inference")

    rng = np.random.default_rng(0)
    probe = rng.random((8, *model.input_shape[1:])).astype("float32")
    reference = model.predict(probe, verbose=0)
    stripped = clean.predict(probe, verbose=0)
    drift = float(np.abs(stripped - reference).max())
    print(f"stripped model vs original: max abs diff {drift:.2e}")
    if drift > TOLERANCE:
        raise SystemExit("stripping changed the outputs; aborting")

    # ---- export and convert ---------------------------------------------
    tmp = Path(tempfile.mkdtemp(prefix="asl_onnx_"))
    try:
        saved = tmp / "saved"
        clean.export(saved)
        print("converting to ONNX ...")
        result = subprocess.run(
            [sys.executable, "-m", "tf2onnx.convert", "--saved-model", str(saved),
             "--output", str(ONNX_MODEL), "--opset", "15"],
            capture_output=True, text=True)
        if result.returncode != 0:
            print(result.stdout[-2000:], result.stderr[-2000:])
            raise SystemExit("tf2onnx failed. pip install tf2onnx onnx")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    # ---- verify the converted graph --------------------------------------
    try:
        import onnxruntime as ort
    except ImportError:
        print(f"\nwrote {ONNX_MODEL} but onnxruntime is not installed here, so "
              f"it was not verified. Check it from the mediapipe environment.")
        return

    sess = ort.InferenceSession(str(ONNX_MODEL), providers=["CPUExecutionProvider"])
    name = sess.get_inputs()[0].name
    onnx_out = sess.run(None, {name: probe})[0]
    again = sess.run(None, {name: probe})[0]

    diff = float(np.abs(onnx_out - reference).max())
    print(f"ONNX vs Keras   : max abs diff {diff:.2e}")
    print(f"deterministic   : {np.array_equal(onnx_out, again)}")
    print(f"argmax agreement: {int((onnx_out.argmax(1) == reference.argmax(1)).sum())}"
          f"/{len(probe)}")
    if diff > TOLERANCE:
        raise SystemExit("ONNX outputs differ from Keras; not usable")

    size = ONNX_MODEL.stat().st_size / 1e6
    print(f"\nwrote {ONNX_MODEL.relative_to(ROOT)} ({size:.2f} MB) — verified")
    print("live ASL letters are now available in python gui_app.py")


if __name__ == "__main__":
    main()
