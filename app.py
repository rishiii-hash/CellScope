import base64
import io
import json
import os
import sys
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent
DEBUG_LOG = BASE_DIR / "debug.log"

def debug_print(msg):
    with DEBUG_LOG.open("a") as f:
        f.write(msg + "\n")
        f.flush()


import numpy as np
import tensorflow as tf
from flask import Flask, jsonify, request, send_from_directory
from PIL import Image, ImageOps, UnidentifiedImageError
METRICS_PATH = BASE_DIR / "metrics.json"
MAX_IMAGE_BYTES = 20 * 1024 * 1024

with METRICS_PATH.open(encoding="utf-8") as metrics_file:
    METRICS = json.load(metrics_file)

CLASS_NAMES = METRICS["class_names"]
THRESHOLD = float(METRICS["decision_threshold"])
BENIGN_CLASS = "benign"
MALIGNANT_CLASS = next(name for name in CLASS_NAMES if name != BENIGN_CLASS)

MODEL_OPTIONS = [
    {
        "id": "original",
        "label": "Original model",
        "filename": "colon_histology_model.keras",
    },
    {
        "id": "stain_augmented",
        "label": "Stain-augmented model",
        "filename": "best_stain_model.keras",
    },
]


def prepare_gradcam(model):
    """Prepare a feature extractor and the classifier layers after the backbone."""
    backbone_index = None
    backbone = None
    for index, layer in enumerate(model.layers):
        if isinstance(layer, tf.keras.Model) and any(
            isinstance(inner, tf.keras.layers.Conv2D) for inner in layer.layers
        ):
            backbone_index = index
            backbone = layer

    if backbone is None:
        raise ValueError("Could not find a nested convolutional backbone in this model.")

    convolution_layers = [
        layer for layer in backbone.layers
        if isinstance(layer, tf.keras.layers.Conv2D)
    ]
    if not convolution_layers:
        raise ValueError("The backbone has no Conv2D layer for Grad-CAM.")

    last_convolution = convolution_layers[-1]
    feature_model = tf.keras.Model(
        inputs=backbone.inputs,
        outputs=[last_convolution.output, backbone.output],
        name=f"{backbone.name}_gradcam_features",
    )

    return {
        "model": model,
        "feature_model": feature_model,
        "tail_layers": model.layers[backbone_index + 1 :],
        "last_convolution": last_convolution.name,
    }


def load_model_options():
    loaded = {}
    for option in MODEL_OPTIONS:
        model_path = BASE_DIR / option["filename"]
        if not model_path.is_file():
            continue

        model = tf.keras.models.load_model(model_path, compile=False)
        _, height, width, channels = model.input_shape
        if channels != 3 or height is None or width is None:
            raise ValueError(f"Expected a fixed RGB model input, got {model.input_shape}.")

        cam_components = None
        cam_error = None
        try:
            cam_components = prepare_gradcam(model)
        except Exception as error:
            cam_error = str(error)

        loaded[option["id"]] = {
            **option,
            "path": model_path,
            "model": model,
            "cam": cam_components,
            "cam_error": cam_error,
            "height": int(height),
            "width": int(width),
            "channels": int(channels),
            "size_bytes": model_path.stat().st_size,
        }

    if not loaded:
        expected = ", ".join(option["filename"] for option in MODEL_OPTIONS)
        raise FileNotFoundError(f"Place at least one model beside app.py: {expected}")
    return loaded


MODELS = load_model_options()
DEFAULT_MODEL_ID = "original" if "original" in MODELS else next(iter(MODELS))

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = MAX_IMAGE_BYTES


def make_gradcam_overlay(image, model_info):
    """Return a predicted class score and a polished color overlay as a data URL."""
    cam = model_info["cam"]
    if cam is None:
        raise ValueError(model_info["cam_error"] or "Grad-CAM is unavailable for this model.")

    model = cam["model"]
    model_input = np.expand_dims(np.asarray(image, dtype=np.float32), axis=0)

    with tf.GradientTape() as tape:
        conv_activations, backbone_features = cam["feature_model"](
            model_input, training=False
        )
        tape.watch(conv_activations)

        head_output = backbone_features
        for layer in cam["tail_layers"]:
            if isinstance(layer, tf.keras.layers.Dropout):
                head_output = layer(head_output, training=False)
            else:
                head_output = layer(head_output)

        probability_benign_tensor = tf.reshape(head_output, (-1,))[0]
        probability_benign = float(probability_benign_tensor.numpy())
        predicted_class_index = 1 if probability_benign >= THRESHOLD else 0
        target_score = (
            probability_benign_tensor
            if predicted_class_index == 1
            else 1.0 - probability_benign_tensor
        )

    gradients = tape.gradient(target_score, conv_activations)
    if gradients is None:
        raise RuntimeError("Grad-CAM gradients could not be calculated.")

    channel_weights = tf.reduce_mean(gradients, axis=(1, 2), keepdims=True)
    heatmap = tf.reduce_sum(channel_weights * conv_activations, axis=-1)
    heatmap = tf.nn.relu(heatmap)[0]
    heatmap = tf.image.resize(
        heatmap[..., tf.newaxis][tf.newaxis, ...],
        (model_info["height"], model_info["width"]),
        method="bilinear",
    )[0, ..., 0]
    heatmap = tf.math.divide_no_nan(heatmap, tf.reduce_max(heatmap))
    heatmap = np.clip(heatmap.numpy(), 0.0, 1.0)

    # A restrained navy-to-teal-to-gold-to-coral palette keeps the tissue visible.
    stops = np.array(
        [
            [24, 39, 57],
            [36, 116, 108],
            [214, 187, 91],
            [225, 104, 79],
        ],
        dtype=np.float32,
    )
    anchors = np.linspace(0.0, 1.0, len(stops))
    heat_colors = np.stack(
        [np.interp(heatmap, anchors, stops[:, channel]) for channel in range(3)],
        axis=-1,
    )

    base_pixels = np.asarray(image.convert("RGB"), dtype=np.float32)
    alpha = (0.08 + 0.48 * np.power(heatmap, 0.85))[..., np.newaxis]
    overlay_pixels = np.clip(
        base_pixels * (1.0 - alpha) + heat_colors * alpha, 0, 255
    ).astype(np.uint8)
    overlay = Image.fromarray(overlay_pixels, mode="RGB")

    buffer = io.BytesIO()
    overlay.save(buffer, format="PNG", optimize=True)
    overlay_data = base64.b64encode(buffer.getvalue()).decode("ascii")
    return probability_benign, f"data:image/png;base64,{overlay_data}", cam["last_convolution"]


@app.get("/")
def index():
    return send_from_directory(BASE_DIR, "index.html")


@app.get("/logo-options")
def logo_options():
    return send_from_directory(BASE_DIR, "logo-options.html")


@app.get("/themes")
def themes():
    return send_from_directory(BASE_DIR, "themes.html")


@app.get("/fonts")
def fonts():
    return send_from_directory(BASE_DIR, "fonts.html")


@app.get("/api/health")
def health():
    return jsonify(
        {
            "status": "ready",
            "default_model": DEFAULT_MODEL_ID,
            "models": [
                {
                    "id": model_id,
                    "label": info["label"],
                    "filename": info["filename"],
                    "input_shape": [info["height"], info["width"], info["channels"]],
                    "size_bytes": info["size_bytes"],
                    "gradcam_available": info["cam"] is not None,
                }
                for model_id, info in MODELS.items()
            ],
            "classes": CLASS_NAMES,
            "threshold": THRESHOLD,
        }
    )


@app.errorhandler(413)
def image_too_large(_error):
    return jsonify({"error": "Image is larger than the 20 MB upload limit."}), 413


@app.post("/api/predict")
def predict():
    debug_print("DEBUG: predict() called")
    uploaded_image = request.files.get("image")
    if uploaded_image is None or not uploaded_image.filename:
        return jsonify({"error": "Choose an image to analyze."}), 400

    model_id = request.form.get("model", DEFAULT_MODEL_ID)
    model_info = MODELS.get(model_id)
    if model_info is None:
        return jsonify({"error": "Choose an available model."}), 400

    try:
        with Image.open(uploaded_image.stream) as source:
            image = ImageOps.exif_transpose(source).convert("RGB").resize(
                (model_info["width"], model_info["height"]), Image.Resampling.BILINEAR
            )
    except (UnidentifiedImageError, OSError, ValueError):
        return jsonify({"error": "The uploaded file is not a readable image."}), 400

    try:
        probability_benign, gradcam_overlay, gradcam_layer = make_gradcam_overlay(
            image, model_info
        )
        gradcam_note = None
        debug_print(f"DEBUG: Grad-CAM succeeded, overlay length: {len(gradcam_overlay) if gradcam_overlay else 0}")
    except Exception as error:
        app.logger.exception("Grad-CAM generation failed for %s", model_info["filename"])
        scores = model_info["model"](
            np.expand_dims(np.asarray(image, dtype=np.float32), axis=0),
            training=False,
        ).numpy().reshape(-1)
        probability_benign = float(scores[0])
        gradcam_overlay = None
        gradcam_layer = None
        gradcam_note = "Prediction is available, but Grad-CAM could not be generated."
        debug_print(f"DEBUG: Grad-CAM failed: {error}")

    label = BENIGN_CLASS if probability_benign >= THRESHOLD else MALIGNANT_CLASS
    response_data = {
        "label": label,
        "probability_benign": probability_benign,
        "probability_adenocarcinoma": 1.0 - probability_benign,
        "threshold": THRESHOLD,
        "model_id": model_id,
        "model_label": model_info["label"],
        "model_filename": model_info["filename"],
        "gradcam_overlay": gradcam_overlay,
        "gradcam_layer": gradcam_layer,
        "gradcam_note": gradcam_note,
    }
    debug_print(f"DEBUG: Response keys: {list(response_data.keys())}")
    return jsonify(response_data)


if __name__ == "__main__":
    host = os.environ.get("HOST", "0.0.0.0")
    port = int(os.environ.get("PORT", "8000"))
    app.run(host=host, port=port, debug=False)
