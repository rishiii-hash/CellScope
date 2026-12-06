# Cellscope

Cellscope is a local browser interface for reviewing colon histology images with the provided Keras classifier. It runs on the same computer as the model; it is not a publicly hosted service.

> **Research use only.** This model is not validated for diagnosis or treatment decisions. Its strong scores on the supplied test set do not establish clinical performance. In one manual check, an image described by Wikimedia Commons as normal colon tissue was classified as adenocarcinoma with 90.7% reported confidence. Treat predictions as experimental and consult a qualified pathologist for medical interpretation.

## Start the application

The model, `metrics.json`, and `app.py` should remain together in this folder. Python 3.12 is the tested runtime.

In PowerShell, from this folder:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
$env:HOST = "0.0.0.0"
$env:PORT = "8000"
python app.py
```

Open <http://127.0.0.1:8000/> on this machine, or <http://<your-local-ip>:8000/> from another device on the same network. The first start loads the 29.1 MB model and may take a little while. Keep the terminal running while using the site. Press `Ctrl+C` there to stop it.

The Flask development server now binds to `0.0.0.0` by default so it can be reached from other devices on the same network or behind a reverse proxy, while still allowing an explicit `HOST` override. Making the app publicly accessible on the internet still requires a separately deployed and secured server or platform.

## Interface

- **Review:** choose or drag in a JPG, PNG, or WEBP image, preview it locally, and request a prediction. Uploads are limited to 20 MB.
- **Cases:** view prediction summaries for the current browser tab. The image and its filename are not retained.
- **Model:** view the model input, class mapping, threshold, and supplied evaluation metrics.
- **Activity:** view recent actions for the current browser tab.
- **Settings:** turn case-summary history on or off, or clear it.
- **Service status:** the header and sidebar report whether the local model service is ready.

Case summaries and activity are kept in browser `sessionStorage`; they are not saved by the Flask server and are scoped to the browser tab. Disabling case history clears saved summaries. Uploaded image pixels are sent to the local inference endpoint only for prediction.

## Inference API

The interface and API are served from the same origin.

### `GET /api/health`

Returns service readiness, model filename, input shape, class names, and decision threshold.

### `POST /api/predict`

Send `multipart/form-data` with an image file in the `image` field. The server converts it to RGB, resizes it to the model's input dimensions using bilinear resampling, and passes 0–255 pixel values to the model. The model includes its own input rescaling.

Successful response:

```json
{
  "label": "benign",
  "probability_benign": 0.91,
  "probability_adenocarcinoma": 0.09,
  "threshold": 0.5
}
```

The output label is `benign` when the sigmoid score for the benign class is at least the configured threshold; otherwise it is `adenocarcinoma`. Invalid images return HTTP 400. Files larger than 20 MB return HTTP 413.

## Model and supplied evaluation

- **Artifact:** `colon_histology_model.keras` (about 29.1 MB)
- **Architecture:** EfficientNetB0 backbone with one sigmoid output
- **Input:** 224 × 224 RGB
- **Classes:** `adenocarcinoma`, `benign`
- **Threshold:** 0.50
- **Held-out test set:** 1,500 images, 750 per class
- **Test accuracy:** 99.8667% (1,498 / 1,500)
- **ROC-AUC:** 0.9999929
- **Confusion matrix in `metrics.json`:** `[[750, 0], [2, 748]]`, with class order `adenocarcinoma`, `benign`

These figures are copied from the supplied `metrics.json`; they are not independently reproduced by the application. Images from other sources or at different magnifications may not match the model's evaluation distribution.

## Files

- `app.py` — Flask UI server and Keras inference API
- `index.html` — responsive interface and client-side interactions
- `colon_histology_model.keras` — trained classifier
- `metrics.json` — evaluation summary and class metadata
- `test_predictions.csv` — per-image predictions from the supplied evaluation
- `requirements.txt` — pinned Python dependencies