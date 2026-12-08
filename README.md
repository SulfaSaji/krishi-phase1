# Krishi Mithra: paddy leaf check

The Disease/Pest CNN tool of the Crop Health Agent, as a single service.

- **Backend:** FastAPI + Pydantic + ONNX Runtime. Loads the trained model once, answers `POST /api/leaf/predict`.
- **Frontend:** React web app (Vite), mobile-first and tap-first. Works on a phone browser or a laptop.
- **Model:** `disease_classifier_v1/model.onnx` (EfficientNetV2-S, 384 px), 10 paddy classes.

```
Krishimitra/
  disease_classifier_v1/  model.onnx, class_names.json, preprocess.json, temperature.json, metrics, plots (training output, unchanged)
  backend/       FastAPI service, tests, scripts
  frontend/      React app
```

## Run it (Windows PowerShell)

Backend, in one window. Use Python 3.10 or newer.
```powershell
cd Krishimitra\backend
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
uvicorn app.main:app --host 0.0.0.0 --port 8000
```
Wait for `Loaded onnx from ...model.onnx: 10 classes, input (1, 3, 384, 384), temperature 0.589`. Then open http://localhost:8000/health: it should say `"model_loaded": true`. http://localhost:8000/docs lets you try the API with a photo.

Frontend, in a second window:
```powershell
cd Krishimitra\frontend
npm install
npm run dev
```
Open http://localhost:5173. To try it on a phone, connect the phone to the same Wi-Fi and open `http://<your-computer-ip>:5173` (allow Python and Node through the Windows firewall on private networks). "Take a photo" opens the phone camera.

**One service for a demo or deployment:** run `npm run build` in `frontend`, then start the backend as above. FastAPI serves the built app too, at http://localhost:8000.

## How a photo reaches the model

The server reads `disease_classifier_v1/preprocess.json` and repeats the training transform exactly:

1. Decode, apply the phone's EXIF rotation, convert to RGB.
2. Resize the shorter side to 384 px (bilinear, antialiased), then cut out the centred 384 x 384 square.
3. Scale pixels to 0..1, then `(x - 0.5) / 0.5`, giving -1..1.
4. Send as NCHW float32 to the `image` input. Horizontal-flip TTA is built into the model.
5. Turn the `logits` output into probabilities with `softmax(logits / T)`, where `T = 0.589` comes from `temperature.json` (fitted on the validation set, so a reported 90% is right about 90% of the time).

To ship a new model, drop its folder next to this one and set `MODEL_DIR` (and `ONNX_FILE` if the file is not called `model.onnx`). Nothing in the code is tied to one model's size or normalisation.

## What the model can and cannot do

From `disease_classifier_v1/metrics.json` and `classification_report.txt` (held-out test set, 1514 images):

| | |
|---|---|
| Top-1 accuracy | 97.4% |
| Top-3 accuracy | 99.4% |
| Macro F1 | 0.969 |
| Calibration error (ECE) | 0.005 |
| Weakest classes (recall) | downy mildew 0.90, tungro 0.95, bacterial panicle blight 0.96 |

The previous MobileNetV2 model scored 79.5% top-1 on validation. Test photos come from the same dataset as the training photos, so expect lower accuracy on real field photos taken with different phones and light. The app still always shows the top three candidates, hedges its wording below the high-confidence threshold, and sends low-confidence scans to KVK / Krishi Bhavan.

## Confidence levels

| Top-1 probability | Level | What the app does |
|---|---|---|
| 0.85 or more | high | Names the disease and shows advice |
| 0.60 to 0.85 | medium | "Likely ...", advice marked as general steps, lists the candidates |
| under 0.60 | low | "Not sure yet", no advice, lists the candidates, sends the farmer to an expert |

The percentages never appear in the app (words only), but the API returns them for the Coordinator. The two thresholds are defaults I chose, not measured values. To set them from data, run the model over photos it did not train on:
```powershell
python -m scripts.evaluate E:\path\to\val_dir      # val_dir\<class_id>\*.jpg
```
It prints accuracy per confidence band. Choose `HIGH_CONFIDENCE` where accuracy is one you would trust a farmer with, and set them in `backend/.env` (see `.env.example`).

## API

`POST /api/leaf/predict`: multipart field `file` (JPG or PNG, up to 8 MB). Example response:
```json
{
  "label": "tungro", "disease": "Tungro", "is_healthy": false,
  "confidence": 0.5447, "confidence_level": "low", "needs_expert": true,
  "message": "The scan is not certain. Retake a clearer photo, or show the plant to your local KVK or Krishi Bhavan.",
  "advice": [],
  "predictions": [
    {"rank": 1, "label": "tungro", "name": "Tungro", "confidence": 0.5447, "is_healthy": false},
    {"rank": 2, "label": "bacterial_leaf_blight", "name": "Bacterial Leaf Blight", "confidence": 0.3594, "is_healthy": false},
    {"rank": 3, "label": "brown_spot", "name": "Brown Spot", "confidence": 0.0865, "is_healthy": false}
  ],
  "model_version": "disease_classifier_v1 (onnx)", "inference_ms": 450.0
}
```
Also: `GET /health` and `GET /api/model/info` (classes, preprocessing, temperature, thresholds, test metrics). Errors: 400 unreadable or too small photo, 413 too large, 503 model not loaded.

## Tests
```powershell
cd backend;  python -m tests.test_core                       # core tests, model faked
cd backend;  pip install -r requirements-dev.txt; pytest     # adds the HTTP tests and real-model tests on the sample photos
cd frontend; npm test                                        # 21 tests, no extra installs
```

## Still to do
- `backend/app/data/disease_info.json` holds generic cultural-practice advice I wrote as a placeholder. Replace it with the KAU-sourced treatment table from the architecture.
- This service only runs the CNN. The regional-outbreak check, the case history, and the Coordinator are separate parts of the architecture and are not built here.
