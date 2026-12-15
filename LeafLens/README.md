# LeafLens

LeafLens is a field screening tool for identifying common plant leaf diseases from a single leaf photo. It pairs a MobileNetV3 leaf classifier with a local Ollama model (`llama3.2:1b`) that arranges verified clinic facts into plain, concise field guidance.

**Screening notice:** LeafLens is a screening aid only, not a confirmed diagnosis. Always inspect plants in the field and consult an agronomist before applying treatment.

## Project structure

```text
LeafLens/
├── backend/
│   ├── __init__.py
│   ├── config.py             # Environment configuration (classifier + Ollama)
│   ├── disease_guidance.json # Editable verified crop/disease facts
│   ├── guidance.py           # Loader for disease_guidance.json
│   ├── labels.py             # Readable crop/condition label formatting
│   ├── main.py               # FastAPI app, API endpoints, static frontend mount
│   ├── model_loader.py       # Checkpoint loader, preprocessing, inference
│   ├── ollama_service.py     # Local Ollama /api/chat client and JSON validator
│   ├── requirements.txt      # Pinned Python dependencies
│   ├── validation.py         # Content-based upload validation, EXIF + RGB handling
│   └── tests/
│       └── test_api.py       # Classifier, validation, guidance, and Ollama tests
├── frontend/
│   ├── app.js                # Upload flow, classifier + advice requests, race guard
│   ├── favicon.svg           # Leaf vein + lens icon
│   ├── index.html            # Single-page specimen record interface
│   └── styles.css            # Field instrument layout & typography
├── model/
│   ├── class_names.json      # 38 ordered class names matching training indices
│   └── plant_disease_mobilenet_v3.pth
└── .env.example
```

## Model & guidance design

- **Classifier (`MODEL_PATH`):** `mobilenet_v3_small` (38-class output head) loaded once at startup. Preprocessing applies EXIF orientation, RGB conversion, bilinear resize (`256`), center crop (`224x224`), and ImageNet normalization (`mean=[0.485, 0.456, 0.406]`, `std=[0.229, 0.224, 0.225]`).
- **Local Ollama guidance:** Only the backend communicates with local Ollama (`OLLAMA_URL/api/chat`). Verified facts live in `backend/disease_guidance.json`. Ollama only simplifies and arranges those facts into structured JSON (`What it is`, `Symptoms`, `Prevention`, `Treatment`, `Care`, each `<= 25` words).
- Reviewed Urdu text can be stored in an entry's `urdu` object beside its English facts. Urdu point lists must match the English list lengths and order; missing or mismatched Urdu is omitted and the interface displays the English text with a short note.
- **Guardrails:**
  - Healthy leaf predictions show `Care` tips only.
  - Low-confidence results (below `CONFIDENCE_THRESHOLD`) skip advice and ask for a clearer photo.
  - Labels without an entry in `disease_guidance.json` return a plain note recommending a local agricultural expert.
  - If Ollama is offline, slow, or returns invalid output, the classifier result stays visible and the UI offers **Retry advice**.

## Environment variables

| Variable | Default | Description |
| --- | --- | --- |
| `MODEL_PATH` | `model/plant_disease_mobilenet_v3.pth` | Path to the PyTorch `.pth` checkpoint |
| `CLASS_NAMES_PATH` | `model/class_names.json` | Path to ordered class names (`.json` array or newline-separated `.txt`) |
| `CONFIDENCE_THRESHOLD` | `0.60` | Minimum confidence (`0.0`–`1.0`) before flagging a result as uncertain |
| `GUIDANCE_PATH` | `backend/disease_guidance.json` | Path to the editable disease/care guidance JSON file |
| `OLLAMA_URL` | `http://127.0.0.1:11434` | Local Ollama server base URL |
| `OLLAMA_MODEL` | `llama3.2:1b` | Installed Ollama model tag used for formatting advice |
| `OLLAMA_TIMEOUT` | `30` | Timeout in seconds for Ollama requests |

## Setup & run

1. **Prerequisites:**
   - Python 3.12 (on Windows, ensure the Microsoft Visual C++ Redistributable x64 is installed for PyTorch).
   - [Ollama](https://ollama.com/) running locally with `llama3.2:1b` pulled:

     ```powershell
     ollama pull llama3.2:1b
     ```

2. **Create and activate a virtual environment:**

   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

3. **Install pinned dependencies:**

   ```powershell
   pip install -r backend/requirements.txt
   ```

4. **Run the server (serves both the API and the frontend):**

   ```powershell
   uvicorn backend.main:app --host 127.0.0.1 --port 8000
   ```

   Open `http://127.0.0.1:8000` in your browser.

5. **Run automated tests:**

   ```powershell
   pytest -v backend/tests/test_api.py
   ```

## API reference

### `GET /api/health`

Reports whether the MobileNetV3 checkpoint and class list loaded cleanly at startup.

### `GET /api/health/ollama`

Checks whether local Ollama is reachable (`OLLAMA_URL/api/tags`) and whether `OLLAMA_MODEL` is installed.

**Ready (`200 OK`):**

```json
{
  "status": "ready",
  "ollama_reachable": true,
  "model_installed": true,
  "ollama_url": "http://127.0.0.1:11434",
  "model": "llama3.2:1b",
  "error": null
}
```

### `POST /api/predict`

Accepts a single image in `multipart/form-data` under the `file` field (`JPG`, `JPEG`, `PNG`, `WEBP`, or `BMP`, up to `10 MB`). Validates actual file contents, applies EXIF orientation, converts to RGB, and returns the top 3 predictions.

**Success (`200 OK`):**

```json
{
  "predictions": [
    {
      "rank": 1,
      "raw_label": "Tomato___Early_blight",
      "crop": "Tomato",
      "condition": "Early blight",
      "display_name": "Tomato — Early blight",
      "confidence": 0.88421
    },
    {
      "rank": 2,
      "raw_label": "Tomato___Septoria_leaf_spot",
      "crop": "Tomato",
      "condition": "Septoria leaf spot",
      "display_name": "Tomato — Septoria leaf spot",
      "confidence": 0.08134
    },
    {
      "rank": 3,
      "raw_label": "Tomato___Target_Spot",
      "crop": "Tomato",
      "condition": "Target Spot",
      "display_name": "Tomato — Target Spot",
      "confidence": 0.02105
    }
  ],
  "confidence_threshold": 0.6,
  "is_uncertain": false,
  "uncertainty_note": null,
  "screening_notice": "Screening aid only, not a confirmed diagnosis. Inspect nearby plants and consult an agronomist before treatment.",
  "image": {
    "format": "JPG/JPEG",
    "size_bytes": 184220,
    "width": 1024,
    "height": 768
  }
}
```

**Predict error responses:**

| Status | Condition | Example `detail` |
| --- | --- | --- |
| `400` | Missing `file` field, empty file, or corrupted/truncated image | `"Uploaded file is empty. Please choose a JPG, PNG, WEBP, or BMP leaf photo."` |
| `413` | File exceeds 10 MB or image pixel dimensions exceed safety limit | `"File exceeds the 10 MB size limit."` |
| `415` | Non-image content (even with `.jpg` extension) or unsupported image format (e.g. GIF) | `"Unsupported image format (GIF). Accepted formats: JPG, JPEG, PNG, WEBP, BMP."` |
| `503` | Model checkpoint or class list missing or failed to load | `"Model checkpoint not found at '...'. Place the trained .pth checkpoint there or set MODEL_PATH."` |

### `POST /api/advice`

Accepts JSON with a class label from the classifier's class list and its confidence score:

```json
{
  "label": "Tomato___Early_blight",
  "confidence": 0.88421
}
```

**Success (`200 OK`, disease advice):**

```json
{
  "label": "Tomato___Early_blight",
  "crop": "Tomato",
  "condition": "Early blight",
  "mode": "disease_advice",
  "model": "llama3.2:1b",
  "sections": {
    "what_it_is": "Fungal leaf disease caused by Alternaria solani that survives on plant debris.",
    "symptoms": "Dark brown spots with concentric rings on older lower leaves.",
    "prevention": "Rotate crops, mulch soil, stake stems, and water at ground level.",
    "treatment": "Prune spotted lower leaves carefully and discard away from the bed.",
    "care": "Water evenly at roots and avoid wetting foliage late in the day."
  },
  "message": null
}
```

**Advice error responses:**

| Status | Condition |
| --- | --- |
| `400` | Label is not in the classifier's class list |
| `502` | Ollama returned invalid JSON, >25 words in a section, or unpermitted diagnosis/dosage text |
| `503` | Classifier unavailable, Ollama unreachable, or configured Ollama model missing |
| `504` | Ollama request exceeded `OLLAMA_TIMEOUT` |
