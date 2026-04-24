import os

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import HTMLResponse
from tensorflow.keras.models import load_model

from app.utils import decode_prediction, load_class_labels, preprocess_image_bytes


BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_PATH = os.path.join(BASE_DIR, "..", "model", "plant_model.h5")
LABELS_PATH = os.path.join(BASE_DIR, "..", "model", "class_indices.json")

app = FastAPI()

# Simple in-memory cache for faster repeated predictions
_model = None
_class_labels = None


def get_model_and_labels():
    global _model, _class_labels

    if _model is None:
        if not os.path.exists(MODEL_PATH):
            raise FileNotFoundError(f"Model file missing: {MODEL_PATH}. Train the model first.")
        _model = load_model(MODEL_PATH)

    if _class_labels is None:
        if not os.path.exists(LABELS_PATH):
            raise FileNotFoundError(f"Class labels file missing: {LABELS_PATH}. Run training first.")
        _class_labels = load_class_labels(LABELS_PATH)

    return _model, _class_labels


@app.get("/")
def root():
    return HTMLResponse(
        content="""
<!doctype html>
<html>
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Plant Disease Detector</title>
  <style>
    body {
      font-family: Arial, sans-serif;
      background: #f5f7fb;
      margin: 0;
      padding: 24px;
      color: #1f2937;
    }
    .card {
      max-width: 560px;
      margin: 30px auto;
      background: #ffffff;
      border-radius: 12px;
      box-shadow: 0 8px 24px rgba(0, 0, 0, 0.08);
      padding: 24px;
    }
    h1 { margin: 0 0 8px; font-size: 24px; }
    p { margin: 0 0 16px; color: #4b5563; }
    input[type=file] { margin: 12px 0; width: 100%; }
    button {
      border: none;
      background: #16a34a;
      color: white;
      font-weight: 600;
      padding: 10px 16px;
      border-radius: 8px;
      cursor: pointer;
    }
    button:hover { background: #15803d; }
    .result, .error {
      margin-top: 16px;
      padding: 12px;
      border-radius: 8px;
      display: none;
    }
    .result { background: #ecfdf3; color: #166534; }
    .error { background: #fef2f2; color: #991b1b; }
    .preview {
      margin-top: 12px;
      max-width: 100%;
      border-radius: 8px;
      border: 1px solid #e5e7eb;
      display: none;
    }
  </style>
</head>
<body>
  <div class="card">
    <h1>Plant Disease Detector</h1>
    <p>Upload a leaf image to get disease prediction.</p>

    <form id="predictForm">
      <input id="fileInput" type="file" name="file" accept="image/*" required />
      <button type="submit">Predict</button>
    </form>

    <img id="preview" class="preview" alt="Uploaded leaf preview" />
    <div id="result" class="result"></div>
    <div id="error" class="error"></div>
  </div>

  <script>
    const form = document.getElementById("predictForm");
    const fileInput = document.getElementById("fileInput");
    const resultBox = document.getElementById("result");
    const errorBox = document.getElementById("error");
    const preview = document.getElementById("preview");

    fileInput.addEventListener("change", () => {
      const file = fileInput.files[0];
      if (!file) {
        preview.style.display = "none";
        return;
      }
      preview.src = URL.createObjectURL(file);
      preview.style.display = "block";
    });

    form.addEventListener("submit", async (event) => {
      event.preventDefault();
      resultBox.style.display = "none";
      errorBox.style.display = "none";

      const file = fileInput.files[0];
      if (!file) {
        errorBox.textContent = "Please select an image first.";
        errorBox.style.display = "block";
        return;
      }

      const formData = new FormData();
      formData.append("file", file);

      try {
        const response = await fetch("/predict", {
          method: "POST",
          body: formData
        });
        const data = await response.json();

        if (!response.ok) {
          throw new Error(data.detail || "Prediction failed.");
        }

        resultBox.innerHTML =
          `<strong>Prediction:</strong> ${data.predicted_label}<br>` +
          `<strong>Confidence:</strong> ${(data.confidence * 100).toFixed(2)}%`;
        resultBox.style.display = "block";
      } catch (error) {
        errorBox.textContent = error.message;
        errorBox.style.display = "block";
      }
    });
  </script>
</body>
</html>
        """.strip()
    )


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    """
    Predict disease class from an uploaded plant leaf image.
    """
    if file.content_type is None or not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="Invalid file type. Please upload an image.")

    try:
        image_bytes = await file.read()
        image_tensor = preprocess_image_bytes(image_bytes)
        model, class_labels = get_model_and_labels()

        probabilities = model.predict(image_tensor, verbose=0)
        predicted_label = decode_prediction(probabilities, class_labels)
        confidence = float(probabilities[0].max())

        return {
            "predicted_label": predicted_label,
            "confidence": round(confidence, 4),
        }
    except FileNotFoundError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        # Generic fallback so API returns useful errors for beginners.
        raise HTTPException(status_code=500, detail=f"Prediction failed: {exc}") from exc
