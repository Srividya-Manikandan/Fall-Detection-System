"""
Fall Detection API - Backend Server
====================================
How this works:
  1. FastAPI starts and loads both ML models into memory.
  2. POST /predict accepts an image and runs two independent predictions:
       - VGGNet  : Resizes image to 224x224, normalises and runs through CNN.
       - Gradient Boosting: Extracts HOG (Histogram of Oriented Gradients)
                   features using OpenCV — identical pipeline to training.
  3. An ensemble layer resolves agreement/disagreement into a final verdict.
"""

import os
import math
import numpy as np
import cv2
import joblib
import uvicorn
from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from tensorflow.keras.models import load_model

app = FastAPI(title="Fall Detection API")

# ── CORS ──────────────────────────────────────────────────────────────────────
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Global model handles ───────────────────────────────────────────────────────
vgg_model  = None
gb_model   = None
gb_scaler  = None

# ── Paths ──────────────────────────────────────────────────────────────────────
BASE_DIR   = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS_DIR = os.path.join(BASE_DIR, "models")

VGG_PATH    = os.path.join(MODELS_DIR, "vggnet_model.h5")
# HOG-retrained model takes priority; falls back to old pose-feature model
GB_HOG_PATH     = os.path.join(MODELS_DIR, "gradient_boosting_hog.pkl")
SCALER_HOG_PATH = os.path.join(MODELS_DIR, "scaler_hog.pkl")
GB_PATH         = os.path.join(MODELS_DIR, "gradient_boosting.pkl")   # legacy fallback
SCALER_PATH     = os.path.join(MODELS_DIR, "scaler.pkl")              # legacy fallback

# Class order — must match training folder sort order
VGG_CLASS_NAMES = ["fall", "not_fall"]    # ImageDataGenerator alphabetical order
GB_CLASS_NAMES  = None                    # filled at startup from the loaded model


# ── Startup: load both models once ────────────────────────────────────────────
@app.on_event("startup")
async def load_models():
    global vgg_model, gb_model, gb_scaler, GB_CLASS_NAMES
    print(f"\nLoading models from: {MODELS_DIR}")

    # VGGNet
    if os.path.exists(VGG_PATH):
        try:
            vgg_model = load_model(VGG_PATH)
            print("✅  VGGNet loaded.")
        except Exception as e:
            print(f"⚠️  VGGNet load error: {e}")
    else:
        print("⚠️  vggnet_model.h5 not found – run research/VGGNet.py first.")

    # Gradient Boosting — prefer HOG-retrained model, fall back to legacy
    if os.path.exists(GB_HOG_PATH) and os.path.exists(SCALER_HOG_PATH):
        try:
            gb_model       = joblib.load(GB_HOG_PATH)
            gb_scaler      = joblib.load(SCALER_HOG_PATH)
            GB_CLASS_NAMES = list(gb_model.classes_) if hasattr(gb_model, 'classes_') else ["fall", "no_fall"]
            print(f"✅  Gradient Boosting (HOG) loaded. Classes: {GB_CLASS_NAMES}")
        except Exception as e:
            print(f"⚠️  GB-HOG load error: {e}")
    elif os.path.exists(GB_PATH) and os.path.exists(SCALER_PATH):
        try:
            gb_model       = joblib.load(GB_PATH)
            gb_scaler      = joblib.load(SCALER_PATH)
            GB_CLASS_NAMES = ["fall", "not_fall"]
            print("⚠️  Loaded legacy GB (pose features). Results may be inaccurate.")
            print("    → Run research/GradientBoosting_HOG.py to fix this.")
        except Exception as e:
            print(f"⚠️  GB load error: {e}")
    else:
        print("⚠️  No Gradient Boosting model found.")
        print("    → Run research/GradientBoosting_HOG.py to train one.")


# ── VGGNet preprocessing ───────────────────────────────────────────────────────
def process_image_for_vgg(image_bytes: bytes) -> np.ndarray:
    """Resize to 224×224, normalise [0,1], add batch dim — identical to training."""
    nparr = np.frombuffer(image_bytes, np.uint8)
    img   = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    img   = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img   = cv2.resize(img, (224, 224))
    img   = img.astype("float32") / 255.0
    return np.expand_dims(img, axis=0)


# ── HOG feature extractor (matches GradientBoosting_HOG.py exactly) ───────────
_HOG_SIZE = (128, 128)
_hog_descriptor = cv2.HOGDescriptor(
    _winSize     = _HOG_SIZE,
    _blockSize   = (16, 16),
    _blockStride = (8, 8),
    _cellSize    = (8, 8),
    _nbins       = 9,
)

def extract_gb_features(image_bytes: bytes) -> np.ndarray:
    """
    Extract HOG descriptor from the uploaded image.
    Parameters MUST match those used in GradientBoosting_HOG.py.
    """
    nparr = np.frombuffer(image_bytes, np.uint8)
    img   = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    if img is None:
        print("⚠️  Could not decode image.")
        return None

    resized = cv2.resize(img, _HOG_SIZE)
    gray    = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
    feat    = _hog_descriptor.compute(gray).flatten().astype(np.float32)
    return feat.reshape(1, -1)


# ── Predict endpoint ───────────────────────────────────────────────────────────
@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    """Accepts an image upload, runs both models, returns combined results."""
    image_bytes = await file.read()

    results = {
        "vggnet":            {"prediction": "Not Loaded", "confidence": 0},
        "gradient_boosting": {"prediction": "Not Loaded", "confidence": 0},
    }

    # ── VGGNet ──────────────────────────────────────────────────────────────
    if vgg_model is not None:
        try:
            processed  = process_image_for_vgg(image_bytes)
            preds      = vgg_model.predict(processed)[0]
            idx        = int(np.argmax(preds))
            confidence = float(preds[idx]) * 100.0
            results["vggnet"] = {
                "prediction": VGG_CLASS_NAMES[idx] if idx < len(VGG_CLASS_NAMES) else str(idx),
                "confidence": round(confidence, 2),
            }
        except Exception as e:
            print(f"VGG inference error: {e}")

    # ── Gradient Boosting ────────────────────────────────────────────────────
    if gb_model is not None and gb_scaler is not None:
        try:
            features        = extract_gb_features(image_bytes)
            scaled          = gb_scaler.transform(features)
            gb_pred       = gb_model.predict(scaled)[0]
            gb_pred_str   = str(gb_pred).lower()
            # Normalise label: 'fall' or 'not_fall'
            if gb_pred_str in ("fall", "0", "0.0"):
                gb_pred_label = "fall"
            else:
                gb_pred_label = "not_fall"
            confidence_gb = 100.0
            if hasattr(gb_model, "predict_proba"):
                probs         = gb_model.predict_proba(scaled)[0]
                confidence_gb = float(max(probs)) * 100.0
            results["gradient_boosting"] = {
                "prediction": gb_pred_label,
                "confidence": round(confidence_gb, 2),
            }

        except Exception as e:
            print(f"GB inference error: {e}")

    # ── Ensemble: resolve agreement / conflict ───────────────────────────────
    def normalise(pred):
        """Return 'fall' or 'not_fall', or None if model not loaded."""
        if pred == "Not Loaded":
            return None
        return "fall" if str(pred).lower() == "fall" else "not_fall"

    vgg_label = normalise(results["vggnet"]["prediction"])
    gb_label  = normalise(results["gradient_boosting"]["prediction"])

    vgg_conf = results["vggnet"]["confidence"]
    gb_conf  = results["gradient_boosting"]["confidence"]

    if vgg_label is None and gb_label is None:
        # Both offline
        final_verdict = {
            "decision":    "Unknown",
            "confidence":  0,
            "agreement":   "both_offline",
            "explanation": "No models are loaded. Train both models first.",
        }

    elif vgg_label is None:
        # Only GB available
        final_verdict = {
            "decision":    gb_label,
            "confidence":  gb_conf,
            "agreement":   "one_model",
            "explanation": "Only Gradient Boosting is available. VGGNet is offline.",
        }

    elif gb_label is None:
        # Only VGG available
        final_verdict = {
            "decision":    vgg_label,
            "confidence":  vgg_conf,
            "agreement":   "one_model",
            "explanation": "Only VGGNet is available. Gradient Boosting is offline.",
        }

    elif vgg_label == gb_label:
        # Both agree — high confidence hybrid decision
        avg_conf = round((vgg_conf + gb_conf) / 2, 2)
        final_verdict = {
            "decision":    vgg_label,
            "confidence":  avg_conf,
            "agreement":   "agree",
            "explanation": (
                "Both models agree on this result. "
                f"VGGNet ({vgg_conf:.1f}%) and Gradient Boosting ({gb_conf:.1f}%) "
                "reached the same conclusion — this prediction is reliable."
            ),
        }

    else:
        # Models disagree — safety-first tiebreaker
        # In fall detection, a false negative (missing a real fall) is far more
        # dangerous than a false positive.  So we lean toward 'fall' when unsure,
        # but we also use confidence scores to decide intelligently.
        if "fall" in (vgg_label, gb_label):
            # At least one model says fall → treat as fall (safety-first)
            fall_conf    = vgg_conf if vgg_label == "fall" else gb_conf
            no_fall_conf = gb_conf  if vgg_label == "fall" else vgg_conf
            winning_model = "VGGNet" if vgg_label == "fall" else "Gradient Boosting"
            final_verdict = {
                "decision":   "fall",
                "confidence":  round(fall_conf, 2),
                "agreement":  "disagree",
                "explanation": (
                    f"The models gave conflicting results. "
                    f"{winning_model} detected a fall ({fall_conf:.1f}% confidence). "
                    f"For safety, a fall is assumed when there is any doubt. "
                    f"Please verify manually."
                ),
            }
        else:
            # Should not happen logically, but handle gracefully
            final_verdict = {
                "decision":   "not_fall",
                "confidence":  round((vgg_conf + gb_conf) / 2, 2),
                "agreement":  "disagree",
                "explanation": "Models disagreed but neither flagged a fall.",
            }

    results["final_verdict"] = final_verdict

    return {"status": "success", "results": results}


# ── Entry point ────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000)
