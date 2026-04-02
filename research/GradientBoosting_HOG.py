"""
GradientBoosting_HOG.py
========================
Retrains the Gradient Boosting classifier using HOG (Histogram of Oriented
Gradients) image features extracted directly from the image files.

WHY HOG?
  - No MediaPipe / pose estimation needed.
  - HOG captures body shape, silhouette contours and limb orientation
    — exactly the kind of structural information that distinguishes a
    standing person from a fallen one.
  - Fully reproducible at inference time using only OpenCV.

HOW TO RUN:
  From the project root:
      python research/GradientBoosting_HOG.py

OUTPUTS (saved to models/):
  gradient_boosting_hog.pkl   – the trained classifier
  scaler_hog.pkl              – the StandardScaler fitted on training data

The backend (app.py) will auto-detect these files and switch to the
HOG-based pipeline automatically.
"""

import os
import cv2
import numpy as np
import joblib
from pathlib import Path
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, accuracy_score

# ── Paths ──────────────────────────────────────────────────────────────────────
BASE_DIR  = Path(__file__).resolve().parent.parent
DATA_DIR  = BASE_DIR / "data" / "images"
MODELS_DIR = BASE_DIR / "models"
MODELS_DIR.mkdir(exist_ok=True)

IMG_SIZE  = (128, 128)   # resize before HOG extraction
IMG_EXTS  = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
LABEL_MAP = {}           # filled dynamically from folder names


# ── HOG feature extractor (must match backend) ─────────────────────────────────
def extract_hog(img_bgr: np.ndarray) -> np.ndarray:
    """
    Resize image to IMG_SIZE, convert to grayscale, then compute a compact
    HOG descriptor.  Returns a 1-D float32 array.
    """
    resized   = cv2.resize(img_bgr, IMG_SIZE)
    gray      = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)

    hog = cv2.HOGDescriptor(
        _winSize     = IMG_SIZE,
        _blockSize   = (16, 16),
        _blockStride = (8, 8),
        _cellSize    = (8, 8),
        _nbins       = 9,
    )
    descriptor = hog.compute(gray).flatten()
    return descriptor.astype(np.float32)


# ── Dataset loader ─────────────────────────────────────────────────────────────
def load_split(split: str):
    split_dir = DATA_DIR / split
    X, y = [], []
    for class_folder in sorted(split_dir.iterdir()):
        if not class_folder.is_dir():
            continue
        label_name = class_folder.name.lower()          # 'fall' or 'no_fall'
        if label_name not in LABEL_MAP:
            LABEL_MAP[label_name] = len(LABEL_MAP)
        label_idx = LABEL_MAP[label_name]

        for img_path in class_folder.iterdir():
            if img_path.suffix.lower() not in IMG_EXTS:
                continue
            img = cv2.imread(str(img_path))
            if img is None:
                continue
            feat = extract_hog(img)
            X.append(feat)
            y.append(label_idx)

    print(f"  [{split}] loaded {len(X)} images, {len(set(y))} classes")
    return np.array(X, dtype=np.float32), np.array(y)


# ── Main ───────────────────────────────────────────────────────────────────────
def main():
    print("\n── Loading image splits ──────────────────────────────")
    X_train, y_train = load_split("train")
    X_val,   y_val   = load_split("val")
    X_test,  y_test  = load_split("test")

    # Combine val + test for final evaluation (mirrors original approach)
    X_eval = np.concatenate([X_val, X_test])
    y_eval = np.concatenate([y_val, y_test])

    print(f"\n── Class mapping: {LABEL_MAP}")

    # ── Scale ──────────────────────────────────────────────────────────────────
    print("\n── Scaling features ──────────────────────────────────")
    scaler   = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_eval_s  = scaler.transform(X_eval)

    # ── Train ──────────────────────────────────────────────────────────────────
    print("\n── Training Gradient Boosting on HOG features ────────")
    clf = GradientBoostingClassifier(
        n_estimators   = 200,
        max_depth      = 5,
        learning_rate  = 0.05,
        subsample      = 0.8,
        random_state   = 42,
    )
    clf.fit(X_train_s, y_train)
    print("   Training complete.")

    # ── Evaluate ───────────────────────────────────────────────────────────────
    y_pred = clf.predict(X_eval_s)
    acc    = accuracy_score(y_eval, y_pred)
    print(f"\n── Evaluation Accuracy (val+test): {acc*100:.2f}%")

    class_names = [k for k, v in sorted(LABEL_MAP.items(), key=lambda x: x[1])]
    print(classification_report(y_eval, y_pred, target_names=class_names))

    # ── Save ───────────────────────────────────────────────────────────────────
    clf_path    = MODELS_DIR / "gradient_boosting_hog.pkl"
    scaler_path = MODELS_DIR / "scaler_hog.pkl"
    joblib.dump(clf,    clf_path)
    joblib.dump(scaler, scaler_path)
    print(f"\n✅  Saved model  → {clf_path}")
    print(f"✅  Saved scaler → {scaler_path}")
    print("\nRestart backend/app.py to use the new model.\n")


if __name__ == "__main__":
    main()
