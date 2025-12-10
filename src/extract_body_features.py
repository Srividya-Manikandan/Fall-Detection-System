import os
from pathlib import Path
import cv2
import mediapipe as mp
import pandas as pd
import numpy as np

# Paths
TRAIN_DIR = Path("data/images/train")
VAL_DIR   = Path("data/images/val")
TEST_DIR  = Path("data/images/test")    # ← NEW
OUT_DIR   = Path("data/features")
OUT_DIR.mkdir(parents=True, exist_ok=True)

mp_pose = mp.solutions.pose
IMG_EXTS = {".jpg", ".jpeg", ".png"}

def extract_features(img_path, pose, save_annotated=False, out_dir=None):
    img = cv2.imread(str(img_path))
    if img is None:
        return None
    h, w = img.shape[:2]
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    res = pose.process(rgb)
    if not res.pose_landmarks:
        return None

    lms = res.pose_landmarks.landmark
    coords = [(lm.x*w, lm.y*h) for lm in lms]

    xs = [x for (x, y) in coords]
    ys = [y for (x, y) in coords]
    x_min, x_max = min(xs), max(xs)
    y_min, y_max = min(ys), max(ys)

    bbox_w = x_max - x_min
    bbox_h = y_max - y_min
    aspect = bbox_h / bbox_w if bbox_w > 1e-6 else np.nan

    L_SHO, R_SHO = 11, 12
    lsho, rsho = coords[L_SHO], coords[R_SHO]
    shoulder_w = np.hypot(lsho[0] - rsho[0], lsho[1] - rsho[1])
    height_over_shoulder = bbox_h / shoulder_w if shoulder_w > 1e-6 else np.nan

    if save_annotated and out_dir:
        annotated = img.copy()
        for (x, y) in coords:
            cv2.circle(annotated, (int(x), int(y)), 3, (0, 255, 0), -1)

        cv2.rectangle(
            annotated,
            (int(x_min), int(y_min)),
            (int(x_max), int(y_max)),
            (0, 0, 255),
            2
        )

        class_folder = out_dir / img_path.parent.name
        class_folder.mkdir(parents=True, exist_ok=True)

        save_path = class_folder / img_path.name
        cv2.imwrite(str(save_path), annotated)

    return {
        "image": img_path.name,
        "label": img_path.parent.name,
        "bbox_h_px": bbox_h,
        "bbox_w_px": bbox_w,
        "aspect_ratio": aspect,
        "height_over_shoulder": height_over_shoulder,
    }

def process_split(split_dir: Path, out_csv: Path, annotated_dir: Path):
    rows = []
    with mp_pose.Pose(static_image_mode=True) as pose:
        for folder, _, files in os.walk(split_dir):
            for fname in files:
                if Path(fname).suffix.lower() not in IMG_EXTS:
                    continue
                img_path = Path(folder) / fname
                feat = extract_features(img_path, pose, save_annotated=True, out_dir=annotated_dir)
                if feat:
                    rows.append(feat)
    df = pd.DataFrame(rows)
    df.to_csv(out_csv, index=False)
    print(f"✅ Saved {out_csv} with {len(df)} rows")
    return df

def main():
    if TRAIN_DIR.exists():
        process_split(TRAIN_DIR, OUT_DIR/"body_features_train.csv", OUT_DIR/"annotated_train")

    if VAL_DIR.exists():
        process_split(VAL_DIR, OUT_DIR/"body_features_val.csv", OUT_DIR/"annotated_val")

    if TEST_DIR.exists():   # ← NEW
        process_split(TEST_DIR, OUT_DIR/"body_features_test.csv", OUT_DIR/"annotated_test")

if __name__ == "__main__":
    main()
