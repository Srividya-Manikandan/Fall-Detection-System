import os
import cv2
import csv
import math
from pathlib import Path
import mediapipe as mp

# Project Paths
BASE_DIR = Path(__file__).resolve().parent.parent  # Root of your project
DATA_DIR = BASE_DIR / "data"

TRAIN_DIR = DATA_DIR / "images" / "train"
VAL_DIR   = DATA_DIR / "images" / "val"
TEST_DIR  = DATA_DIR / "images" / "test"

OUT_DIR   = DATA_DIR / "features"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Mediapipe Setup
mp_pose = mp.solutions.pose
mp_drawing = mp.solutions.drawing_utils


def calculate_angle(a, b, c):
    ab = (a[0] - b[0], a[1] - b[1])
    cb = (c[0] - b[0], c[1] - b[1])
    ang = math.degrees(math.atan2(cb[1], cb[0]) - math.atan2(ab[1], ab[0]))
    ang = abs(ang)
    return 360 - ang if ang > 180 else ang


def draw_annotations(image, mid_shoulder, mid_hip, vertical_ref, torso_angle, landmarks):
    h, w, _ = image.shape
    ms = (int(mid_shoulder[0]), int(mid_shoulder[1]))
    mh = (int(mid_hip[0]), int(mid_hip[1]))
    vr = (int(vertical_ref[0]), int(vertical_ref[1]))

    mp_drawing.draw_landmarks(image, landmarks, mp_pose.POSE_CONNECTIONS)

    cv2.line(image, mh, ms, (0, 255, 0), 3)
    cv2.line(image, mh, vr, (255, 0, 0), 3)

    cv2.putText(image, f"Torso:{int(torso_angle)} deg",
                (mh[0] + 20, mh[1] - 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)

    return image


def process_split(root_dir: Path, out_csv: Path, out_annot_dir: Path):
    rows = []
    out_annot_dir.mkdir(parents=True, exist_ok=True)

    with mp_pose.Pose(static_image_mode=True,
                      min_detection_confidence=0.5) as pose, open(out_csv, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["image", "label", "torso_angle"])

        for folder, _, files in os.walk(root_dir):
            for fname in files:
                if not fname.lower().endswith((".jpg", ".jpeg", ".png")):
                    continue

                img_path = Path(folder) / fname
                image = cv2.imread(str(img_path))
                if image is None:
                    continue

                h, w = image.shape[:2]
                results = pose.process(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))

                if not results.pose_landmarks:
                    # If pose fails → still record NA
                    label = img_path.parent.name
                    writer.writerow([fname, label, "NA"])
                    continue

                landmarks = results.pose_landmarks.landmark

                # Shoulders
                lsho = (landmarks[mp_pose.PoseLandmark.LEFT_SHOULDER.value].x * w,
                        landmarks[mp_pose.PoseLandmark.LEFT_SHOULDER.value].y * h)
                rsho = (landmarks[mp_pose.PoseLandmark.RIGHT_SHOULDER.value].x * w,
                        landmarks[mp_pose.PoseLandmark.RIGHT_SHOULDER.value].y * h)

                # Hips
                lhip = (landmarks[mp_pose.PoseLandmark.LEFT_HIP.value].x * w,
                        landmarks[mp_pose.PoseLandmark.LEFT_HIP.value].y * h)
                rhip = (landmarks[mp_pose.PoseLandmark.RIGHT_HIP.value].x * w,
                        landmarks[mp_pose.PoseLandmark.RIGHT_HIP.value].y * h)

                mid_shoulder = ((lsho[0] + rsho[0]) / 2, (lsho[1] + rsho[1]) / 2)
                mid_hip = ((lhip[0] + rhip[0]) / 2, (lhip[1] + rhip[1]) / 2)
                vertical_ref = (mid_hip[0], mid_hip[1] - 50)

                torso_angle = calculate_angle(mid_shoulder, mid_hip, vertical_ref)

                label = img_path.parent.name
                writer.writerow([fname, label, f"{torso_angle:.2f}"])
                rows.append((fname, label, torso_angle))

                annotated = draw_annotations(
                    image.copy(),
                    mid_shoulder, mid_hip,
                    vertical_ref, torso_angle,
                    results.pose_landmarks
                )
                cv2.imwrite(str(out_annot_dir / fname), annotated)

    print(f"✅ Processed {len(rows)} images → {out_csv}")
    return rows


def main():
    if TRAIN_DIR.exists():
        process_split(TRAIN_DIR,
                      OUT_DIR / "torso_angles_train.csv",
                      OUT_DIR / "torso_train_annot")

    if VAL_DIR.exists():
        process_split(VAL_DIR,
                      OUT_DIR / "torso_angles_val.csv",
                      OUT_DIR / "torso_val_annot")

    if TEST_DIR.exists():   # 🔥 NEW TEST SPLIT
        process_split(TEST_DIR,
                      OUT_DIR / "torso_angles_test.csv",
                      OUT_DIR / "torso_test_annot")


if __name__ == "__main__":
    main()
