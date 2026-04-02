import os
import cv2
import csv
import math
from pathlib import Path
import mediapipe as mp

# Paths
TRAIN_DIR = Path("data/images/train")
VAL_DIR   = Path("data/images/val")
TEST_DIR  = Path("data/images/test")    # ← ADDED

OUT_DIR   = Path("data/features")
OUT_DIR.mkdir(parents=True, exist_ok=True)

mp_pose = mp.solutions.pose
mp_drawing = mp.solutions.drawing_utils

def calculate_angle(a, b, c):
    """Calculate angle (in degrees) at point b from points a-b-c."""
    ang = math.degrees(
        math.atan2(c[1] - b[1], c[0] - b[0]) -
        math.atan2(a[1] - b[1], a[0] - b[0])
    )
    ang = abs(ang)
    return 360 - ang if ang > 180 else ang

def draw_annotations(image, landmarks, left_angle, right_angle):
    """Overlay skeleton and knee angles on image."""
    h, w, _ = image.shape
    mp_drawing.draw_landmarks(
        image,
        landmarks,
        mp_pose.POSE_CONNECTIONS,
        landmark_drawing_spec=mp_drawing.DrawingSpec(color=(0, 255, 0), thickness=2, circle_radius=2),
        connection_drawing_spec=mp_drawing.DrawingSpec(color=(255, 0, 0), thickness=2),
    )
    l_knee = landmarks.landmark[mp_pose.PoseLandmark.LEFT_KNEE.value]
    r_knee = landmarks.landmark[mp_pose.PoseLandmark.RIGHT_KNEE.value]

    cv2.putText(image, f"{left_angle:.1f}", (int(l_knee.x*w), int(l_knee.y*h)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,0,255), 2)
    cv2.putText(image, f"{right_angle:.1f}", (int(r_knee.x*w), int(r_knee.y*h)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,0,255), 2)
    return image

def process_split(root_dir: Path, out_csv: Path, out_annot_dir: Path):
    """Extract knee angles for all images under root_dir (with subfolders as labels)."""
    rows = []
    out_annot_dir.mkdir(parents=True, exist_ok=True)

    with mp_pose.Pose(static_image_mode=True) as pose, open(out_csv, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["image", "label", "left_knee_angle", "right_knee_angle"])

        for folder, _, files in os.walk(root_dir):
            for fname in files:
                if not fname.lower().endswith((".jpg", ".jpeg", ".png")):
                    continue
                img_path = Path(folder) / fname
                image = cv2.imread(str(img_path))
                if image is None:
                    continue

                results = pose.process(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
                if not results.pose_landmarks:
                    continue

                lm = results.pose_landmarks.landmark
                h, w = image.shape[:2]

                lhip   = (lm[mp_pose.PoseLandmark.LEFT_HIP.value].x * w,
                          lm[mp_pose.PoseLandmark.LEFT_HIP.value].y * h)
                lknee  = (lm[mp_pose.PoseLandmark.LEFT_KNEE.value].x * w,
                          lm[mp_pose.PoseLandmark.LEFT_KNEE.value].y * h)
                lankle = (lm[mp_pose.PoseLandmark.LEFT_ANKLE.value].x * w,
                          lm[mp_pose.PoseLandmark.LEFT_ANKLE.value].y * h)

                rhip   = (lm[mp_pose.PoseLandmark.RIGHT_HIP.value].x * w,
                          lm[mp_pose.PoseLandmark.RIGHT_HIP.value].y * h)
                rknee  = (lm[mp_pose.PoseLandmark.RIGHT_KNEE.value].x * w,
                          lm[mp_pose.PoseLandmark.RIGHT_KNEE.value].y * h)
                rankle = (lm[mp_pose.PoseLandmark.RIGHT_ANKLE.value].x * w,
                          lm[mp_pose.PoseLandmark.RIGHT_ANKLE.value].y * h)

                left_angle  = calculate_angle(lhip, lknee, lankle)
                right_angle = calculate_angle(rhip, rknee, rankle)

                label = img_path.parent.name  # folder name

                writer.writerow([fname, label, f"{left_angle:.2f}", f"{right_angle:.2f}"])
                rows.append((fname, label, left_angle, right_angle))

                annotated = draw_annotations(image.copy(), results.pose_landmarks, left_angle, right_angle)
                cv2.imwrite(str(out_annot_dir / fname), annotated)

    print(f"✅ Saved {len(rows)} rows to {out_csv}")
    return rows

def main():
    if TRAIN_DIR.exists():
        process_split(TRAIN_DIR,
                      OUT_DIR/"knee_train.csv",
                      OUT_DIR/"knee_train_annot")

    if VAL_DIR.exists():
        process_split(VAL_DIR,
                      OUT_DIR/"knee_val.csv",
                      OUT_DIR/"knee_val_annot")

    if TEST_DIR.exists():  # ← ADDED
        process_split(TEST_DIR,
                      OUT_DIR/"knee_test.csv",
                      OUT_DIR/"knee_test_annot")

if __name__ == "__main__":
    main()
