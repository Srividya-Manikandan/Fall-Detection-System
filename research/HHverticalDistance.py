import os
import cv2
import csv
from pathlib import Path
import mediapipe as mp

# === Paths ===
BASE_DIR = Path(__file__).resolve().parent.parent   # Fall Detection/
DATA_DIR = BASE_DIR / "data"

TRAIN_DIR = DATA_DIR / "images" / "train"
VAL_DIR   = DATA_DIR / "images" / "val"
TEST_DIR  = DATA_DIR / "images" / "test"          # ← ADDED

OUT_DIR   = DATA_DIR / "features"
OUT_DIR.mkdir(parents=True, exist_ok=True)

mp_pose = mp.solutions.pose
mp_drawing = mp.solutions.drawing_utils

def calculate_vertical_distance(top, bottom):
    return abs(top[1] - bottom[1])

def draw_annotations(image, landmarks, distance):
    h, w, _ = image.shape
    mp_drawing.draw_landmarks(
        image,
        landmarks,
        mp_pose.POSE_CONNECTIONS,
        landmark_drawing_spec=mp_drawing.DrawingSpec(color=(0, 255, 0), thickness=2, circle_radius=2),
        connection_drawing_spec=mp_drawing.DrawingSpec(color=(255, 0, 0), thickness=2),
    )

    nose = landmarks.landmark[mp_pose.PoseLandmark.NOSE.value]
    lhip = landmarks.landmark[mp_pose.PoseLandmark.LEFT_HIP.value]
    rhip = landmarks.landmark[mp_pose.PoseLandmark.RIGHT_HIP.value]
    hip_mid = ((lhip.x + rhip.x)/2 * w, (lhip.y + rhip.y)/2 * h)
    nose_pt = (nose.x * w, nose.y * h)

    cv2.line(image, (int(nose_pt[0]), int(nose_pt[1])), (int(hip_mid[0]), int(hip_mid[1])), (0,0,255), 2)
    cv2.putText(image, f"{distance:.1f}", (int(nose_pt[0]), int(nose_pt[1]-10)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,0,0), 2)
    return image

def process_split(root_dir: Path, out_csv: Path, out_annot_dir: Path):
    rows = []
    out_annot_dir.mkdir(parents=True, exist_ok=True)

    with mp_pose.Pose(static_image_mode=True) as pose, open(out_csv, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["image", "label", "head_hip_distance"])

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

                nose_pt = (lm[mp_pose.PoseLandmark.NOSE.value].x * w,
                           lm[mp_pose.PoseLandmark.NOSE.value].y * h)
                lhip_pt = (lm[mp_pose.PoseLandmark.LEFT_HIP.value].x * w,
                           lm[mp_pose.PoseLandmark.LEFT_HIP.value].y * h)
                rhip_pt = (lm[mp_pose.PoseLandmark.RIGHT_HIP.value].x * w,
                           lm[mp_pose.PoseLandmark.RIGHT_HIP.value].y * h)
                hip_mid_pt = ((lhip_pt[0] + rhip_pt[0]) / 2,
                              (lhip_pt[1] + rhip_pt[1]) / 2)

                distance = calculate_vertical_distance(nose_pt, hip_mid_pt)
                label = img_path.parent.name

                writer.writerow([fname, label, f"{distance:.2f}"])
                rows.append((fname, label, distance))

                annotated = draw_annotations(image.copy(), results.pose_landmarks, distance)
                cv2.imwrite(str(out_annot_dir / fname), annotated)

    print(f"✅ Saved {len(rows)} rows to {out_csv}")
    return rows

def main():
    if TRAIN_DIR.exists():
        process_split(TRAIN_DIR,
                      OUT_DIR/"head_hip_train.csv",
                      OUT_DIR/"head_hip_train_annot")

    if VAL_DIR.exists():
        process_split(VAL_DIR,
                      OUT_DIR/"head_hip_val.csv",
                      OUT_DIR/"head_hip_val_annot")

    if TEST_DIR.exists():   # ← ADDED
        process_split(TEST_DIR,
                      OUT_DIR/"head_hip_test.csv",
                      OUT_DIR/"head_hip_test_annot")

if __name__ == "__main__":
    main()
