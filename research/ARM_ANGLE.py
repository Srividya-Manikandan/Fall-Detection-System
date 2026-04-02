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
TEST_DIR  = DATA_DIR / "images" / "test"   # ⭐ NEW

OUT_DIR   = DATA_DIR / "features"
OUT_DIR.mkdir(parents=True, exist_ok=True)  # Create features folder if missing

# Mediapipe Setup
mp_pose = mp.solutions.pose
mp_drawing = mp.solutions.drawing_utils

# Helper Functions
def calculate_angle(a, b, c):
    """
    Calculate the angle (in degrees) formed at point b
    given three 2D points a-b-c.
    """
    ba = (a[0] - b[0], a[1] - b[1])
    bc = (c[0] - b[0], c[1] - b[1])

    dot = ba[0] * bc[0] + ba[1] * bc[1]
    mag_ba = math.hypot(*ba)
    mag_bc = math.hypot(*bc)

    if mag_ba == 0 or mag_bc == 0:
        return 0.0

    cos_angle = max(min(dot / (mag_ba * mag_bc), 1.0), -1.0)
    return math.degrees(math.acos(cos_angle))


def draw_annotations(image, landmarks, left_angle, right_angle):
    h, w, _ = image.shape

    mp_drawing.draw_landmarks(
        image,
        landmarks,
        mp_pose.POSE_CONNECTIONS,
        landmark_drawing_spec=mp_drawing.DrawingSpec(color=(0, 255, 0), thickness=2, circle_radius=2),
        connection_drawing_spec=mp_drawing.DrawingSpec(color=(255, 0, 0), thickness=2),
    )

    # Left elbow
    le = landmarks.landmark[mp_pose.PoseLandmark.LEFT_ELBOW.value]
    cv2.putText(image, f"L:{left_angle:.1f}",
                (int(le.x * w), int(le.y * h - 10)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

    # Right elbow
    re = landmarks.landmark[mp_pose.PoseLandmark.RIGHT_ELBOW.value]
    cv2.putText(image, f"R:{right_angle:.1f}",
                (int(re.x * w), int(re.y * h - 10)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

    return image


def process_split(root_dir: Path, out_csv: Path, out_annot_dir: Path):
    rows = []
    out_annot_dir.mkdir(parents=True, exist_ok=True)

    with mp_pose.Pose(static_image_mode=True) as pose, open(out_csv, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["image", "label", "left_elbow_angle", "right_elbow_angle"])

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

                landmarks = results.pose_landmarks.landmark
                h, w = image.shape[:2]

                # Left arm
                Ls = (landmarks[mp_pose.PoseLandmark.LEFT_SHOULDER.value].x * w,
                      landmarks[mp_pose.PoseLandmark.LEFT_SHOULDER.value].y * h)
                Le = (landmarks[mp_pose.PoseLandmark.LEFT_ELBOW.value].x * w,
                      landmarks[mp_pose.PoseLandmark.LEFT_ELBOW.value].y * h)
                Lw = (landmarks[mp_pose.PoseLandmark.LEFT_WRIST.value].x * w,
                      landmarks[mp_pose.PoseLandmark.LEFT_WRIST.value].y * h)
                left_angle = calculate_angle(Ls, Le, Lw)

                # Right arm
                Rs = (landmarks[mp_pose.PoseLandmark.RIGHT_SHOULDER.value].x * w,
                      landmarks[mp_pose.PoseLandmark.RIGHT_SHOULDER.value].y * h)
                Re = (landmarks[mp_pose.PoseLandmark.RIGHT_ELBOW.value].x * w,
                      landmarks[mp_pose.PoseLandmark.RIGHT_ELBOW.value].y * h)
                Rw = (landmarks[mp_pose.PoseLandmark.RIGHT_WRIST.value].x * w,
                      landmarks[mp_pose.PoseLandmark.RIGHT_WRIST.value].y * h)
                right_angle = calculate_angle(Rs, Re, Rw)

                label = img_path.parent.name
                writer.writerow([fname, label, f"{left_angle:.2f}", f"{right_angle:.2f}"])
                rows.append((fname, label, left_angle, right_angle))

                # Save annotated output
                annotated = draw_annotations(image.copy(), results.pose_landmarks, left_angle, right_angle)
                cv2.imwrite(str(out_annot_dir / fname), annotated)

    print(f"✅ Processed {len(rows)} images → {out_csv}")
    return rows


def main():
    if TRAIN_DIR.exists():
        process_split(TRAIN_DIR,
                      OUT_DIR / "elbow_angles_train.csv",
                      OUT_DIR / "elbow_train_annot")

    if VAL_DIR.exists():
        process_split(VAL_DIR,
                      OUT_DIR / "elbow_angles_val.csv",
                      OUT_DIR / "elbow_val_annot")

    if TEST_DIR.exists():   # ⭐ NEW TEST SPLIT
        process_split(TEST_DIR,
                      OUT_DIR / "elbow_angles_test.csv",
                      OUT_DIR / "elbow_test_annot")


if __name__ == "__main__":
    main()
