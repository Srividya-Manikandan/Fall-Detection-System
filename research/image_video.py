import cv2
import os

# Path where your videos are stored
video_folder = "Fall/Raw_Video"
# Path where extracted frames will be stored
output_folder = "Fall/Raw_Images"

os.makedirs(output_folder, exist_ok=True)

# Extract every nth frame (e.g., every frame = 1, every 5th frame = 5)
frame_interval = 2

for filename in os.listdir(video_folder):
    if filename.endswith((".mp4", ".avi", ".mov")):
        video_path = os.path.join(video_folder, filename)
        video_name = os.path.splitext(filename)[0]
        video_output = os.path.join(output_folder, video_name)
        os.makedirs(video_output, exist_ok=True)

        cap = cv2.VideoCapture(video_path)
        frame_count = 0
        saved_count = 0

        while True:
            ret, frame = cap.read()
            if not ret:
                break
            if frame_count % frame_interval == 0:
                frame_filename = os.path.join(video_output, f"{video_name}_frame{saved_count:04d}.jpg")
                cv2.imwrite(frame_filename, frame)
                saved_count += 1
            frame_count += 1

        cap.release()
        print(f"✅ Extracted {saved_count} frames from {filename}")

print("All videos processed successfully!")
