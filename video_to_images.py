import cv2
import os
import datetime

# ---------------- CONFIG ----------------
CAPTURE_INTERVAL = 5             # seconds between frames
# ----------------------------------------

def main2(video_path="marked_road.mp4", output_folder="images"):
    os.makedirs(output_folder, exist_ok=True)

    if not os.path.exists(video_path):
        print(f"❌ Video not found: {video_path}")
        return

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print("❌ Could not open video.")
        return

    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    frame_interval = int(fps * CAPTURE_INTERVAL)

    frame_count = 0
    saved_count = 0

    while True:
        success, frame = cap.read()
        if not success:
            break

        if frame_count % frame_interval == 0:
            timestamp = str(datetime.timedelta(seconds=int(frame_count/fps)))
            filename = timestamp.replace(":", "-") + ".jpg"
            cv2.imwrite(os.path.join(output_folder, filename), frame)
            saved_count += 1

        frame_count += 1

    cap.release()
    print(f"✅ {saved_count} frames saved in '{output_folder}'")

# allow importing this module without running main
if __name__ == "__main__":
    main2()
