import cv2
import numpy as np
import json

# ---------------- CONFIG ----------------
VIDEO_PATH = "traffic_video.mp4"
OUTPUT_JSON = "road_polygons.json"
OUTPUT_VIDEO = "marked_road.mp4"
# ----------------------------------------

polygons = []  # list of polygons, each polygon is a list of points
current_polygon = []

def click_event(event, x, y, flags, param):
    global current_polygon
    if event == cv2.EVENT_LBUTTONDOWN:
        current_polygon.append((x, y))
        print(f"Point added to current polygon: ({x}, {y})")

def main():
    global current_polygon, polygons

    cap = cv2.VideoCapture(VIDEO_PATH)
    if not cap.isOpened():
        print(f"❌ Could not open video: {VIDEO_PATH}")
        return

    fps = int(cap.get(cv2.CAP_PROP_FPS))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fourcc = cv2.VideoWriter_fourcc(*'avc1')
    out = cv2.VideoWriter(OUTPUT_VIDEO, fourcc, fps, (width, height))

    ret, frame = cap.read()
    if not ret:
        print("❌ Could not read frame")
        return

    clone = frame.copy()
    cv2.namedWindow("Mark Polygons - 's'=Save All, 'n'=New Polygon, 'r'=Reset, ESC=Exit")
    cv2.setMouseCallback("Mark Polygons - 's'=Save All, 'n'=New Polygon, 'r'=Reset, ESC=Exit", click_event)

    print("▶️ Instructions:")
    print(" - Click points to mark a polygon (any number of points)")
    print(" - Press 'n' to start a new polygon")
    print(" - Press 'r' to reset current polygon")
    print(" - Press 's' to save all polygons")
    print(" - Press ESC to exit without saving")

    while True:
        temp = clone.copy()
        # Draw all completed polygons
        for poly in polygons:
            if len(poly) > 1:
                cv2.polylines(temp, [np.array(poly, np.int32)], True, (0, 255, 0), 2)
        # Draw current polygon
        for i, pt in enumerate(current_polygon):
            cv2.circle(temp, pt, 5, (0, 0, 255), -1)
            if i > 0:
                cv2.line(temp, current_polygon[i-1], pt, (255, 0, 0), 2)
        if len(current_polygon) > 2:
            cv2.line(temp, current_polygon[-1], current_polygon[0], (255, 0, 0), 2)

        cv2.imshow("Mark Polygons - 's'=Save All, 'n'=New Polygon, 'r'=Reset, ESC=Exit", temp)
        key = cv2.waitKey(1) & 0xFF

        if key == ord('n'):  # start new polygon
            if len(current_polygon) < 3:
                print("⚠️ Polygon needs at least 3 points")
            else:
                polygons.append(current_polygon.copy())
                current_polygon = []
                print(f"✅ Polygon saved. You can start a new polygon now.")
        elif key == ord('r'):  # reset current polygon
            current_polygon = []
            print("🔄 Current polygon reset")
        elif key == ord('s'):  # save all
            if current_polygon:
                if len(current_polygon) >= 3:
                    polygons.append(current_polygon.copy())
                else:
                    print("⚠️ Current polygon ignored, too few points")
            if not polygons:
                print("⚠️ No polygons to save")
                continue
            # Save polygons to JSON
            with open(OUTPUT_JSON, "w") as f:
                json.dump(polygons, f)
            print(f"✅ Polygons saved to {OUTPUT_JSON}")
            break
        elif key == 27:  # ESC
            print("❌ Exiting without saving")
            cap.release()
            cv2.destroyAllWindows()
            return

    # Reset video to first frame
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    print("▶️ Writing video with marked polygons...")

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        for poly in polygons:
            if len(poly) > 1:
                cv2.polylines(frame, [np.array(poly, np.int32)], True, (0, 255, 0), 2)
        out.write(frame)

    cap.release()
    out.release()
    cv2.destroyAllWindows()
    print(f"✅ Video saved as '{OUTPUT_VIDEO}' with polygon overlays")

if __name__ == "__main__":
    main()
