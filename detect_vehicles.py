import os
import cv2
import numpy as np
from collections import Counter
from ultralytics import YOLO
import video_to_images

# ---------------- CONFIG ----------------
MARKED_VIDEO = "marked_road.mp4"
IMAGE_FOLDER = "images"
OUTPUT_FOLDER = "labeled_images"
OUTPUT_FILE = "detections.txt"
MODEL_PATH = "yolov8n.pt"
CONF_THRESHOLD = 0.1
CLASSES_TO_KEEP = {"car", "truck", "bus", "motorcycle", "bicycle"}
# -----------------------------------------

def detect_vehicles():
    os.makedirs(OUTPUT_FOLDER, exist_ok=True)
    model = YOLO(MODEL_PATH)

    # Load polygons from JSON
    import json
    from pathlib import Path
    polygon_file = Path("road_polygons.json")
    if polygon_file.exists():
        with open(polygon_file) as pf:
            polygons = json.load(pf)
    else:
        polygons = []

    if not polygons:
        print("⚠️ No polygons found. Exiting.")
        return

    with open(OUTPUT_FILE, "w") as f:
        images = [img for img in os.listdir(IMAGE_FOLDER) if img.lower().endswith((".jpg",".jpeg",".png"))]

        for img_file in images:
            img_path = os.path.join(IMAGE_FOLDER, img_file)
            results = model(img_path, conf=CONF_THRESHOLD)
            img = cv2.imread(img_path)

            f.write(f"--- {img_file} ---\n")

            for idx, poly in enumerate(polygons, start=1):
                counts = Counter()
                poly_np = np.array(poly, dtype=np.int32)
                cv2.polylines(img, [poly_np], True, (0,255,0), 3)

                for r in results:
                    for box in r.boxes:
                        cls_id = int(box.cls[0])
                        cls_name = model.names[cls_id]

                        if cls_name in CLASSES_TO_KEEP:
                            x1, y1, x2, y2 = map(int, box.xyxy[0])
                            cx, cy = (x1+x2)//2, (y1+y2)//2
                            if cv2.pointPolygonTest(poly_np, (cx, cy), False) >= 0:
                                counts[cls_name] += 1
                                cv2.rectangle(img, (x1, y1), (x2, y2), (0,255,0), 2)
                                cv2.putText(img, cls_name, (x1, y1-10),
                                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,0), 2)

                total = sum(counts.values())
                traffic_level = "low" if total<10 else "mild" if total<=20 else "heavy"

                f.write(f"Polygon {idx}: cars={counts.get('car',0)}, "
                        f"trucks={counts.get('truck',0)}, "
                        f"buses={counts.get('bus',0)}, "
                        f"bikes={counts.get('motorcycle',0)}, traffic={traffic_level}\n")

            # Save annotated image
            cv2.imwrite(os.path.join(OUTPUT_FOLDER, f"labeled_{img_file}"), img)

    print(f"✅ Detection complete. Output in '{OUTPUT_FILE}' and '{OUTPUT_FOLDER}'")

if __name__ == "__main__":
    print("▶️ Step 1: Mark road boundaries and generate video...")
    import marking
    marking.main()  # creates 'marked_road.mp4' and 'road_polygons.json'

    print("▶️ Step 2: Convert marked video to images...")
    video_to_images.main2(video_path=MARKED_VIDEO, output_folder=IMAGE_FOLDER)

    print("▶️ Step 3: Calculating the road area...")
    import road_area
    road_area.main3()

    print("▶️ Step 4: Detect vehicles from extracted frames...")
    detect_vehicles()
