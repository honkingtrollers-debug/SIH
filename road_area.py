import cv2
import numpy as np

# ---------------- CONFIG ----------------
VIDEO_PATH = "marked_road.mp4"  # input video
FRAME_TO_MARK = 100             # frame number to extract for marking
# ---------------------------------------

# Globals for mouse callback
polygon_points = []
polygon_done = False

def mouse_callback(event, x, y, flags, param):
    """Mouse click to collect polygon points"""
    global polygon_points, polygon_done
    if polygon_done:
        return

    if event == cv2.EVENT_LBUTTONDOWN:
        polygon_points.append((x, y))
        print(f"Point added: {(x, y)}")

    if event == cv2.EVENT_RBUTTONDOWN:
        polygon_done = True
        print("Polygon marking done.")

def shoelace_area(points):
    """Compute area of a polygon using Shoelace formula"""
    pts = np.array(points, dtype=np.float32)
    x = pts[:,0]
    y = pts[:,1]
    return 0.5 * np.abs(np.dot(x, np.roll(y,1)) - np.dot(y, np.roll(x,1)))

def inverse_square_correction(area_pixels, points, camera_height_m):
    """
    Correct pixel area for perspective/inverse square effect
    Assuming camera looks at an angle and higher pixels correspond to farther distance.
    Simplified correction: scale each point by approximate distance ratio.
    """
    pts = np.array(points, dtype=np.float32)
    # compute average y (height in image) as distance proxy
    avg_y = np.mean(pts[:,1])
    # assume distance ~ image height (y) relative to camera height
    # normalize so bottom of frame corresponds to camera height
    correction_factor = (camera_height_m / (camera_height_m + avg_y))**2
    return area_pixels * correction_factor

def main3():
    global polygon_points, polygon_done

    cap = cv2.VideoCapture(VIDEO_PATH)
    if not cap.isOpened():
        print(f"❌ Could not open video: {VIDEO_PATH}")
        return

    # Extract a frame for marking
    cap.set(cv2.CAP_PROP_POS_FRAMES, FRAME_TO_MARK)
    ret, frame = cap.read()
    if not ret:
        print("❌ Could not read frame.")
        return

    clone = frame.copy()
    cv2.namedWindow("Mark Road Polygon (Left click to add, Right click to finish)")
    cv2.setMouseCallback("Mark Road Polygon (Left click to add, Right click to finish)", mouse_callback)

    while True:
        temp = clone.copy()
        # draw existing points
        for pt in polygon_points:
            cv2.circle(temp, pt, 5, (0,255,0), -1)
        if len(polygon_points) > 1:
            cv2.polylines(temp, [np.array(polygon_points)], False, (0,255,0), 2)
        cv2.imshow("Mark Road Polygon (Left click to add, Right click to finish)", temp)

        key = cv2.waitKey(1) & 0xFF
        if key == 27 or polygon_done:  # ESC or done
            break

    cv2.destroyAllWindows()
    if len(polygon_points) < 3:
        print("❌ Need at least 3 points for a polygon.")
        return

    # Ask user for scale calibration
    print("Select two points on the polygon with known real-world distance:")
    for i, pt in enumerate(polygon_points):
        print(f"{i}: {pt}")
    idx1 = int(input("Index of first point: "))
    idx2 = int(input("Index of second point: "))
    real_distance_m = float(input("Real-world distance between these points (meters): "))
    
    # Compute pixel distance
    pt1 = np.array(polygon_points[idx1])
    pt2 = np.array(polygon_points[idx2])
    pixel_distance = np.linalg.norm(pt1 - pt2)
    meters_per_pixel = real_distance_m / pixel_distance
    print(f"Scale factor: {meters_per_pixel:.4f} meters/pixel")

    # Area in pixels
    area_pixels = shoelace_area(polygon_points)
    # Convert to meters
    area_m2 = area_pixels * meters_per_pixel**2

    # Ask for approximate camera height for inverse square correction
    camera_height_m = float(input("Camera height from ground (meters, for perspective correction): "))
    area_corrected = inverse_square_correction(area_m2, polygon_points, camera_height_m)

    print(f"✅ Raw road area (m²): {area_m2:.2f}")
    print(f"✅ Corrected road area with perspective (m²): {area_corrected:.2f}")

if __name__ == "__main3__":
    main3()
