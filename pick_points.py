"""
🎯 Calibration Point Picker Tool (Precision Mode)
===================================================
Click 4 points on a video frame to get SOURCE_POINTS for config.py.
Includes crosshair, zoom lens, alignment guides, and grid for precision.

Usage:
    python pick_points.py                           # Uses RTSP stream
    python pick_points.py --source video.mp4        # From a video file
    python pick_points.py --source image.jpg        # From an image
    python pick_points.py --source rtsp://ip/stream # From RTSP stream

Controls:
    Left Click  → Place a point (max 4)
    Right Click → Undo the last point
    R           → Reset all points
    G           → Toggle grid overlay
    S           → Save & print the points (after placing 4)
    Q / ESC     → Quit
"""

import cv2
import sys
import os
import argparse
import numpy as np

# --- RTSP Camera Config ---
CAM_IP   = "10.1.250.71"
CAM_USER = "admin"
CAM_PASS = "NUST%40786"
RTSP_URL = f"rtsp://{CAM_USER}:{CAM_PASS}@{CAM_IP}:554/cam/realmonitor?channel=1&subtype=0"

# --- State ---
points = []
frame_display = None
frame_original = None
mouse_x, mouse_y = 0, 0
show_grid = False
ZOOM_SIZE = 150       # Zoom window size (pixels)
ZOOM_FACTOR = 4       # Magnification level
GRID_SPACING = 50     # Grid line spacing in pixels
WINDOW_NAME = "Point Picker (Precision Mode) - press S to save"

COLORS = [
    (0, 0, 255),    # Red - Point 1
    (0, 165, 255),  # Orange - Point 2
    (0, 255, 255),  # Yellow - Point 3
    (0, 255, 0),    # Green - Point 4
]
POINT_LABELS = [
    "1: Top-Left",
    "2: Top-Right",
    "3: Bottom-Right",
    "4: Bottom-Left",
]


def draw_grid(img):
    """Draw a semi-transparent grid on the image."""
    h, w = img.shape[:2]
    overlay = img.copy()
    # Vertical lines
    for x in range(0, w, GRID_SPACING):
        cv2.line(overlay, (x, 0), (x, h), (100, 100, 100), 1)
    # Horizontal lines
    for y in range(0, h, GRID_SPACING):
        cv2.line(overlay, (0, y), (w, y), (100, 100, 100), 1)
    cv2.addWeighted(overlay, 0.3, img, 0.7, 0, img)
    return img


def draw_crosshair(img, x, y):
    """Draw full-frame crosshair lines at cursor position."""
    h, w = img.shape[:2]
    # Dashed-style: draw thin lines across entire frame
    cv2.line(img, (x, 0), (x, h), (255, 255, 0), 1, cv2.LINE_AA)
    cv2.line(img, (0, y), (w, y), (255, 255, 0), 1, cv2.LINE_AA)

    # Draw alignment guides from existing points
    for i, pt in enumerate(points):
        # If cursor is close to same X or Y as an existing point, highlight it
        if abs(x - pt[0]) < 5:
            # Vertical alignment — draw a bright line connecting them
            cv2.line(img, (pt[0], pt[1]), (pt[0], y), (0, 255, 255), 2, cv2.LINE_AA)
            cv2.putText(img, f"ALIGNED X={pt[0]}", (pt[0] + 10, min(pt[1], y) - 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
        if abs(y - pt[1]) < 5:
            # Horizontal alignment — draw a bright line connecting them
            cv2.line(img, (pt[0], pt[1]), (x, pt[1]), (0, 255, 255), 2, cv2.LINE_AA)
            cv2.putText(img, f"ALIGNED Y={pt[1]}", (max(pt[0], x) + 10, pt[1] - 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)

    return img


def draw_zoom_lens(img, x, y):
    """Draw a magnified zoom window in the top-right corner."""
    h, w = img.shape[:2]
    half = ZOOM_SIZE // (2 * ZOOM_FACTOR)

    # Clamp the crop region
    x1 = max(0, x - half)
    y1 = max(0, y - half)
    x2 = min(w, x + half)
    y2 = min(h, y + half)

    if x2 - x1 < 2 or y2 - y1 < 2:
        return img

    crop = frame_original[y1:y2, x1:x2].copy()
    zoomed = cv2.resize(crop, (ZOOM_SIZE, ZOOM_SIZE), interpolation=cv2.INTER_NEAREST)

    # Draw crosshair in zoom window center
    center = ZOOM_SIZE // 2
    cv2.line(zoomed, (center, 0), (center, ZOOM_SIZE), (0, 255, 255), 1)
    cv2.line(zoomed, (0, center), (ZOOM_SIZE, center), (0, 255, 255), 1)
    cv2.circle(zoomed, (center, center), 3, (0, 0, 255), -1)

    # Border
    cv2.rectangle(zoomed, (0, 0), (ZOOM_SIZE - 1, ZOOM_SIZE - 1), (255, 255, 255), 2)

    # Place in top-right corner with margin
    margin = 10
    zx = w - ZOOM_SIZE - margin
    zy = margin + 60  # Below the instructions text
    if zx > 0 and zy > 0:
        img[zy:zy + ZOOM_SIZE, zx:zx + ZOOM_SIZE] = zoomed

    # Coordinate label under zoom
    coord_text = f"({x}, {y})"
    text_w = cv2.getTextSize(coord_text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)[0][0]
    tx = zx + (ZOOM_SIZE - text_w) // 2
    cv2.putText(img, coord_text, (tx, zy + ZOOM_SIZE + 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    cv2.putText(img, coord_text, (tx, zy + ZOOM_SIZE + 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 200, 255), 1)

    return img


def draw_overlay():
    """Redraw all points, polygon, and precision aids on the frame."""
    global frame_display
    frame_display = frame_original.copy()

    # Grid
    if show_grid:
        frame_display = draw_grid(frame_display)

    # Draw filled polygon if we have 3+ points
    if len(points) >= 3:
        overlay = frame_display.copy()
        pts = np.array(points[:len(points)], np.int32).reshape((-1, 1, 2))
        cv2.fillPoly(overlay, [pts], (0, 255, 0))
        cv2.addWeighted(overlay, 0.2, frame_display, 0.8, 0, frame_display)

    # Draw lines between consecutive points with distance labels
    for i in range(len(points)):
        if i > 0:
            cv2.line(frame_display, points[i - 1], points[i], (0, 255, 0), 2, cv2.LINE_AA)
            # Show pixel distance between points
            mid_x = (points[i - 1][0] + points[i][0]) // 2
            mid_y = (points[i - 1][1] + points[i][1]) // 2
            dist = int(np.linalg.norm(np.array(points[i]) - np.array(points[i - 1])))
            cv2.putText(frame_display, f"{dist}px", (mid_x + 5, mid_y - 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
            cv2.putText(frame_display, f"{dist}px", (mid_x + 5, mid_y - 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 200, 0), 1)
    if len(points) == 4:
        cv2.line(frame_display, points[3], points[0], (0, 255, 0), 2, cv2.LINE_AA)

    # Draw each point with label
    for i, pt in enumerate(points):
        color = COLORS[i]
        # Outer ring
        cv2.circle(frame_display, pt, 12, (255, 255, 255), 2, cv2.LINE_AA)
        # Inner filled dot
        cv2.circle(frame_display, pt, 6, color, -1, cv2.LINE_AA)
        # Crosshair on the point itself
        cv2.line(frame_display, (pt[0] - 15, pt[1]), (pt[0] + 15, pt[1]), color, 1, cv2.LINE_AA)
        cv2.line(frame_display, (pt[0], pt[1] - 15), (pt[0], pt[1] + 15), color, 1, cv2.LINE_AA)
        # Label
        label = f"{POINT_LABELS[i]}: ({pt[0]}, {pt[1]})"
        cv2.putText(frame_display, label, (pt[0] + 18, pt[1] - 12),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 3)
        cv2.putText(frame_display, label, (pt[0] + 18, pt[1] - 12),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 1)

    # Crosshair at mouse position
    frame_display = draw_crosshair(frame_display, mouse_x, mouse_y)

    # Zoom lens
    frame_display = draw_zoom_lens(frame_display, mouse_x, mouse_y)

    # Instructions bar at top
    instructions = [
        f"Points: {len(points)}/4 | LClick:Add | RClick:Undo | R:Reset | G:Grid | S:Save | Q:Quit",
    ]
    grid_status = "ON" if show_grid else "OFF"
    instructions[0] += f" | Grid: {grid_status}"

    if len(points) == 4:
        instructions.append(">>> 4 points selected! Press S to SAVE <<<")

    for idx, text in enumerate(instructions):
        y_pos = 25 + idx * 28
        # Background bar for readability
        cv2.rectangle(frame_display, (0, y_pos - 20), (len(text) * 10 + 20, y_pos + 8), (0, 0, 0), -1)
        cv2.putText(frame_display, text, (10, y_pos),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 220, 0), 1, cv2.LINE_AA)


def mouse_callback(event, x, y, flags, param):
    """Handle mouse clicks and movement."""
    global points, mouse_x, mouse_y

    mouse_x, mouse_y = x, y

    if event == cv2.EVENT_LBUTTONDOWN:
        if len(points) < 4:
            points.append((x, y))
            print(f"  Point {len(points)} ({POINT_LABELS[len(points)-1]}): ({x}, {y})")
            draw_overlay()
            cv2.imshow(WINDOW_NAME, frame_display)

    elif event == cv2.EVENT_RBUTTONDOWN:
        if points:
            removed = points.pop()
            print(f"  Removed point: ({removed[0]}, {removed[1]})")
            draw_overlay()
            cv2.imshow(WINDOW_NAME, frame_display)

    elif event == cv2.EVENT_MOUSEMOVE:
        # Redraw with updated crosshair + zoom
        draw_overlay()
        cv2.imshow(WINDOW_NAME, frame_display)


def grab_frame(source):
    """Grab a single frame from video, image, or RTSP stream."""
    # Check if it's an image
    if source.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.tiff')):
        frame = cv2.imread(source)
        if frame is None:
            print(f"ERROR: Could not read image: {source}")
            sys.exit(1)
        print(f"Loaded image: {source} ({frame.shape[1]}x{frame.shape[0]})")
        return frame

    # Detect if it's an RTSP stream
    is_rtsp = source.lower().startswith("rtsp://")

    if is_rtsp:
        print(f"Opening RTSP stream (this may take a few seconds)...")
        os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "timeout;10000000"
        cap = cv2.VideoCapture(source, cv2.CAP_FFMPEG)
    else:
        print(f"Opening video: {source}")
        cap = cv2.VideoCapture(source)

    if not cap.isOpened():
        print(f"ERROR: Could not open: {source}")
        if is_rtsp:
            print("  - Check that the camera IP is reachable (try pinging it)")
            print("  - Verify username/password are correct")
            print("  - Make sure RTSP port 554 is open")
        sys.exit(1)

    # Try to grab a few frames to get a stable one
    frame = None
    for _ in range(30 if is_rtsp else 10):
        ret, frame = cap.read()
        if ret:
            break

    cap.release()

    if frame is None:
        print("ERROR: Could not read any frame from the source.")
        sys.exit(1)

    print(f"✅ Captured frame: {frame.shape[1]}x{frame.shape[0]}")
    return frame


def save_points():
    """Print the selected points in config.py format."""
    if len(points) != 4:
        print(f"\n⚠️  Need 4 points, you have {len(points)}. Keep clicking!")
        return False

    source_points = [[p[0], p[1]] for p in points]

    print("\n" + "=" * 60)
    print("✅ CALIBRATION POINTS SELECTED!")
    print("=" * 60)
    print()
    print("Copy this into your config.py:")
    print()
    print(f"SOURCE_POINTS = {source_points}")
    print()
    print("Now measure the real-world WIDTH and HEIGHT of this region")
    print("in meters, and update these values:")
    print()
    print("WIDTH, HEIGHT = <width_in_meters>, <height_in_meters>")
    print('TARGET_POINTS = [[0, 0], [WIDTH, 0], [WIDTH, HEIGHT], [0, HEIGHT]]')
    print()
    print("=" * 60)
    print()
    print("💡 TIP: To measure the road region:")
    print("   - Use Google Maps 'Measure Distance' tool")
    print("   - Or physically measure the road with a tape/laser")
    print("   - WIDTH  = how wide the road section is (left to right)")
    print("   - HEIGHT = how deep the road section is (top to bottom of your region)")
    return True


def main():
    global frame_original, frame_display, points, show_grid

    parser = argparse.ArgumentParser(description="Pick 4 calibration points on a video frame (Precision Mode)")
    parser.add_argument("--source", type=str, default=None,
                        help="Path to video, image, or RTSP URL. Defaults to RTSP stream")
    args = parser.parse_args()

    # Determine source
    source = args.source
    if source is None:
        source = RTSP_URL
        print(f"Using default RTSP stream: rtsp://{CAM_USER}:****@{CAM_IP}:554/...")

    # Grab a frame
    frame_original = grab_frame(source)
    frame_display = frame_original.copy()

    # Setup window
    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
    h, w = frame_original.shape[:2]
    scale = min(1280 / w, 720 / h, 1.0)
    cv2.resizeWindow(WINDOW_NAME, int(w * scale), int(h * scale))
    cv2.setMouseCallback(WINDOW_NAME, mouse_callback)

    print("\n🎯 PRECISION MODE — Click 4 points on the road in this order:")
    print("   1. Top-Left of the road region")
    print("   2. Top-Right of the road region")
    print("   3. Bottom-Right of the road region")
    print("   4. Bottom-Left of the road region")
    print()
    print("   🔍 Zoom lens in top-right corner for pixel-perfect placement")
    print("   ➕ Crosshair follows your cursor")
    print("   📐 Alignment guides appear when lined up with existing points")
    print("   🔲 Press G to toggle grid overlay")
    print()

    draw_overlay()
    cv2.imshow(WINDOW_NAME, frame_display)

    while True:
        key = cv2.waitKey(1) & 0xFF

        if key == ord('q') or key == 27:  # Q or ESC
            print("Exited without saving.")
            break

        elif key == ord('r'):  # Reset
            points = []
            print("  All points reset.")
            draw_overlay()
            cv2.imshow(WINDOW_NAME, frame_display)

        elif key == ord('g'):  # Toggle grid
            show_grid = not show_grid
            print(f"  Grid: {'ON' if show_grid else 'OFF'}")
            draw_overlay()
            cv2.imshow(WINDOW_NAME, frame_display)

        elif key == ord('s'):  # Save
            if save_points():
                print("Press any key to close...")
                cv2.waitKey(0)
                break

        # Check if window was closed
        if cv2.getWindowProperty(WINDOW_NAME, cv2.WND_PROP_VISIBLE) < 1:
            break

    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
