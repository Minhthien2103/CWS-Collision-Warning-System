import sys
import os
# Add project root to sys.path so 'src.*' imports work
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', '..'))


import cv2
import numpy as np
import time
from PIL import Image

from src.utils.sort import Sort
from src.utils.depth_estimator import DepthEstimator
from src.utils.kinematics_2 import TTCCalculator
from src.utils.ego_motion import EgoMotionEstimator

from src.detection.centernet.detector import CenterNetDetector
from src.config import BASE_PATH, NUM_CLASSES, SCORE_THRESH

CAMERA_HEIGHT = 1.65
HORIZON_RATIO = 0.45   # horizon at 45 % of frame height — typical for dashcam
FY_RATIO = 0.32        # lower  → depth smaller | higher → depth larger
FX_RATIO = 0.16        # apparent-size fallback focal length


def get_display_size():
    """Get safe display size based on screen resolution."""
    try:
        import tkinter as tk
        root = tk.Tk()
        root.withdraw()
        screen_w = root.winfo_screenwidth()
        screen_h = root.winfo_screenheight()
        root.destroy()
    except Exception:
        screen_w, screen_h = 1920, 1080

    max_w = int(screen_w * 0.90)
    max_h = int(screen_h * 0.88)
    disp_w = min(max_w, int(max_h * 16 / 9))
    disp_h = int(disp_w * 9 / 16)
    return disp_w, disp_h


def compute_safe_zone_contour(frame_shape, depth_est, lane_width=3.5, z_near=4.0, z_far=25.0):
    """Build a perspective-correct ego-lane trapezoid from camera intrinsics.

    Uses the Inverse Perspective Mapping (IPM) formula in reverse:
        v(Z) = cy + (camera_height * fy) / Z   → y pixel for distance Z
        u(Z) = cx ± (fx * lane_half) / Z        → x pixel for lane edge at Z

    The resulting trapezoid automatically follows the horizon and lane width
    for any video resolution, horizon height, focal length, and camera height.

    Args:
        frame_shape : (h, w, ...) of the target image
        depth_est   : DepthEstimator (must have called set_frame_size first)
        lane_width  : ego lane width in metres (standard road = 3.5 m)
        z_near      : closest depth shown in safe zone (m)  — bottom edge
        z_far       : furthest depth shown in safe zone (m) — top edge
    """
    h, w = frame_shape[:2]

    # Camera parameters
    fy  = depth_est.fy
    cy  = depth_est.cy
    fx  = depth_est.fx
    cx  = depth_est.cx
    cam_h = depth_est.camera_height
    half  = lane_width / 2.0

    def project(Z):
        """Return (y_pixel, x_left, x_right) for a ground strip at depth Z."""
        v   = cy + (cam_h * fy) / Z                   # y of ground contact
        u_l = cx - (fx * half) / Z                    # left  lane edge
        u_r = cx + (fx * half) / Z                    # right lane edge
        # Clip to frame
        v   = int(np.clip(v,   0, h))
        u_l = int(np.clip(u_l, 0, w))
        u_r = int(np.clip(u_r, 0, w))
        return v, u_l, u_r

    y_near, xl_near, xr_near = project(z_near)
    y_far,  xl_far,  xr_far  = project(z_far)

    # Always anchor the bottom edge to the frame bottom so the safe zone
    # appears to start right in front of the car (at the road directly below).
    # The x-coordinates are still physically correct from z_near.
    y_near = h

    return np.array([
        [xl_near, y_near],   # bottom-left  (frame bottom)
        [xr_near, y_near],   # bottom-right (frame bottom)
        [xr_far,  y_far],    # top-right    (far edge, perspective-correct)
        [xl_far,  y_far],    # top-left     (far edge, perspective-correct)
    ], np.int32).reshape((-1, 1, 2))


def draw_safe_zone(img, contour):
    """Draw a semi-transparent filled safe zone with a bright outline.

    Args:
        contour : precomputed (N,1,2) int32 contour from compute_safe_zone_contour
    """
    overlay = img.copy()
    cv2.fillPoly(overlay, [contour], (0, 100, 0))       
    cv2.addWeighted(overlay, 0.15, img, 0.85, 0, img)
    cv2.polylines(img, [contour], isClosed=True, color=(0, 255, 0), thickness=2)


def box_in_zone(x1, y1, x2, y2, contour):
    """Return True if the bottom edge of the box overlaps the safe zone polygon.
    Tests three points along the bottom edge of the box (left, centre, right).
    """
    test_points = [
        (int(x1),              int(y2)),
        (int((x1 + x2) / 2),  int(y2)),
        (int(x2),              int(y2)),
    ]
    for pt in test_points:
        if cv2.pointPolygonTest(contour, (float(pt[0]), float(pt[1])), False) >= 0:
            return True
    return False


def draw_label(img, text, x, y, bg_color, font_scale=0.6, thickness=1):
    """Draw a filled label above (x, y).  font_scale / thickness are adjustable."""
    font = cv2.FONT_HERSHEY_SIMPLEX
    (text_w, text_h), baseline = cv2.getTextSize(text, font, font_scale, thickness)
    pad = 4

    y_top = max(0, y - text_h - baseline - pad * 2)
    cv2.rectangle(img, (x - pad, y_top), (x + text_w + pad * 2, y + pad), bg_color, -1)
    cv2.rectangle(img, (x - pad, y_top), (x + text_w + pad * 2, y + pad), (255, 255, 255), 1)
    cv2.putText(img, text, (x, y - baseline - pad), font, font_scale, (255, 255, 255), thickness)


def scale_detections(detections, frame_shape, detector_input_size=512):
    """
    Scale detections from detector's normalized space to frame coordinates.

    The detector resizes all frames to 512x512, so we need to scale back to original size.
    """
    if len(detections) == 0:
        return detections

    frame_h, frame_w = frame_shape[:2]
    detections = detections.copy()

    detections[:, 0] = detections[:, 0] * frame_w / detector_input_size
    detections[:, 1] = detections[:, 1] * frame_h / detector_input_size
    detections[:, 2] = detections[:, 2] * frame_w / detector_input_size
    detections[:, 3] = detections[:, 3] * frame_h / detector_input_size

    detections[:, 0] = np.maximum(detections[:, 0], 0)
    detections[:, 1] = np.maximum(detections[:, 1], 0)
    detections[:, 2] = np.minimum(detections[:, 2], frame_w)
    detections[:, 3] = np.minimum(detections[:, 3], frame_h)

    return detections


def run_demo_video(video_path):
    """Run simplified video processing: detect cars, calculate distance and TTC - 30 FPS."""
    
    # Initialize detector
    try:
        detector = CenterNetDetector()
    except FileNotFoundError as e:
        print(f"Error loading detector: {e}")
        return
    
    print(f"Using device: {detector.device}")
    print(f"Detector confidence threshold: {detector.confidence_threshold}")
    # Temporarily lower threshold to check if that's the issue
    print(f"⚠️  Lowering confidence threshold from {detector.confidence_threshold} to 0.3 for testing")
    detector.confidence_threshold = 0.3
    
    # Open video
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"Error: Cannot open video {video_path}")
        return
    
    fps = cap.get(cv2.CAP_PROP_FPS)
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    print(f"Video: {frame_width}x{frame_height} @ {fps} FPS, {frame_count} frames")

    disp_w, disp_h = get_display_size()
    print(f"Display size: {disp_w}x{disp_h}")

    # Hardcode frame skip - detection takes 112ms, so frame_skip=5 gives ~24 FPS display
    frame_skip = 5  # Process every 5th frame only

    # Effective FPS seen by the TTC calculator = video FPS / frame_skip
    # e.g. 30 FPS video with frame_skip=5 → 6 FPS effective
    effective_fps = max(1.0, fps / frame_skip)

    print(f"Processing every {frame_skip} frame(s) | effective FPS for TTC: {effective_fps:.1f}")

    # DepthEstimator — tune these two knobs if distances look off:
    #   fy_ratio      : decrease if depth is too LARGE, increase if too SMALL (default 0.70)
    #   camera_height : physical dashcam height above road (metres)
    depth_estimator = DepthEstimator(
        camera_height=CAMERA_HEIGHT,    # dashcam on windshield (~1.2 m); KITTI roof cam = 1.65 m
        alpha=0.50,
        max_depth_jump=6.0,
    )

    depth_estimator.set_frame_size(
        frame_height, frame_width,
        horizon_ratio=HORIZON_RATIO,
        fy_ratio=FY_RATIO,
        fx_ratio=FX_RATIO,
    )

    # kinematics_2 uses an assumed constant ego speed to calculate Time Headway
    # Defaulting to 60 km/h. You can change this to match the approximate speed of the video.
    ttc_calculator = TTCCalculator(assumed_ego_speed_kmh=60.0)
    print(f"TTCCalculator: Assumed Ego Speed = 60.0 km/h (Always outputting TTC)")

    # Ego Motion Estimator (Optical Flow on road surface)
    # Using effective_fps means optical flow tracks over a longer time step.
    # This is crucial because frame-by-frame pixel movement is too tiny (1-2px)
    # and dominated by noise. Tracking across 5 frames creates a robust 15-20px movement.
    ego_motion_estimator = EgoMotionEstimator(depth_estimator, fps=effective_fps)
    print(f"EgoMotionEstimator: Tracking road surface at {effective_fps:.1f} FPS")

    # IMPORTANT: Adjust SORT tracker to handle frame skipping
    # max_age must be enough to survive missed detections across skipped frames
    tracker = Sort(max_age=frame_skip * 3, min_hits=1, iou_threshold=0.35)
    print(f"SORT tracker: max_age={frame_skip * 3} (allows 3 processed frames without new detection)")
    
    # Color map for TTC alert levels (OpenCV BGR format)
    color_map = {
        "Danger":  (0,   0,   255),   # Red
        "Warning": (0,   165, 255),   # Orange
        "Safe":    (0,   255, 0),     # Green
        "Unknown": (0,   200, 200),   # Cyan  (not yet enough history for TTC)
    }
    
    frame_idx = 0
    processed_count = 0

    # Overlay cache: populated on processed frames, replayed on skipped frames
    last_overlay = {}

    # Safe zone contour cache: computed once per processed frame using camera params,
    # reused on skipped frames.  Starts as a simple fallback until first detection runs.
    _h, _w = frame_height, frame_width
    _cy = depth_estimator.cy or _h * 0.45
    last_zone_contour = np.array([
        [int(_w * 0.40), _h], [int(_w * 0.60), _h],
        [int(_w * 0.55), int(_cy + (_h - _cy) * 0.1)],
        [int(_w * 0.45), int(_cy + (_h - _cy) * 0.1)],
    ], np.int32).reshape((-1, 1, 2))

    # FPS tracking for actual display framerate
    fps_times = []
    last_display_time = time.time()
    
    print(f"Using frame_skip={frame_skip}, so detector has {1000/112:.1f} FPS budget")
    print(f"Frame shape will be: {frame_height}x{frame_width}")
    
    # Timing tracking
    times = {
        "detect": [],
        "scale": [],
        "track": [],
        "distance": [],
        "ego_speed": [],
        "ttc": [],
        "draw": [],
        "display": []
    }
    
    print("Starting video processing (30 FPS target)...")
    current_ego_speed_ms = 13.89  # Default ~50 km/h
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        frame_idx += 1
        t_loop_start = time.time()
        
        # --- SKIPPED FRAME: replay the cached overlay (no color change = no blink) ---
        if frame_idx % frame_skip != 0:
            current_time = time.time()
            fps_times.append(current_time - last_display_time)
            last_display_time = current_time
            if len(fps_times) > 30:
                fps_times.pop(0)
            actual_fps = 1.0 / (np.mean(fps_times) if fps_times else 0.033)

            display_frame = cv2.resize(frame, (disp_w, disp_h))
            sx = disp_w / frame_width
            sy = disp_h / frame_height

            # Replay cached boxes
            for entry in last_overlay.values():
                bx1, by1, bx2, by2 = entry['box']
                color = entry['color']
                dx1, dy1 = int(bx1 * sx), int(by1 * sy)
                dx2, dy2 = int(bx2 * sx), int(by2 * sy)
                cv2.rectangle(display_frame, (dx1, dy1), (dx2, dy2),
                              color, entry['box_thick'])
                draw_label(display_frame, entry['label'], dx1, dy1 - 5,
                           color, font_scale=entry['fs'], thickness=1)

            # Keep Kalman filter state consistent (no visual output from this)
            tracker.update(np.empty((0, 6)))

            # Reuse cached contour (scaled to display size)
            scaled_contour = (last_zone_contour.astype(float)
                              * np.array([sx, sy])).astype(np.int32)
            draw_safe_zone(display_frame, scaled_contour)
            fps_text = f"FPS: {actual_fps:.1f}"
            cv2.putText(display_frame, fps_text, (disp_w - 200, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)
                        
            # speed_kmh = current_ego_speed_ms * 3.6
            # cv2.putText(display_frame, f"Ego Speed: {speed_kmh:.0f} km/h", (disp_w - 350, 80),
            #             cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 255), 2)

            cv2.imshow("CWS - Distance & TTC Detection", display_frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
            continue
        
        processed_count += 1
        
        # Calculate real-time ego speed using optical flow on the road surface
        # Now tracking across 5 skipped frames, yielding a larger, more stable pixel movement
        t_ego = time.time()
        current_ego_speed_ms = ego_motion_estimator.update(frame)
        times["ego_speed"].append((time.time() - t_ego) * 1000)
        
        ttc_calculator.set_ego_speed(current_ego_speed_ms)
        
        # Convert frame to PIL for detector
        img_pil = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        
        # Run detection
        t_detect = time.time()
        prediction = detector.detect(img_pil)
        times["detect"].append((time.time() - t_detect) * 1000)
        
        # Debug: Show raw detections before scaling
        # if processed_count <= 3:
        #     print(f"  RAW detection output (in 512x512 space): {len(prediction)} objects")
        #     if len(prediction) > 0:
        #         print(f"    First detection: {prediction[0]}")
        
        # Scale detections back to original frame size
        t_scale = time.time()
        prediction = scale_detections(prediction, frame.shape, detector_input_size=512)
        times["scale"].append((time.time() - t_scale) * 1000)
        
        # Debug: Show scaled detections
        # if processed_count <= 3:
        #     print(f"  SCALED detection output (in {frame_width}x{frame_height} space): {len(prediction)} objects")
        #     if len(prediction) > 0:
        #         print(f"    First detection: {prediction[0]}")
        #         print(f"    Frame bounds: x=[0,{frame_width}], y=[0,{frame_height}]")
        
        # if processed_count <= 3 or processed_count % 30 == 0:
        #     print(f"Frame {frame_idx} (processed #{processed_count}): detected {len(prediction)} objects")
        
        # Track objects
        t_track = time.time()
        tracked_objects = tracker.update(prediction)
        times["track"].append((time.time() - t_track) * 1000)
        
        # if processed_count <= 3 or processed_count % 30 == 0:
        #     print(f"Frame {frame_idx} (processed #{processed_count}): tracked {len(tracked_objects)} objects")
        #     if len(tracked_objects) > 0:
        #         print(f"  Tracked objects: {tracked_objects[:2]}")  # Show first 2
        
        # Cleanup state for dropped objects
        active_ids = set(int(obj[4]) for obj in tracked_objects) if len(tracked_objects) > 0 else set()
        if hasattr(run_demo_video, '_prev_ids'):
            for dropped_id in run_demo_video._prev_ids - active_ids:
                depth_estimator.remove_object(dropped_id)
                ttc_calculator.remove_object(dropped_id)
        run_demo_video._prev_ids = active_ids
        
        # Compute camera-aware safe zone and draw it FIRST (so boxes render on top)
        last_zone_contour = compute_safe_zone_contour(
            frame.shape, depth_estimator,
            lane_width=3.5, z_near=1.0, z_far=10.0
        )
        t_draw = time.time()
        draw_safe_zone(frame, last_zone_contour)
        times["draw"].append((time.time() - t_draw) * 1000)

        # Process each tracked object: calculate distance, TTC, and draw
        last_overlay.clear()
        for obj in tracked_objects:
            x1, y1, x2, y2, obj_id, obj_class = obj
            bbox = [x1, y1, x2, y2]

            t_dist = time.time()
            depth = depth_estimator.estimate_depth(bbox, obj_class, obj_id=obj_id)
            times["distance"].append((time.time() - t_dist) * 1000)

            t_ttc = time.time()
            ttc, alert_level = ttc_calculator.update_and_calculate(obj_id, depth, bbox)
            times["ttc"].append((time.time() - t_ttc) * 1000)

            in_zone = box_in_zone(x1, y1, x2, y2, last_zone_contour)
            color    = color_map.get(alert_level, (0, 200, 200))  # cyan fallback
            ttc_str  = f"{ttc:.1f}s" if ttc != float('inf') else "--"
            # Show '--' instead of 'Unknown' for cleaner display
            level_str = alert_level if alert_level != "Unknown" else "--"
            text     = f"D:{depth:.1f}m | TTC:{ttc_str} | {level_str}"

            if in_zone:
                box_thick, fs = 2, 0.6
                draw_color = color
            else:
                box_thick, fs = 1, 0.45
                draw_color = tuple(int(c * 0.6) for c in color)  # 40% dimmer

            cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), draw_color, box_thick)
            draw_label(frame, text, int(x1), int(y1) - 5, draw_color, font_scale=fs, thickness=1)

            # Save to cache so skipped frames can reproduce this exactly
            last_overlay[int(obj_id)] = {
                'box':       (x1, y1, x2, y2),
                'color':     draw_color,
                'label':     text,
                'box_thick': box_thick,
                'fs':        fs,
            }

        # Display frame
        t_disp = time.time()
        display_frame = cv2.resize(frame, (disp_w, disp_h))
        
        # Calculate actual display FPS
        current_time = time.time()
        fps_times.append(current_time - last_display_time)
        last_display_time = current_time
        if len(fps_times) > 30:
            fps_times.pop(0)
        actual_fps = 1.0 / (np.mean(fps_times) if fps_times else 0.033)
        
        # Draw FPS counter on top-right
        fps_text = f"FPS: {actual_fps:.1f}"
        cv2.putText(display_frame, fps_text, (disp_w - 200, 40), 
                   cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)
                   
        # speed_kmh = current_ego_speed_ms * 3.6
        # cv2.putText(display_frame, f"Ego Speed: {speed_kmh:.0f} km/h", (disp_w - 350, 80),
        #             cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 255), 2)
        
        cv2.imshow("CWS - Distance & TTC Detection", display_frame)
        times["display"].append((time.time() - t_disp) * 1000)
        
        total_frame_time = (time.time() - t_loop_start) * 1000
        
        if processed_count % 10 == 0:
            print(f"Processed {processed_count}/{frame_count // frame_skip} frames")
            print(f"  Frame time: {total_frame_time:.1f}ms total")
            print(f"    - Detection: {np.mean(times['detect'][-10:]):.1f}ms (BOTTLENECK)")
            print(f"    - Tracking:  {np.mean(times['track'][-10:]):.1f}ms")
            print(f"    - Ego Speed: {np.mean(times['ego_speed'][-10:]):.1f}ms")
            print(f"    - Distance:  {np.mean(times['distance'][-10:]):.1f}ms")
            print(f"    - TTC:       {np.mean(times['ttc'][-10:]):.1f}ms")
            print(f"    - Draw:      {np.mean(times['draw'][-10:]):.1f}ms")
            print(f"    - Display:   {np.mean(times['display'][-10:]):.1f}ms")
            print()
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    
    cap.release()
    cv2.destroyAllWindows()
    # print(f"\n=== FINAL TIMING SUMMARY ===")
    # print(f"Processed {processed_count} frames out of {frame_idx} total.")
    # print(f"Average times:")
    # print(f"  - Detection: {np.mean(times['detect']):.1f}ms  MAIN BOTTLENECK")
    # print(f"  - Tracking:  {np.mean(times['track']):.1f}ms")
    # print(f"  - Distance:  {np.mean(times['distance']):.1f}ms")
    # print(f"  - TTC:       {np.mean(times['ttc']):.1f}ms")
    # print(f"  - Draw:      {np.mean(times['draw']):.1f}ms")
    # print(f"  - Display:   {np.mean(times['display']):.1f}ms")
    # target_fps_time = 1000.0 / 30.0
    # print(f"\nTarget time per frame (30 FPS): {target_fps_time:.1f}ms")
    # print(f"Detection uses: {np.mean(times['detect']) / target_fps_time * 100:.0f}% of budget!")


if __name__ == '__main__':
    video_path = os.path.join(BASE_PATH, 'demo', 'demo_video', 'vid', 'vid_2.mp4')
    
    if not os.path.exists(video_path):
        print(f"Error: Video file '{video_path}' not found.")
    else:
        run_demo_video(video_path)