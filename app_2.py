"""
    Run:streamlit run app_2.py
"""
import io
import os
import sys
import json
import tempfile
import threading
import time
from pathlib import Path

import cv2
import numpy as np
import streamlit as st
from PIL import Image

# ── project root on path ──────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

SUPPORTED_MODELS = ["yolo", "centernet", "frcnn", "ssd", "hog_svm"]

# ══════════════════════════════════════════════════════════════════════════
# Page config & global CSS
# ══════════════════════════════════════════════════════════════════════════
st.set_page_config(
    page_title="CWS – Collision Warning System",
    page_icon="🚗",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600;700&display=swap');

html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0f0f1a 0%, #1a1a2e 100%);
    border-right: 1px solid #2d2d4e;
}

.sidebar-title {
    font-size: 1.4rem; font-weight: 700;
    background: linear-gradient(135deg, #667eea, #764ba2);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent;
    margin-bottom: 0.5rem;
}

.metric-card {
    background: linear-gradient(135deg, #1e1e3a, #2a2a4e);
    border: 1px solid #3d3d6e; border-radius: 12px;
    padding: 1.2rem 1.5rem; margin-bottom: 0.8rem;
    box-shadow: 0 4px 15px rgba(102,126,234,0.15);
}
.metric-card .label { font-size: 0.78rem; color: #8888aa; text-transform: uppercase; letter-spacing: 0.08em; }
.metric-card .value { font-size: 2rem; font-weight: 700; color: #e0e0ff; margin-top: 0.2rem; }
.metric-card .unit  { font-size: 0.9rem; color: #667eea; margin-left: 0.3rem; }

.section-header {
    font-size: 1.15rem; font-weight: 600; color: #c0c0f0;
    border-left: 3px solid #667eea; padding-left: 0.75rem;
    margin: 1.5rem 0 0.75rem;
}

.alert-danger  { background:#2d0a0a; border:1px solid #cc3333; border-radius:8px; padding:0.75rem 1rem; color:#ff6666; }
.alert-warning { background:#2d1a00; border:1px solid #cc7700; border-radius:8px; padding:0.75rem 1rem; color:#ffaa33; }
.alert-success { background:#0a2d0a; border:1px solid #33aa33; border-radius:8px; padding:0.75rem 1rem; color:#55cc55; }
.alert-info    { background:#0a1a2d; border:1px solid #3377cc; border-radius:8px; padding:0.75rem 1rem; color:#66aaff; }

.stButton > button {
    background: linear-gradient(135deg, #667eea, #764ba2);
    color: white; border: none; border-radius: 8px;
    font-weight: 600; padding: 0.5rem 1.5rem;
    transition: transform 0.15s, box-shadow 0.15s;
}
.stButton > button:hover {
    transform: translateY(-1px);
    box-shadow: 0 6px 20px rgba(102,126,234,0.4);
}

.per-class-row {
    display:flex; justify-content:space-between; align-items:center;
    background:#1e1e3a; border-radius:8px; padding:0.5rem 1rem;
    margin-bottom:0.4rem; border:1px solid #2d2d4e;
}

/* ── Loading / waiting animations ── */
@keyframes pulse-glow {
    0%,100% { box-shadow: 0 0 0 0 rgba(102,126,234,0.0); background: linear-gradient(135deg,#1a1a3a,#2a2a55); }
    50%      { box-shadow: 0 0 22px 4px rgba(102,126,234,0.35); background: linear-gradient(135deg,#22225a,#36367a); }
}
@keyframes shimmer {
    0%   { background-position: -400px 0; }
    100% { background-position:  400px 0; }
}
@keyframes spin {
    to { transform: rotate(360deg); }
}
@keyframes dot-bounce {
    0%,80%,100% { transform: scale(0.6); opacity:0.4; }
    40%          { transform: scale(1.1); opacity:1;   }
}

.loading-card {
    animation: pulse-glow 2s ease-in-out infinite;
    border: 1px solid #3d3d6e; border-radius: 14px;
    padding: 1.6rem 2rem; margin: 1rem 0;
    display: flex; align-items: center; gap: 1.4rem;
}
.loading-spinner {
    width: 36px; height: 36px;
    border: 3px solid #2d2d4e;
    border-top-color: #667eea;
    border-radius: 50%;
    animation: spin 0.8s linear infinite;
    flex-shrink: 0;
}
.loading-text {
    flex: 1;
}
.loading-text .phase  { font-size: 1rem; font-weight: 600; color: #c0c0f0; margin-bottom: 0.3rem; }
.loading-text .detail { font-size: 0.82rem; color: #7777aa; }
.loading-text .elapsed { font-size: 0.78rem; color: #555580; margin-top: 0.15rem; }

.dot-loader span {
    display: inline-block; width: 7px; height: 7px;
    background: #667eea; border-radius: 50%; margin: 0 2px;
}
.dot-loader span:nth-child(1) { animation: dot-bounce 1.2s ease-in-out 0s   infinite; }
.dot-loader span:nth-child(2) { animation: dot-bounce 1.2s ease-in-out 0.2s infinite; }
.dot-loader span:nth-child(3) { animation: dot-bounce 1.2s ease-in-out 0.4s infinite; }

.shimmer-bar {
    height: 6px; border-radius: 3px;
    background: linear-gradient(90deg,#1e1e3a 25%,#667eea 50%,#1e1e3a 75%);
    background-size: 400px 100%;
    animation: shimmer 1.6s ease-in-out infinite;
    margin-top: 0.5rem;
}
</style>
""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════
# Sidebar navigation
# ══════════════════════════════════════════════════════════════════════════
with st.sidebar:
    st.markdown('<div class="sidebar-title">🚗 CWS Platform</div>', unsafe_allow_html=True)
    st.caption("Collision Warning System")
    st.divider()

    page = st.radio(
        "Navigation",
        ["📊 Evaluate", "🎬 Demo"],
        label_visibility="collapsed",
    )
    st.divider()
    st.caption("CS231 – Nhập môn thị giác máy tính")


# ══════════════════════════════════════════════════════════════════════════
# Helper – metric card
# ══════════════════════════════════════════════════════════════════════════
def metric_card(label, value, unit=""):
    val_str = f"{value:.4f}" if isinstance(value, float) else (str(value) if value is not None else "N/A")
    st.markdown(f"""
    <div class="metric-card">
        <div class="label">{label}</div>
        <div class="value">{val_str}<span class="unit">{unit}</span></div>
    </div>""", unsafe_allow_html=True)


def section(title):
    st.markdown(f'<div class="section-header">{title}</div>', unsafe_allow_html=True)


def _loading_card(phase: str, detail: str, elapsed: float) -> str:
    """Return an animated HTML loading card (rendered on main thread only)."""
    mins, secs = divmod(int(elapsed), 60)
    t_str = f"{mins}:{secs:02d}" if mins else f"{secs}s"
    return f"""
    <div class="loading-card">
        <div class="loading-spinner"></div>
        <div class="loading-text">
            <div class="phase">{phase}</div>
            <div class="detail">{detail}</div>
            <div class="shimmer-bar"></div>
            <div class="elapsed">Elapsed: {t_str}</div>
        </div>
        <div class="dot-loader">
            <span></span><span></span><span></span>
        </div>
    </div>"""


# ══════════════════════════════════════════════════════════════════════════
# PAGE 1 – EVALUATE
# ══════════════════════════════════════════════════════════════════════════
if page == "📊 Evaluate":
    st.title("📊 Model Evaluation")
    st.markdown("Run quantitative evaluation on the KITTI validation split.")

    col_cfg, col_run = st.columns([2, 1])
    with col_cfg:
        model_sel = st.selectbox("Model", SUPPORTED_MODELS, key="eval_model")
        conf_thresh = st.slider("Confidence threshold", 0.1, 0.9, 0.3, 0.05, key="eval_conf")
        iou_thresh  = st.slider("IoU threshold",         0.1, 0.9, 0.5, 0.05, key="eval_iou")
        save_json   = st.checkbox("Save metrics to JSON", value=False)

    with col_run:
        st.markdown("<br><br>", unsafe_allow_html=True)
        run_eval = st.button("▶  Run Evaluation", use_container_width=False)

    if run_eval:
        status_ph = st.empty()
        prog_bar = st.progress(0, text="Initialising…")

        result = {"metrics": {}, "error": None, "log_lines": []}

        class _StreamCapture(io.StringIO):
            """Redirect stdout/stderr to result['log_lines'] only to keep terminal clean."""
            def write(self, s):
                if s.strip():
                    result["log_lines"].append(s.rstrip())
                return super().write(s)

        stream = _StreamCapture()

        def _run():
            old_out, old_err = sys.stdout, sys.stderr
            sys.stdout = sys.stderr = stream
            try:
                if model_sel == "yolo":
                    from src.detection.yolo.evaluate_model import evaluate_yolo_model, measure_latency
                    from src.detection.yolo.constants import DEFAULT_YOLO_BEST_PATH
                    from src.detection.yolo.prepare_kitti_data import get_kitti_train_config
                    kitti_cfg = get_kitti_train_config()
                    m = evaluate_yolo_model(
                        model_path=DEFAULT_YOLO_BEST_PATH,
                        data_yaml=kitti_cfg.processed_yolo_config_file_path,
                        val_images_dir=kitti_cfg.processed_yolo_valid_path / "images",
                        raw_label_dir=kitti_cfg.raw_labels_path,
                        calib_dir=kitti_cfg.raw_calib_path,
                        conf_thresh=conf_thresh, iou_thresh=iou_thresh,
                    )
                    lat = measure_latency(model_path=DEFAULT_YOLO_BEST_PATH,
                                         val_images_dir=kitti_cfg.processed_yolo_valid_path / "images",
                                         conf_thresh=conf_thresh)
                    m.update(lat)
                    result["metrics"].update(m)

                elif model_sel == "centernet":
                    from src.detection.centernet.evaluate_model import (
                        evaluate_centernet_model, measure_latency,
                        DEFAULT_CENTERNET_BEST_PATH, DEFAULT_VAL_IMAGES_DIR,
                        DEFAULT_LABEL_DIR, DEFAULT_CALIB_DIR,
                    )
                    m = evaluate_centernet_model(
                        model_path=DEFAULT_CENTERNET_BEST_PATH,
                        val_images_dir=DEFAULT_VAL_IMAGES_DIR,
                        label_dir=DEFAULT_LABEL_DIR, calib_dir=DEFAULT_CALIB_DIR,
                        conf_thresh=conf_thresh, iou_thresh=iou_thresh,
                    )
                    lat = measure_latency(model_path=DEFAULT_CENTERNET_BEST_PATH,
                                         val_images_dir=DEFAULT_VAL_IMAGES_DIR,
                                         conf_thresh=conf_thresh)
                    m.update(lat)
                    result["metrics"].update(m)

                else:
                    raise NotImplementedError(f"Evaluation for '{model_sel}' not yet wired into the web UI.")

            except Exception as exc:
                result["error"] = exc
            finally:
                sys.stdout, sys.stderr = old_out, old_err

        t = threading.Thread(target=_run, daemon=True)
        t.start()
        
        # ── Main-thread polling ─ ALL st.* calls happen here ──
        _start_eval = time.time()
        while t.is_alive():
            elapsed = time.time() - _start_eval
            # Update progress bar artificially or based on log lines
            prog_bar.progress(min(len(result["log_lines"]) / 200, 0.95), text="Running Inference…")
            # Show animated card instead of command logs
            status_ph.markdown(
                _loading_card("⚙  Evaluating Model…", f"Calculating mAP, IoU, and Latency on KITTI dataset for {model_sel.upper()}.", elapsed),
                unsafe_allow_html=True
            )
            time.sleep(0.3)
            
        status_ph.empty() # Clear loading animation
        prog_bar.progress(1.0, text="Done ✓")

        metrics = result["metrics"]
        error   = result["error"]

        if error:
            st.markdown(f'<div class="alert-danger">❌ {error}</div>', unsafe_allow_html=True)
        elif metrics:
            st.success("Evaluation complete!")

            # ── Main metrics ─────────────────────────────────────────────
            section("Detection Quality")
            c1, c2, c3, c4 = st.columns(4)
            with c1: metric_card("mAP",  metrics.get("mAP"),  "")
            with c2: metric_card("mIoU", metrics.get("mIoU"), "")
            with c3: metric_card("Distance MAE",  metrics.get("distance_mae"),  " m")
            with c4: metric_card("Distance RMSE", metrics.get("distance_rmse"), " m")

            section("Speed")
            c5, c6, c7 = st.columns(3)
            with c5: metric_card("Latency", metrics.get("latency_ms"), " ms/img")
            with c6: metric_card("FPS",     metrics.get("fps"),        " fps")
            with c7: metric_card("Images",  metrics.get("num_images"), "")

            # ── Per-class AP ─────────────────────────────────────────────
            per_cls = metrics.get("per_class_AP", {})
            if per_cls:
                section("Per-class AP")
                for cls_name, ap_val in per_cls.items():
                    pct = int(ap_val * 100)
                    bar_color = "#667eea" if ap_val >= 0.5 else ("#f59e0b" if ap_val >= 0.25 else "#ef4444")
                    st.markdown(f"""
                    <div class="per-class-row">
                        <span style="color:#c0c0f0;width:110px;display:inline-block">{cls_name}</span>
                        <div style="flex:1;background:#2d2d4e;border-radius:6px;height:14px;margin:0 1rem">
                            <div style="width:{pct}%;background:{bar_color};height:14px;border-radius:6px;
                                        transition:width 0.5s"></div>
                        </div>
                        <span style="color:#e0e0ff;font-weight:600;width:50px;text-align:right">{ap_val:.3f}</span>
                    </div>""", unsafe_allow_html=True)

            # ── JSON export ───────────────────────────────────────────────
            if save_json:
                json_str = json.dumps(metrics, indent=2)
                st.download_button("⬇  Download metrics.json", json_str,
                                   file_name=f"{model_sel}_metrics.json", mime="application/json")


# ══════════════════════════════════════════════════════════════════════════
# PAGE 2 – DEMO
# ══════════════════════════════════════════════════════════════════════════
elif page == "🎬 Demo":
    st.title("🎬 Video Demo")
    st.markdown("Upload a video, pick a model, and process it. Download the annotated output.")

    # ── Config sidebar panel ──────────────────────────────────────────────
    with st.expander("⚙  Demo Configuration", expanded=True):
        col_a, col_b = st.columns(2)
        with col_a:
            demo_model = st.selectbox("Model", SUPPORTED_MODELS, key="demo_model")
            conf_demo  = st.slider("Confidence threshold", 0.1, 0.9, 0.3, 0.05, key="demo_conf")
        with col_b:
            frame_skip  = st.slider("Frame skip (1 = every frame)", 1, 10, 1, key="demo_skip")
            show_stream = st.checkbox("Live preview while processing", value=True, key="demo_stream")

    uploaded = st.file_uploader("Upload video file", type=["mp4", "avi", "mov", "mkv"])

    if uploaded is not None:
        # Save to temp file
        tmp_in = tempfile.NamedTemporaryFile(suffix=".mp4", delete=False)
        tmp_in.write(uploaded.read())
        tmp_in.flush()
        tmp_in.close()
        input_path = tmp_in.name

        st.video(input_path)

        tmp_out = tempfile.NamedTemporaryFile(suffix="_out.mp4", delete=False)
        tmp_out.close()
        output_path = tmp_out.name

        run_demo_btn = st.button("▶  Process Video", use_container_width=False)

        if run_demo_btn:
            status_ph = st.empty()   # animated loading card
            prog      = st.progress(0, text="Loading model…")
            frame_ph  = st.empty() if show_stream else None
            status    = st.empty()

            # Shared state written ONLY by the thread, read ONLY by main thread.
            # Never call any st.* function from inside _run_demo().
            state = {
                "done":         False,
                "error":        None,
                "frame_idx":    0,
                "total":        1,
                "latest_frame": None,   # RGB numpy array for live preview
            }

            def _run_demo():
                try:
                    from src.demo.demo_video.demo_offline import (
                        get_detector, normalize_detections_for_demo,
                        compute_safe_zone_contour, draw_safe_zone, box_in_zone,
                        draw_label, CAMERA_HEIGHT, HORIZON_RATIO, FY_RATIO, FX_RATIO,
                        SAFE_ZONE_LANE_WIDTH, SAFE_ZONE_Z_NEAR, SAFE_ZONE_Z_FAR,
                        CLASS_NAMES,
                    )
                    from src.utils.sort import Sort
                    from src.utils.depth_estimator import DepthEstimator
                    from src.utils.kinematics_2 import TTCCalculator
                    from src.utils.ego_motion import EgoMotionEstimator

                    detector = get_detector(model_name=demo_model,
                                            confidence_threshold=conf_demo)

                    cap     = cv2.VideoCapture(input_path)
                    fps_vid = cap.get(cv2.CAP_PROP_FPS) or 30.0
                    total_f = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                    fw      = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                    fh      = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                    state["total"] = max(total_f, 1)

                    fourcc = (
                        cv2.VideoWriter_fourcc(*"avc1")   # H.264 — required for browser playback
                        if cv2.VideoWriter_fourcc(*"avc1") != -1
                        else cv2.VideoWriter_fourcc(*"mp4v")  # fallback
                    )
                    writer = cv2.VideoWriter(output_path, fourcc, fps_vid, (fw, fh))

                    eff_fps   = max(1.0, fps_vid / frame_skip)
                    depth_est = DepthEstimator(camera_height=CAMERA_HEIGHT,
                                               alpha=0.50, max_depth_jump=6.0)
                    depth_est.set_frame_size(fh, fw, horizon_ratio=HORIZON_RATIO,
                                             fy_ratio=FY_RATIO, fx_ratio=FX_RATIO)
                    ttc_calc   = TTCCalculator(assumed_ego_speed_kmh=40.0, fps=eff_fps)
                    ego_motion = EgoMotionEstimator(depth_est, fps=eff_fps)
                    tracker    = Sort(max_age=frame_skip * 3, min_hits=1,
                                      iou_threshold=0.35)

                    color_map = {
                        "Danger":  (0, 0, 255),   "Warning": (0, 165, 255),
                        "Safe":    (0, 255, 0),    "Unknown": (0, 200, 200),
                    }

                    last_overlay = {}
                    prev_ids     = set()
                    last_contour = compute_safe_zone_contour(
                        (fh, fw, 3), depth_est,
                        lane_width=SAFE_ZONE_LANE_WIDTH,
                        z_near=SAFE_ZONE_Z_NEAR, z_far=SAFE_ZONE_Z_FAR,
                    )
                    frame_idx    = 0
                    preview_every = max(frame_skip * 5, 5)

                    while True:
                        ret, frame = cap.read()
                        if not ret:
                            break
                        frame_idx += 1
                        state["frame_idx"] = frame_idx

                        # ── Skipped frames ────────────────────────────────
                        if frame_idx % frame_skip != 0:
                            tracker.update(np.empty((0, 6), dtype=np.float32))
                            draw_safe_zone(frame, last_contour)
                            for entry in last_overlay.values():
                                x1, y1, x2, y2 = entry["box"]
                                cv2.rectangle(frame, (int(x1), int(y1)),
                                              (int(x2), int(y2)),
                                              entry["color"], entry["box_thick"])
                                draw_label(frame, entry["label"],
                                           int(x1), int(y1) - 5,
                                           entry["color"], font_scale=entry["fs"])
                            writer.write(frame)
                            continue

                        # ── Processed frames ──────────────────────────────
                        last_bboxes = [e["box"] for e in last_overlay.values()]
                        cross_ids   = (ttc_calc.get_cross_traffic_ids()
                                       if hasattr(ttc_calc, "get_cross_traffic_ids")
                                       else set())
                        ego_speed   = ego_motion.update(frame, bboxes=last_bboxes,
                                                        cross_traffic_ids=cross_ids)
                        ttc_calc.set_ego_speed(ego_speed)

                        img_pil = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                        raw_det = detector.detect(img_pil)
                        preds   = normalize_detections_for_demo(demo_model, raw_det,
                                                                frame.shape)
                        tracked = tracker.update(preds)

                        active_ids = {int(o[4]) for o in tracked} if len(tracked) else set()
                        for did in prev_ids - active_ids:
                            depth_est.remove_object(did)
                            ttc_calc.remove_object(did)
                        prev_ids = active_ids

                        last_contour = compute_safe_zone_contour(
                            frame.shape, depth_est,
                            lane_width=SAFE_ZONE_LANE_WIDTH,
                            z_near=SAFE_ZONE_Z_NEAR, z_far=SAFE_ZONE_Z_FAR,
                        )
                        draw_safe_zone(frame, last_contour)
                        last_overlay.clear()

                        for obj in tracked:
                            x1, y1, x2, y2, obj_id, obj_cls = obj
                            bbox     = [x1, y1, x2, y2]
                            cls_name = CLASS_NAMES.get(int(obj_cls), "Unknown")
                            depth    = depth_est.estimate_depth(bbox, obj_cls,
                                                                obj_id=obj_id)
                            in_zone  = box_in_zone(x1, y1, x2, y2, last_contour)
                            ttc, lvl = ttc_calc.update_and_calculate(
                                obj_id=obj_id, current_depth=depth, bbox=bbox)

                            if in_zone:
                                draw_color = color_map.get(lvl, (0, 200, 200))
                                ttc_str    = f"{ttc:.1f}s" if np.isfinite(ttc) else "--"
                                text = (f"#{int(obj_id)} {cls_name} | "
                                        f"D:{depth:.1f}m | TTC:{ttc_str} | {lvl}")
                                bt, fs = 2, 0.55
                            else:
                                draw_color = (120, 120, 120)
                                text = f"#{int(obj_id)} {cls_name} | D:{depth:.1f}m"
                                bt, fs = 1, 0.42

                            cv2.rectangle(frame, (int(x1), int(y1)),
                                          (int(x2), int(y2)), draw_color, bt)
                            draw_label(frame, text, int(x1), int(y1) - 5,
                                       draw_color, font_scale=fs)
                            last_overlay[int(obj_id)] = {
                                "box": (x1, y1, x2, y2), "color": draw_color,
                                "label": text, "box_thick": bt, "fs": fs,
                            }

                        writer.write(frame)

                        # Write latest preview frame (RGB) to shared state —
                        # the MAIN thread will call st.image(), not us.
                        if show_stream and frame_idx % preview_every == 0:
                            state["latest_frame"] = cv2.cvtColor(
                                frame, cv2.COLOR_BGR2RGB)

                    cap.release()
                    writer.release()

                except Exception as exc:
                    state["error"] = exc
                finally:
                    state["done"] = True

            t = threading.Thread(target=_run_demo, daemon=True)
            t.start()

            # ── Main-thread polling loop ──────────────────────────────────
            # ALL Streamlit UI calls happen here, on the main thread.
            _DEMO_PHASES = [
                ("📥  Loading model…",         "Importing detector and allocating GPU memory"),
                ("🎥  Reading video frames…",    "Opening video stream and probing metadata"),
                ("🔍  Detecting objects…",       "Running the neural network on each frame"),
                ("📍  Tracking & depth est.…",   "SORT tracking + monocular depth estimation"),
                ("⏱️  TTC calculation…",         "Computing time-to-collision for safe-zone objects"),
                ("✍️  Writing output video…",   "Encoding annotated frames with H.264"),
            ]
            _start = time.time()
            _phase_idx = 0
            while not state["done"]:
                elapsed = time.time() - _start
                fi  = state["frame_idx"]
                tot = state["total"]
                pct = fi / max(tot, 1)
                # Derive phase from progress percentage
                if fi == 0:
                    _phase_idx = 0
                elif pct < 0.15:
                    _phase_idx = 1
                elif pct < 0.50:
                    _phase_idx = 2
                elif pct < 0.80:
                    _phase_idx = 3
                elif pct < 0.95:
                    _phase_idx = 4
                else:
                    _phase_idx = 5
                phase_label, phase_detail = _DEMO_PHASES[_phase_idx]
                status_ph.markdown(
                    _loading_card(phase_label, phase_detail, elapsed),
                    unsafe_allow_html=True,
                )
                prog.progress(
                    min(pct, 0.99),
                    text=f"Frame {fi}/{tot} — {int(pct*100)} %",
                )
                if show_stream and frame_ph and state["latest_frame"] is not None:
                    frame_ph.image(state["latest_frame"], channels="RGB",
                                   use_container_width=False)
                time.sleep(0.4)

            # ── Final result ──────────────────────────────────────────────
            total_time = time.time() - _start
            status_ph.empty()   # clear animated loading card
            if state["error"]:
                prog.progress(1.0, text="Failed ✗")
                st.markdown(
                    f'<div class="alert-danger">❌ {state["error"]}</div>',
                    unsafe_allow_html=True)
            else:
                prog.progress(1.0, text="Done ✓")
                status.success("Processing complete!")
                
                # Hiển thị tổng thời gian xử lý
                mins, secs = divmod(int(total_time), 60)
                time_str = f"{mins} phút {secs} giây" if mins else f"{total_time:.2f} giây"
                st.info(f"⏱️ **Tổng thời gian xử lý:** {time_str}")

                if os.path.exists(output_path) and os.path.getsize(output_path) > 0:
                    section("Output Video")
                    with open(output_path, "rb") as f:
                        video_bytes = f.read()
                    # Pass bytes so Streamlit serves it directly — works even
                    # when the temp file path is not in Streamlit's static root.
                    st.video(video_bytes)
                    st.download_button(
                        "⬇  Download annotated video",
                        video_bytes,
                        file_name=f"cws_{demo_model}_output.mp4",
                        mime="video/mp4",
                    )
                else:
                    st.markdown(
                        '<div class="alert-warning">⚠ Output file is empty. '
                        'Check the terminal for details.</div>',
                        unsafe_allow_html=True)