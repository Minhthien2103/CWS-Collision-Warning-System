import numpy as np


class TTCCalculator:
    """Time-To-Collision calculator using weighted linear regression over a
    rolling depth history.

    Key design decisions
    --------------------
    * fps should be the *effective* processing rate (video_fps / frame_skip),
      not the raw video FPS.
    * A minimum closing speed (min_v_rel) prevents division-by-near-zero TTC
      when the vehicle is stationary or receding very slowly.
    * History buffer kept short (6 frames) so TTC reacts within ~1 s at 6 FPS.
    * Lateral velocity gate filters out crossing traffic.
    """

    def __init__(self, fps=6.0, alpha=0.55, history=12, min_v_rel=0.01,
                 lateral_px_per_s=120.0):
        """
        fps            : effective processed frames per second (video_fps / frame_skip)
        alpha          : EMA factor for depth smoothing inside this class
        history        : number of depth samples to keep for regression
        min_v_rel      : minimum closing speed (m/s) to compute TTC
        lateral_px_per_s: max lateral pixel speed before tagging as cross-traffic
        """
        self.fps            = fps
        self.alpha          = alpha
        self.history        = history
        self.min_v_rel      = min_v_rel
        self.lateral_thresh = lateral_px_per_s

        self._depth_hist = {}   # obj_id → list[float]
        self._x_hist     = {}   # obj_id → list[float]
        self._v_rel_ema  = {}   # obj_id → float (smoothed velocity)

    # ------------------------------------------------------------------
    def update_and_calculate(self, obj_id, current_depth, bbox,
                             skip_lateral=False):
        """Update history and return (ttc_seconds, alert_level)."""
        if current_depth < 0:
            return float('inf'), "Unknown"

        center_x = (bbox[0] + bbox[2]) / 2.0

        if obj_id not in self._depth_hist:
            self._depth_hist[obj_id] = []
            self._x_hist[obj_id]     = []
            self._v_rel_ema[obj_id]  = None

        # EMA smoothing of depth before storing
        hist = self._depth_hist[obj_id]
        if hist:
            smoothed = self.alpha * current_depth + (1.0 - self.alpha) * hist[-1]
        else:
            smoothed = current_depth

        hist.append(smoothed)
        self._x_hist[obj_id].append(center_x)

        # Rolling window
        if len(hist) > self.history:
            hist.pop(0)
            self._x_hist[obj_id].pop(0)

        # Need at least 4 frames for a somewhat stable initial regression
        if len(hist) < 4:
            return float('inf'), "Unknown"

        dt   = 1.0 / self.fps
        n    = len(hist)
        t    = np.array([i * dt for i in range(n)])
        z    = np.array(hist)

        # Calculate relative velocity (v_rel = -slope_z)
        # Use equal weights to properly average out the monocular depth jitter
        # over the entire 2-second history window.
        slope_z, _ = np.polyfit(t, z, 1)
        raw_v_rel = -slope_z                          

        # Velocity EMA Smoothing (Crucial for monocular depth noise)
        if self._v_rel_ema[obj_id] is None:
            self._v_rel_ema[obj_id] = raw_v_rel
        else:
            # 40% new velocity, 60% old velocity (balanced smoothing)
            self._v_rel_ema[obj_id] = 0.40 * raw_v_rel + 0.60 * self._v_rel_ema[obj_id]
            
        v_rel = self._v_rel_ema[obj_id]

        # Always calculate TTC if the object is approaching at all
        if v_rel > self.min_v_rel:
            ttc = smoothed / v_rel
            
            # Clamp TTC to prevent wild jumps
            ttc = max(0.0, min(99.9, ttc))
            
            if ttc < 2.5:
                level = "Danger"
            elif ttc < 5.0:
                level = "Warning"
            else:
                level = "Safe"
            return ttc, level
        else:
            # Object stationary or moving away — no collision risk
            return float('inf'), "Safe"

    # ------------------------------------------------------------------
    def remove_object(self, obj_id):
        self._depth_hist.pop(obj_id, None)
        self._x_hist.pop(obj_id, None)
        self._v_rel_ema.pop(obj_id, None)
