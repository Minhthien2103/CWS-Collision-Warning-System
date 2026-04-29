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

    def __init__(self, fps=6.0, alpha=0.55, history=6, min_v_rel=0.4,
                 lateral_px_per_s=120.0):
        """
        fps            : effective processed frames per second (video_fps / frame_skip)
        alpha          : EMA factor for depth smoothing inside this class
        history        : number of depth samples to keep for regression
        min_v_rel      : minimum closing speed (m/s) to compute TTC (avoids Inf spam)
        lateral_px_per_s: max lateral pixel speed before tagging as cross-traffic
        """
        self.fps            = fps
        self.alpha          = alpha
        self.history        = history
        self.min_v_rel      = min_v_rel
        self.lateral_thresh = lateral_px_per_s

        self._depth_hist = {}   # obj_id → list[float]
        self._x_hist     = {}   # obj_id → list[float]

    # ------------------------------------------------------------------
    def update_and_calculate(self, obj_id, current_depth, bbox,
                             skip_lateral=False):
        """Update history and return (ttc_seconds, alert_level).

        skip_lateral : set True when the caller has already verified the object
                       is in the ego lane (e.g. via box_in_zone).  This skips
                       the lateral velocity gate which can produce false '--'
                       results for cars that have slight lateral drift.
        """
        """Update history and return (ttc_seconds, alert_level).

        alert_level is one of: "Danger", "Warning", "Safe", "Unknown"
        """
        if current_depth < 0:
            return float('inf'), "Unknown"

        center_x = (bbox[0] + bbox[2]) / 2.0

        if obj_id not in self._depth_hist:
            self._depth_hist[obj_id] = []
            self._x_hist[obj_id]     = []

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

        if len(hist) < 2:
            return float('inf'), "Unknown"

        dt   = 1.0 / self.fps
        n    = len(hist)
        t    = np.array([i * dt for i in range(n)])
        z    = np.array(hist)
        x    = np.array(self._x_hist[obj_id])

        # Exponential weights: most-recent frame gets weight e^4 ≈ 55×
        w = np.exp(np.linspace(0, 4, n))

        slope_z, _ = np.polyfit(t, z, 1, w=w)
        v_rel = -slope_z                          # positive = approaching

        # Lateral velocity gate (pixels/s)
        slope_x, _ = np.polyfit(t, x, 1, w=w)
        if abs(slope_x) > self.lateral_thresh:
            return float('inf'), "Unknown"        # crossing traffic

        if v_rel < self.min_v_rel:
            # Object stationary or moving away — no collision risk
            return float('inf'), "Safe"

        ttc = smoothed / v_rel

        if ttc < 2.0:
            level = "Danger"
        elif ttc < 4.0:
            level = "Warning"
        else:
            level = "Safe"

        return ttc, level

    # ------------------------------------------------------------------
    def remove_object(self, obj_id):
        self._depth_hist.pop(obj_id, None)
        self._x_hist.pop(obj_id, None)
