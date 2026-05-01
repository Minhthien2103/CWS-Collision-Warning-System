class DepthEstimator:
    """Depth estimation (IPM primary, apparent-size fallback).

    Use set_frame_size() after opening the video.

    Tuning guide (if distances look wrong):
      - Depth too LARGE → decrease fy_ratio or camera_height
      - Depth too SMALL → increase fy_ratio or camera_height
      - Horizon at wrong height → adjust horizon_ratio (fraction of frame height)

    Typical dashcam defaults (fy_ratio=0.7, horizon_ratio=0.45, camera_height=1.2)
    work well for most consumer dashcams at any resolution.
    """

    def __init__(self, camera_height=1.2, alpha=0.50,
                 max_depth_jump=6.0, min_depth=1.0, max_depth=80.0):
        self.camera_height  = camera_height
        self.alpha          = alpha
        self.max_depth_jump = max_depth_jump
        self.min_depth      = min_depth
        self.max_depth      = max_depth

        # Set by set_frame_size()
        self.fy           = None
        self.cy           = None
        self.fx           = None
        self.cx           = None   # horizontal principal point (frame_width / 2)
        self.frame_height = None
        self.frame_width  = None

        # Apparent-size fallback heights (metres), KITTI class ids
        self.obj_heights = {1.0: 1.5, 2.0: 1.8, 3.0: 2.0, 4.0: 1.7, 5.0: 1.6}

        self._state = {}   # {obj_id: {'smoothed': float, 'prev': float}}

    # ------------------------------------------------------------------
    def set_frame_size(self, frame_height, frame_width,
                       horizon_ratio=0.45, fy_ratio=0.7, fx_ratio=0.55):
        """Configure for actual video resolution.

        horizon_ratio : cy = frame_height * horizon_ratio   (0.40–0.50)
        fy_ratio      : fy = frame_height * fy_ratio        (0.60–1.00)
        fx_ratio      : fx = frame_width  * fx_ratio        (apparent-size fallback)
        """
        self.cy           = frame_height * horizon_ratio
        self.fy           = frame_height * fy_ratio
        self.fx           = frame_width  * fx_ratio
        self.cx           = frame_width  / 2.0          # camera centered horizontally
        self.frame_height = frame_height
        self.frame_width  = frame_width

        # print(f"[DepthEstimator] {frame_width}x{frame_height} → "
        #       f"fy={self.fy:.0f}  cy={self.cy:.0f}  fx={self.fx:.0f}  "
        #       f"cam_h={self.camera_height}m")
        # print(f"  IPM range: {self._ipm_at(0.95):.1f}m (v_bot=95%fh) … "
        #       f"{self._ipm_at(0.50):.1f}m (v_bot=50%fh)")

    def _ipm_at(self, vb_frac):
        """Helper: IPM depth when v_bottom = vb_frac * frame_height."""
        dv = self.frame_height * vb_frac - self.cy
        return (self.camera_height * self.fy) / dv if dv > 0 else 999

    # ------------------------------------------------------------------
    def _ipm(self, bbox):
        """IPM depth (m).  Returns None when unreliable."""
        v_bottom = float(bbox[3])
        # Near frame bottom → ground contact clipped → IPM over-estimates
        if self.frame_height and v_bottom >= 0.94 * self.frame_height:
            return None
        dv = v_bottom - self.cy
        if dv < 8.0:   # at or above horizon
            return None
        return (self.camera_height * self.fy) / dv

    def _apparent(self, bbox, class_id):
        """Apparent-size depth (m).  Returns None on bad box."""
        ph = float(bbox[3] - bbox[1])
        if ph <= 0:
            return None
        return (self.fy * self.obj_heights.get(float(class_id), 1.5)) / ph

    # ------------------------------------------------------------------
    def estimate_depth(self, bbox, class_id, obj_id=None):
        """Return smoothed depth (m), or -1.0 on failure."""
        ipm = self._ipm(bbox)
        app = self._apparent(bbox, class_id)

        if ipm is None and app is None:
            return -1.0

        if ipm is not None and app is not None:
            # Blend: large dv → near ground plane → trust IPM more
            dv    = float(bbox[3]) - self.cy
            ipm_w = min(1.0, dv / (0.25 * self.fy))   # 1.0 when Z > ~6 m
            raw   = ipm_w * ipm + (1.0 - ipm_w) * app
        else:
            raw = ipm if ipm is not None else app

        raw = max(self.min_depth, min(self.max_depth, raw))

        if obj_id is None:
            return raw

        state = self._state.setdefault(obj_id, {'smoothed': None, 'prev': None})
        smoothed = (raw if state['smoothed'] is None
                    else self.alpha * raw + (1.0 - self.alpha) * state['smoothed'])
        state['smoothed'] = smoothed

        if state['prev'] is not None:
            delta = smoothed - state['prev']
            if abs(delta) > self.max_depth_jump:
                smoothed = (state['prev']
                            + self.max_depth_jump * (1 if delta > 0 else -1))
        state['prev'] = smoothed
        return smoothed

    def remove_object(self, obj_id):
        self._state.pop(obj_id, None)
