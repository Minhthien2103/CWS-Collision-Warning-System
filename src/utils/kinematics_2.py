import numpy as np

class TTCCalculator:
    """Time Headway calculator with cross-traffic detection.
    
    Calculates how many seconds it would take your car to cover the distance to 
    the vehicle in front, assuming it is stationary and you are moving at 
    'ego_speed'. Also tracks lateral pixel velocity per object to identify
    cross-traffic (cars crossing in front at intersections / red lights).
    """

    def __init__(self, assumed_ego_speed_kmh=60.0, fps=6.0, lateral_thresh=150.0):
        """
        assumed_ego_speed_kmh: Default ego speed in km/h
        fps: Effective processed frames per second (for lateral velocity calc)
        lateral_thresh: Lateral pixel speed (px/s) above which an object is
                        classified as cross-traffic
        """
        self.ego_speed_ms = assumed_ego_speed_kmh / 3.6
        self.fps = fps
        self.lateral_thresh = lateral_thresh
        
        # Per-object tracking for lateral velocity
        self._x_hist = {}       # obj_id -> list of center_x positions
        self._cross_ids = set() # IDs currently classified as cross-traffic
        
    def update_and_calculate(self, obj_id, current_depth, bbox, skip_lateral=False):
        """Returns (ttc_seconds, alert_level).
        
        Also internally tracks lateral velocity to detect cross-traffic.
        """
        if current_depth <= 0:
            return float('inf'), "Unknown"
        
        # Track lateral (horizontal) position history
        center_x = (bbox[0] + bbox[2]) / 2.0
        
        if obj_id not in self._x_hist:
            self._x_hist[obj_id] = []
        self._x_hist[obj_id].append(center_x)
        
        # Keep a rolling window of 10 frames
        if len(self._x_hist[obj_id]) > 10:
            self._x_hist[obj_id].pop(0)
        
        # Calculate lateral velocity if we have enough history
        is_cross_traffic = False
        if len(self._x_hist[obj_id]) >= 3:
            dt = 1.0 / self.fps
            n = len(self._x_hist[obj_id])
            t = np.array([i * dt for i in range(n)])
            x_pos = np.array(self._x_hist[obj_id])
            weights = np.linspace(1, 5, n)
            
            m_x, _ = np.polyfit(t, x_pos, 1, w=weights)
            v_x_pixels = abs(m_x)
            
            if v_x_pixels > self.lateral_thresh:
                is_cross_traffic = True
                self._cross_ids.add(obj_id)
            else:
                self._cross_ids.discard(obj_id)
        
        # Use a minimum speed floor so TTC always produces a number.
        # When truly stopped, TTC will be very large (clamped to 99.9s).
        speed = max(self.ego_speed_ms, 1.0)  # Floor at 1.0 m/s (~3.6 km/h)
        
        # Calculate Time Headway
        ttc = current_depth / speed
        ttc = max(0.0, min(99.9, ttc))

        if is_cross_traffic:
            level = "Cross-Traffic"
        elif ttc < 1.5:
            level = "Danger"
        elif ttc < 3.0:
            level = "Warning"
        else:
            level = "Safe"

        return ttc, level

    def set_ego_speed(self, speed_ms):
        """Update the internal ego speed dynamically (e.g. from optical flow)."""
        self.ego_speed_ms = speed_ms
    
    def get_cross_traffic_ids(self):
        """Return the set of object IDs currently classified as cross-traffic.
        
        This is used by EgoMotionEstimator to know when the ego car is likely
        stationary at an intersection.
        """
        return self._cross_ids.copy()

    def remove_object(self, obj_id):
        """Clean up history for objects no longer tracked."""
        self._x_hist.pop(obj_id, None)
        self._cross_ids.discard(obj_id)
