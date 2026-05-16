import cv2
import numpy as np

class EgoMotionEstimator:
    """Estimates ego vehicle speed by tracking optical flow of the road surface.
    
    Uses Inverse Perspective Mapping (IPM) to convert vertical pixel movement
    of features on the road surface into physical forward velocity.
    
    Performance: downscales the frame before processing to reduce computation.
    Cross-traffic awareness: accepts bounding boxes and cross-traffic IDs.
    """
    
    def __init__(self, depth_est, fps=30.0, scale=0.25):
        """
        depth_est: DepthEstimator instance (for camera parameters)
        fps: effective processed frames per second
        scale: downscale factor (0.25 = quarter resolution, 16x fewer pixels)
        """
        self.depth_est = depth_est
        self.dt = 1.0 / fps
        self.scale = scale
        self.prev_gray = None
        self.prev_pts = None
        
        # Feature parameters for Shi-Tomasi corner detection
        self.feature_params = dict(maxCorners=80,
                                   qualityLevel=0.05,
                                   minDistance=5,
                                   blockSize=5)
                                   
        # Lucas Kanade optical flow parameters (smaller window for smaller image)
        self.lk_params = dict(winSize=(15, 15),
                              maxLevel=2,
                              criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 10, 0.03))
                              
        # Start at 0 — the system must earn its speed from real measurements
        self.ego_speed_ms = 0.0
        self.frames_since_detect = 0
        self.stationary_frames = 0
        
        # Cross-traffic detection state
        self._cross_traffic_count = 0
        
    def _build_mask(self, gray_small, bboxes=None):
        """Build ROI mask on the downscaled image."""
        h, w = gray_small.shape[:2]
        mask = np.zeros_like(gray_small)
        
        # Scale camera parameters to the small image
        s = self.scale
        cy_s = (self.depth_est.cy * s) if self.depth_est.cy else int(h * 0.45)
        
        top = int(cy_s + h * 0.20)
        bottom = int(h * 0.65)
        left = int(w * 0.35)
        right = int(w * 0.65)
        mask[top:bottom, left:right] = 255
        
        # Punch out detected vehicle bounding boxes (scaled down)
        if bboxes is not None:
            pad = int(10 * s)
            for bbox in bboxes:
                bx1 = max(0, int(bbox[0] * s) - pad)
                by1 = max(0, int(bbox[1] * s) - pad)
                bx2 = min(w, int(bbox[2] * s) + pad)
                by2 = min(h, int(bbox[3] * s) + pad)
                mask[by1:by2, bx1:bx2] = 0
                
        return mask
        
    def update(self, frame, bboxes=None, cross_traffic_ids=None):
        """Processes a new frame and returns the smoothed ego speed in m/s."""
        # Downscale for speed
        small = cv2.resize(frame, None, fx=self.scale, fy=self.scale, 
                           interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        
        h, w = gray.shape[:2]
        s = self.scale
        
        # Scaled camera parameters for IPM calculation
        fy_s = self.depth_est.fy * s
        cy_s = self.depth_est.cy * s if self.depth_est.cy else h * 0.45
        cam_h = self.depth_est.camera_height
        
        # Build mask with vehicle regions excluded
        mask = self._build_mask(gray, bboxes)
        
        # Cross-traffic signal
        n_cross = len(cross_traffic_ids) if cross_traffic_ids else 0
        if n_cross >= 2:
            self._cross_traffic_count += 1
        else:
            self._cross_traffic_count = max(0, self._cross_traffic_count - 1)
        
        if self._cross_traffic_count >= 3:
            self.ego_speed_ms *= 0.5
            if self.ego_speed_ms < 0.5:
                self.ego_speed_ms = 0.0
            self.prev_gray = gray
            self.prev_pts = cv2.goodFeaturesToTrack(gray, mask=mask, **self.feature_params)
            return self.ego_speed_ms
        
        # Re-detect features if needed
        if self.prev_gray is None or self.prev_pts is None or len(self.prev_pts) < 5 or self.frames_since_detect > 10:
            self.prev_pts = cv2.goodFeaturesToTrack(gray, mask=mask, **self.feature_params)
            self.prev_gray = gray
            self.frames_since_detect = 0
            return self.ego_speed_ms
            
        self.frames_since_detect += 1
        
        # Calculate optical flow on the small image
        curr_pts, status, err = cv2.calcOpticalFlowPyrLK(
            self.prev_gray, gray, self.prev_pts, None, **self.lk_params)
        
        if curr_pts is not None and status is not None:
            good_new = curr_pts[status == 1]
            good_old = self.prev_pts[status == 1]
            
            # Filter out points that ended up inside a vehicle bbox (scaled)
            if bboxes is not None and len(bboxes) > 0:
                keep = np.ones(len(good_new), dtype=bool)
                for bbox in bboxes:
                    bx1 = bbox[0] * s - 5
                    by1 = bbox[1] * s - 5
                    bx2 = bbox[2] * s + 5
                    by2 = bbox[3] * s + 5
                    in_box = ((good_new[:, 0] >= bx1) & (good_new[:, 0] <= bx2) &
                              (good_new[:, 1] >= by1) & (good_new[:, 1] <= by2))
                    keep &= ~in_box
                good_new = good_new[keep]
                good_old = good_old[keep]
            
            velocities = []
            for new, old in zip(good_new, good_old):
                y_new = float(new[1])
                y_old = float(old[1])
                
                dx = abs(new[0] - old[0])
                dy = y_new - y_old
                
                # Filter 1: Reject horizontal motion (cross-traffic)
                if dx > 2.0 and dx > dy * 0.8:
                    continue
                
                # Filter 2: Record stationary points
                # Note: threshold scaled down since image is smaller
                if dy <= 1.0:
                    velocities.append(0.0)
                    continue
                    
                # Filter 3: Physics calculation using scaled camera params
                if dy > 1.0 and dx < dy * 0.8:
                    try:
                        z_old = (cam_h * fy_s) / (y_old - cy_s)
                        z_new = (cam_h * fy_s) / (y_new - cy_s)
                        
                        dz = z_old - z_new 
                        v = dz / self.dt
                        
                        if 0.5 < v < 50.0: 
                            velocities.append(v)
                    except ZeroDivisionError:
                        continue
                        
            if len(velocities) >= 3:
                median_v = np.median(velocities)
                
                if median_v < 0.5:  
                    self.stationary_frames += 1
                    if self.stationary_frames > 3:
                        self.ego_speed_ms = 0.0 
                    else:
                        self.ego_speed_ms = 0.5 * self.ego_speed_ms
                else:
                    self.stationary_frames = 0
                    self.ego_speed_ms = 0.40 * median_v + 0.60 * self.ego_speed_ms
            else:
                self.stationary_frames += 1
                if self.stationary_frames > 5:
                    self.ego_speed_ms = 0.0
                else:
                    self.ego_speed_ms = 0.80 * self.ego_speed_ms
                    
            self.prev_gray = gray
            self.prev_pts = good_new.reshape(-1, 1, 2) if len(good_new) > 0 else None
            
        return self.ego_speed_ms

