import cv2
import numpy as np

class EgoMotionEstimator:
    """Estimates ego vehicle speed by tracking optical flow of the road surface.
    
    Uses Inverse Perspective Mapping (IPM) to convert vertical pixel movement
    of features on the road surface into physical forward velocity.
    """
    
    def __init__(self, depth_est, fps=30.0):
        self.depth_est = depth_est
        self.dt = 1.0 / fps
        self.prev_gray = None
        self.prev_pts = None
        
        # Feature parameters for Shi-Tomasi corner detection
        self.feature_params = dict(maxCorners=150,
                                   qualityLevel=0.05,
                                   minDistance=7,
                                   blockSize=7)
                                   
        # Lucas Kanade optical flow parameters
        self.lk_params = dict(winSize=(21, 21),
                              maxLevel=3,
                              criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 10, 0.03))
                              
        # Default starting speed (e.g. 50 km/h) to avoid a slow ramp-up
        self.ego_speed_ms = 13.89  
        self.frames_since_detect = 0
        
    def update(self, frame):
        """Processes a new frame and returns the smoothed ego speed in m/s."""
        h, w = frame.shape[:2]
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        # Create a mask to ONLY detect features on the road surface directly in front
        # Avoid the horizon, sky, hood of the car, and extreme edges (sidewalks/trees)
        mask = np.zeros_like(gray)
        
        cy = int(self.depth_est.cy) if self.depth_est.cy else int(h * 0.45)
        top = int(cy + h * 0.15)      # Just below the horizon
        bottom = int(h * 0.7)        # Raised to 65% to STRICTLY avoid the hood and dashboard reflections!
        left = int(w * 0.3)          # Narrow central band to avoid changing lanes
        right = int(w * 0.7)
    
        mask[top:bottom, left:right] = 255
        
        # Re-detect features if we lost them or every 10 frames to keep them fresh
        if self.prev_gray is None or self.prev_pts is None or len(self.prev_pts) < 15 or self.frames_since_detect > 10:
            self.prev_pts = cv2.goodFeaturesToTrack(gray, mask=mask, **self.feature_params)
            self.prev_gray = gray
            self.frames_since_detect = 0
            return self.ego_speed_ms
            
        self.frames_since_detect += 1
        
        # Calculate optical flow
        curr_pts, status, err = cv2.calcOpticalFlowPyrLK(self.prev_gray, gray, self.prev_pts, None, **self.lk_params)
        
        # Select good points
        if curr_pts is not None and status is not None:
            good_new = curr_pts[status == 1]
            good_old = self.prev_pts[status == 1]
            
            velocities = []
            for new, old in zip(good_new, good_old):
                y_new = float(new[1])
                y_old = float(old[1])
                
                dx = abs(new[0] - old[0])
                dy = y_new - y_old
                
                # Filter: Vertical movement must be > 5.0 pixels to ignore hood vibrations and noise!
                # Filter: Vertical movement must be greater than horizontal (not a car changing lanes)
                if dy > 5.0 and dx < dy * 1.5: 
                    try:
                        # Convert y_pixel to physical Z distance using IPM
                        z_old = (self.depth_est.camera_height * self.depth_est.fy) / (y_old - self.depth_est.cy)
                        z_new = (self.depth_est.camera_height * self.depth_est.fy) / (y_new - self.depth_est.cy)
                        
                        dz = z_old - z_new # Positive distance moved forward
                        v = dz / self.dt
                        
                        # Clamp physically reasonable speeds (2 km/h to 180 km/h)
                        if 0.5 < v < 50.0: 
                            velocities.append(v)
                    except ZeroDivisionError:
                        continue
                        
            if len(velocities) >= 3:
                # Use median to heavily reject outliers (e.g. cars moving in the road ROI)
                median_v = np.median(velocities)
                
                # EMA smoothing (20% new, 80% old) to keep speed extremely stable
                self.ego_speed_ms = 0.20 * median_v + 0.80 * self.ego_speed_ms
                
            # Update for next frame
            self.prev_gray = gray
            self.prev_pts = good_new.reshape(-1, 1, 2)
            
        return self.ego_speed_ms
