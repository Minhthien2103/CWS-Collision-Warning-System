class TTCCalculator:
    """Alternative 'Time To Collision' (actually Time Headway) calculator.
    
    Instead of calculating relative velocity between two moving vehicles, this
    calculates how many seconds it would take your car to cover the distance to 
    the vehicle in front of you, assuming the vehicle in front is completely 
    stationary and you are moving at a constant 'ego_speed'.
    
    This guarantees that there will ALWAYS be a TTC number displayed as long 
    as there is a distance measurement.
    """

    def __init__(self, assumed_ego_speed_kmh=60.0):
        """
        assumed_ego_speed_kmh: Your car's estimated speed in km/h. 
                               Default is 60 km/h.
        """
        # Convert km/h to m/s (1 km/h = 1/3.6 m/s)
        self.ego_speed_ms = assumed_ego_speed_kmh / 3.6

    def update_and_calculate(self, obj_id, current_depth, bbox, skip_lateral=False):
        """Returns (ttc_seconds, alert_level) based on assumed ego speed."""
        
        # If the depth is invalid, return unknown
        if current_depth <= 0:
            return float('inf'), "Unknown"

        # Calculate "TTC" (Time Headway)
        # Time = Distance / Speed
        ttc = current_depth / self.ego_speed_ms

        # Clamp TTC between 0 and 99.9 for display purposes
        ttc = max(0.0, min(99.9, ttc))

        # Alert levels based on seconds to reach that stationary position
        if ttc < 1.5:
            level = "Danger"
        elif ttc < 3.0:
            level = "Warning"
        else:
            level = "Safe"

        return ttc, level

    def set_ego_speed(self, speed_ms):
        """Update the internal ego speed dynamically (e.g. from optical flow)."""
        self.ego_speed_ms = speed_ms

    def remove_object(self, obj_id):
        # We don't need history for this calculation, so this is just 
        # a dummy method to remain compatible with demo_offline.py
        pass
