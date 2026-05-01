import numpy as np
import os

class Calibration:
    """
    Parses a KITTI calibration file.

    Supports two formats:
      - KITTI object benchmark : keys are 'P0:', 'P1:', 'P2:', 'P3:'
      - KITTI raw data         : keys are 'P_rect_00:', 'P_rect_02:', etc.

    The left-colour camera projection matrix is always available as self.P2.
    """

    def __init__(self, calib_file):
        self.calib_file = calib_file
        self.P0, self.P1, self.P2, self.P3 = self.read_calib_file()

    def read_calib_file(self):
        with open(self.calib_file, 'r') as f:
            lines = f.readlines()

        P0 = P1 = P2 = P3 = None
        for line in lines:
            line = line.strip()
            if not line or ':' not in line:
                continue
            key, _, vals = line.partition(':')
            key = key.strip()
            nums = [float(x) for x in vals.split()]
            if len(nums) != 12:
                continue
            mat = np.array(nums).reshape(3, 4)

            if key in ('P0', 'P_rect_00'):
                P0 = mat
            elif key in ('P1', 'P_rect_01'):
                P1 = mat
            elif key in ('P2', 'P_rect_02'):
                P2 = mat
            elif key in ('P3', 'P_rect_03'):
                P3 = mat

        return P0, P1, P2, P3

    def get_focal_length_x(self, camera_id=2):
        """Return fx from the chosen camera's projection matrix."""
        if camera_id == 2 and self.P2 is not None:
            return float(self.P2[0, 0])
        elif camera_id == 3 and self.P3 is not None:
            return float(self.P3[0, 0])
        return None

    def get_camera_intrinsics(self, camera_id=2):
        """
        Return (fx, fy, cx, cy) from the projection matrix of the chosen camera.

        These are the intrinsics for the *original* image resolution.
        """
        P = self.P2 if camera_id == 2 else self.P3
        if P is None:
            return None
        fx = float(P[0, 0])
        fy = float(P[1, 1])
        cx = float(P[0, 2])
        cy = float(P[1, 2])
        return fx, fy, cx, cy
