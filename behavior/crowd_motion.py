import cv2
import numpy as np

class CrowdMotion:
    def __init__(self):
        self.prev_gray = None

    def compute(self, frame):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        if self.prev_gray is None:
            self.prev_gray = gray
            return 0.0

        flow = cv2.calcOpticalFlowFarneback(
            self.prev_gray, gray, None,
            0.5, 3, 15, 3, 5, 1.2, 0
        )

        magnitude = np.linalg.norm(flow, axis=2)
        self.prev_gray = gray
        return np.mean(magnitude)
