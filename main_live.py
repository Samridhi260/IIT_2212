import cv2
import numpy as np

from pose.pose_extractor import PoseExtractor
from behavior.pose_ratio import pose_ratio
from behavior.micro_routine import detect_micro_routine
from behavior.crowd_motion import CrowdMotion
from behavior.risk_engine import risk_score
from utils.smoothing import ema

cap = cv2.VideoCapture(0)
pose = PoseExtractor()
crowd = CrowdMotion()

ratios = []

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.resize(frame, (640, 480))
    timestamp_ms = int(cap.get(cv2.CAP_PROP_POS_MSEC))
    keypoints = pose.extract(frame, timestamp_ms)


    current_ratio = 0.0
    if keypoints is not None:
        current_ratio = pose_ratio(keypoints)
        ratios.append(current_ratio)

    ratios_smoothed = ema(ratios)
    reps = detect_micro_routine(ratios_smoothed)
    crowd_val = crowd.compute(frame)

    risk = risk_score(current_ratio, reps, crowd_val)

    cv2.putText(frame, f"Risk Score: {risk:.2f}",
                (20,40), cv2.FONT_HERSHEY_SIMPLEX, 1,
                (0,0,255) if risk > 0.6 else (0,255,0), 2)

    cv2.imshow("Real-Time Behavioral Risk Analysis", frame)

    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()
