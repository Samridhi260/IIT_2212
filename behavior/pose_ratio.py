import numpy as np

UPPER = [11,12,13,14,15,16]
LOWER = [23,24,25,26,27,28]

def pose_ratio(keypoints):
    upper = keypoints[UPPER]
    lower = keypoints[LOWER]

    upper_energy = np.mean(np.linalg.norm(upper - upper.mean(0), axis=1))
    lower_energy = np.mean(np.linalg.norm(lower - lower.mean(0), axis=1))

    if lower_energy < 1e-4:
        return 0.0

    return upper_energy / lower_energy
