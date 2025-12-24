import numpy as np

def ema(values, alpha=0.3):
    if len(values) == 0:
        return values

    smoothed = [values[0]]
    for i in range(1, len(values)):
        smoothed.append(alpha * values[i] + (1 - alpha) * smoothed[-1])
    return np.array(smoothed)
