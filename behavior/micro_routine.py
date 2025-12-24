import numpy as np

def detect_micro_routine(signal, window=25, threshold=0.85):
    if len(signal) < 2 * window:
        return 0

    count = 0
    for i in range(len(signal) - 2 * window):
        a = signal[i:i+window]
        b = signal[i+window:i+2*window]
        corr = np.corrcoef(a, b)[0,1]
        if corr > threshold:
            count += 1
    return count
