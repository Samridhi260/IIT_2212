def risk_score(pose_ratio, repetitions, crowd_motion):
    score = 0.0

    if pose_ratio > 1.5:
        score += 0.3

    if repetitions > 3:
        score += 0.4

    if crowd_motion < 0.02:
        score += 0.3

    return min(score, 1.0)
