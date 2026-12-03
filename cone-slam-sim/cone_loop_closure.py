import numpy as np

def verify_cone_revisit(observations: np.ndarray, landmarks: np.ndarray, pairs: np.ndarray) -> dict[int, int]:
    """Find a distinct rigid alignment supported by multiple noncollinear cones."""
    min_matches = 7
    tolerance_m = 0.30
    if len(pairs) < min_matches:
        return {}

    source = observations[pairs[:, 0]]
    target = landmarks[pairs[:, 1]]
    source_edges = source[None, :, :] - source[:, None, :]
    target_edges = target[None, :, :] - target[:, None, :]
    source_lengths = np.linalg.norm(source_edges, axis=2)
    target_lengths = np.linalg.norm(target_edges, axis=2)
    seeds = np.argwhere(np.triu(
        (source_lengths >= 2.0) & (np.abs(source_lengths - target_lengths) <= tolerance_m), k=1,
    ))

    hypotheses = {}
    for first, second in seeds:
        sx, sy = source_edges[first, second]
        tx, ty = target_edges[first, second]
        scale = source_lengths[first, second] * target_lengths[first, second]
        cosine = (sx * tx + sy * ty) / scale
        sine = (sx * ty - sy * tx) / scale
        rotation = np.array([[cosine, sine], [-sine, cosine]])
        translation = (target[first] + target[second] - (source[first] + source[second]) @ rotation) / 2
        residuals = np.linalg.norm(source @ rotation + translation - target, axis=1)
        inliers = np.flatnonzero(residuals <= tolerance_m)
        if len(inliers) < min_matches:
            continue

        matches = {}
        used_landmarks = set()
        selected_errors = []
        for index in inliers[np.argsort(residuals[inliers])]:
            observation, landmark = pairs[index]
            if observation not in matches and landmark not in used_landmarks:
                matches[observation] = landmark
                used_landmarks.add(landmark)
                selected_errors.append(residuals[index])
        if len(matches) < min_matches:
            continue

        points = observations[list(matches)]
        if np.linalg.svd(points - points.mean(axis=0), compute_uv=False)[-1] < 0.75:
            continue  # A single row of cones can support a convincing off-by-one match.

        key = tuple(sorted(matches.items()))
        score = (-len(matches), np.mean(selected_errors))
        if key not in hypotheses or score < hypotheses[key][0]:
            hypotheses[key] = (score, translation)

    if not hypotheses:
        return {}
    best = min(hypotheses, key=lambda pairs: hypotheses[pairs][0])
    (support, error), translation = hypotheses[best]
    for (other_support, other_error), other_translation in hypotheses.values():
        if (other_support == support and other_error <= error + 0.05
                and np.linalg.norm(other_translation - translation) >= 0.5):
            return {}  # Competing alignments with comparable support are ambiguous.
    return dict(best)
