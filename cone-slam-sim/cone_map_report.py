import csv
import math
from collections import Counter
from pathlib import Path

import gtsam
import numpy as np


def compare_cone_map(estimates, truth_cones, observed_indices, truth_origin: gtsam.Pose2, max_distance_m: float):
    truth_points = [truth_origin.transformTo(gtsam.Point2(x, y)) for x, y in truth_cones]
    candidates = []
    for landmark_id, estimate in estimates.items():
        for cone_id in observed_indices:
            distance = math.dist(estimate, truth_points[cone_id])
            if distance <= max_distance_m:
                candidates.append((distance, landmark_id, cone_id))

    # Assign the closest pairs first so each truth cone can score at most one estimate.
    matches = {}
    matched_cones = set()
    for distance, landmark_id, cone_id in sorted(candidates):
        if landmark_id not in matches and cone_id not in matched_cones:
            matches[landmark_id] = (cone_id, distance)
            matched_cones.add(cone_id)

    rows = []
    for landmark_id, (x, y) in estimates.items():
        row = {'status': 'unmatched_estimate', 'landmark_id': landmark_id, 'estimated_x_m': x, 'estimated_y_m': y}
        if landmark_id in matches:
            cone_id, distance = matches[landmark_id]
            truth_x, truth_y = truth_points[cone_id]
            row.update(status='matched', truth_cone_id=cone_id, truth_x_m=truth_x, truth_y_m=truth_y,
                       position_error_m=distance)
        rows.append(row)

    for cone_id, (x, y) in enumerate(truth_points):
        if cone_id not in matched_cones:
            rows.append({
                'status': 'missed' if cone_id in observed_indices else 'not_observed',
                'truth_cone_id': cone_id, 'truth_x_m': x, 'truth_y_m': y,
            })

    return rows


def write_cone_map_report(path: Path, graph, observation_model, truth_origin: gtsam.Pose2, max_distance_m: float):
    rows = compare_cone_map(
        graph.get_landmark_estimates(), observation_model.cones, observation_model.observed_cone_indices,
        truth_origin, max_distance_m,
    )
    with path.open('x', newline='', encoding='utf-8') as report:
        writer = csv.DictWriter(report, fieldnames=[
            'status', 'landmark_id', 'truth_cone_id', 'estimated_x_m', 'estimated_y_m',
            'truth_x_m', 'truth_y_m', 'position_error_m',
        ])
        writer.writeheader()
        writer.writerows(rows)

    counts = Counter(row['status'] for row in rows)
    print(f'Cone map report: {path.resolve()}')
    print(
        f"Cone map (match radius {max_distance_m:g} m): "
        f"{counts['matched']} matched, {counts['missed']} observed but unmatched, "
        f"{counts['unmatched_estimate']} unmatched estimates, {counts['not_observed']} not observed."
    )
    errors = np.asarray([row['position_error_m'] for row in rows if row['status'] == 'matched'])
    if errors.size:
        print(f'Cone position error: mean {errors.mean():.3f} m, '
              f'RMSE {np.sqrt(np.mean(errors ** 2)):.3f} m, max {errors.max():.3f} m.')
