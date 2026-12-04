import argparse
import csv
import math
import sys
from collections import Counter
from pathlib import Path

import yaml

from replay import replay
from slam_run import ReportPaths, run_timestamp


POSE_COLUMNS = {
    'slam_position_rmse_m': 'position_error_m',
    'odom_position_rmse_m': 'odom_position_error_m',
    'slam_heading_rmse_deg': 'yaw_error_deg',
    'odom_heading_rmse_deg': 'odom_yaw_error_deg',
}
SUMMARY_COLUMNS = [
    'recording', 'status', 'error', 'report_dir', 'config', 'scored_scans', *POSE_COLUMNS,
    'position_rmse_reduction_pct', 'heading_rmse_reduction_pct', 'cone_position_rmse_m',
    'matched_cones', 'missed_cones', 'unmatched_landmarks', 'unobserved_cones',
    'revisit_matches', 'revisit_mismatches', 'deferred_revisits',
]


def read_csv(path: Path):
    with path.open(newline='', encoding='utf-8') as file:
        yield from csv.DictReader(file)


def rmse(values):
    squared = [value * value for value in values]
    return math.sqrt(math.fsum(squared) / len(squared)) if squared else None


def reduction_pct(slam_error, odometry_error):
    if slam_error is not None and odometry_error:
        return 100 * (1 - slam_error / odometry_error)
    return None


def summarize(reports: ReportPaths):
    # Pose zero is fixed to the origin in both estimates.
    scans = [scan for scan in read_csv(reports.accuracy) if int(scan['pose_index']) > 0]
    errors = {
        metric: rmse(float(scan[column]) for scan in scans)
        for metric, column in POSE_COLUMNS.items()
    }
    cone_map = list(read_csv(reports.cone_map))
    cones = Counter(row['status'] for row in cone_map)
    revisits = Counter()
    for row in read_csv(reports.associations):
        if row['revisit'] == 'True':
            revisits[row['status']] += 1
            if row['status'] == 'matched' and row['truth_cone_id'] != row['landmark_origin_truth_cone_id']:
                revisits['mismatch'] += 1

    return {
        'scored_scans': len(scans),
        **errors,
        'position_rmse_reduction_pct': reduction_pct(errors['slam_position_rmse_m'], errors['odom_position_rmse_m']),
        'heading_rmse_reduction_pct': reduction_pct(errors['slam_heading_rmse_deg'], errors['odom_heading_rmse_deg']),
        'cone_position_rmse_m': rmse(float(row['position_error_m']) for row in cone_map if row['status'] == 'matched'),
        'matched_cones': cones['matched'],
        'missed_cones': cones['missed'],
        'unmatched_landmarks': cones['unmatched_estimate'],
        'unobserved_cones': cones['not_observed'],
        'revisit_matches': revisits['matched'],
        'revisit_mismatches': revisits['mismatch'],
        'deferred_revisits': revisits['deferred'],
    }


def recording_paths(inputs: list[Path]) -> list[Path]:
    files = []
    for path in inputs:
        if path.is_dir():
            files.extend(sorted(file for file in path.glob('*.jsonl') if file.is_file()))
        else:
            files.append(path)
    return list(dict.fromkeys(path.resolve() for path in files))


def run_batch(recordings: list[Path], output_dir: Path, config_path: Path | None = None) -> int:
    batch_dir = output_dir / f'batch_{run_timestamp()}'
    batch_dir.mkdir(parents=True)
    summary_path = batch_dir / 'summary.csv'
    failures = 0
    with summary_path.open('x', newline='', encoding='utf-8', buffering=1) as file:
        summary = csv.DictWriter(file, fieldnames=SUMMARY_COLUMNS)
        summary.writeheader()
        for index, recording in enumerate(recordings, start=1):
            run_dir = batch_dir / f'{index:03d}-{recording.stem}'
            row = {
                'recording': str(recording),
                'report_dir': run_dir.name,
                'config': str(config_path.resolve()) if config_path is not None else 'recorded',
            }
            print(f'[{index}/{len(recordings)}] {recording.name}', flush=True)
            try:
                row.update(summarize(replay(recording, run_dir, config_path)))
            except (OSError, ValueError, TypeError, KeyError, RuntimeError, yaml.YAMLError) as exc:
                failures += 1
                row.update(status='failed', error=str(exc))
                print(f'{recording.name}: {exc}', file=sys.stderr)
            else:
                row['status'] = 'ok'
                if row['scored_scans']:
                    print(
                        f"RMSE (SLAM / odometry)  "
                        f"position {row['slam_position_rmse_m']:.3f} / {row['odom_position_rmse_m']:.3f} m, "
                        f"heading {row['slam_heading_rmse_deg']:.3f} / {row['odom_heading_rmse_deg']:.3f} deg"
                    )
                else:
                    print('No cone scans after the starting pose.')
            summary.writerow(row)
    print(f'Batch summary ({len(recordings) - failures}/{len(recordings)} replays succeeded): {summary_path.resolve()}')
    return failures


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Replay multiple cone SLAM recordings and compare them with odometry.')
    parser.add_argument('inputs', nargs='+', type=Path, metavar='INPUT', help='recording files or folders of .jsonl files')
    parser.add_argument('--output-dir', type=Path, default=Path('logs'), help='batch report directory (default: logs)')
    parser.add_argument('--config', type=Path, help='use the same settings file for every recording')
    args = parser.parse_args()
    recordings = recording_paths(args.inputs)
    if not recordings:
        parser.error('no .jsonl recordings found in the supplied folders')
    try:
        failures = run_batch(recordings, args.output_dir, args.config)
    except OSError as exc:
        parser.exit(1, f'Batch replay failed: {exc}\n')
    if failures:
        raise SystemExit(1)
