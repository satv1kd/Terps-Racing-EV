import csv
import json
import math
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import yaml

from batch_replay import summarize
from cone_observation import ConeObservation
from pose2d import Pose2D
from run_recording import ConeScan, RunFrame, write_frame, write_header
from slam_run import ReportPaths


PROJECT = Path(__file__).resolve().parents[1]


def write_drive(path, distances):
    config = yaml.safe_load((PROJECT / 'config.yaml').read_text(encoding='utf-8'))
    origin = Pose2D(0.0, 0.0, 0.0)
    with path.open('w', encoding='utf-8') as file:
        write_header(file, config, [(5.0, 0.0), (40.0, 0.0)])
        write_frame(file, RunFrame(0, 0.0, origin, None, ConeScan([ConeObservation(5.0, 0.0)], [0], origin)))
        for index, truth_distance in enumerate(distances, start=1):
            write_frame(file, RunFrame(
                index * 100_000_000, index / 10,
                Pose2D(truth_distance, 0.0, 0.02 * index), Pose2D(0.75, 0.0, 0.0),
                ConeScan([], [], Pose2D(0.75 * index, 0.0, 0.0)),
            ))


class BatchReplayTest(unittest.TestCase):
    def test_batch_scores_each_drive_and_keeps_results_when_one_recording_fails(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            recordings = root / 'recordings'
            recordings.mkdir()
            drive_path = recordings / 'a-drive.jsonl'
            write_drive(drive_path, [1.0, 2.0])
            corrupt_rows = [json.loads(line) for line in drive_path.read_text(encoding='utf-8').splitlines()]
            corrupt_rows[1]['scan']['truth_ids'] = [2]  # The header defines cone IDs 0 and 1.
            (recordings / 'b-invalid-cone.jsonl').write_text(
                ''.join(json.dumps(row) + '\n' for row in corrupt_rows), encoding='utf-8',
            )
            write_drive(recordings / 'c-start-only.jsonl', [])
            (recordings / 'd-broken.jsonl').write_text('malformed\n', encoding='utf-8')
            output = root / 'results'

            result = subprocess.run(
                [sys.executable, str(PROJECT / 'batch_replay.py'), str(recordings), '--output-dir', str(output)],
                cwd=root, capture_output=True, text=True, timeout=15,
            )
            self.assertEqual(result.returncode, 1, result.stderr)
            self.assertIn('b-invalid-cone.jsonl', result.stderr)
            self.assertIn('d-broken.jsonl', result.stderr)
            summary, = output.glob('batch_*/summary.csv')
            with summary.open(newline='', encoding='utf-8') as file:
                rows = list(csv.DictReader(file))

            self.assertEqual([Path(row['recording']).name for row in rows],
                             ['a-drive.jsonl', 'b-invalid-cone.jsonl', 'c-start-only.jsonl', 'd-broken.jsonl'])
            self.assertEqual([row['status'] for row in rows], ['ok', 'failed', 'ok', 'failed'])
            drive, invalid_cone, start_only, broken = rows
            self.assertEqual(drive['scored_scans'], '2')
            for column in ('slam_position_rmse_m', 'odom_position_rmse_m'):
                self.assertAlmostEqual(float(drive[column]), math.sqrt((0.25**2 + 0.50**2) / 2))
            for column in ('slam_heading_rmse_deg', 'odom_heading_rmse_deg'):
                self.assertAlmostEqual(float(drive[column]), math.degrees(math.sqrt((0.02**2 + 0.04**2) / 2)))
            self.assertEqual(drive['matched_cones'], '1')
            self.assertEqual(drive['unobserved_cones'], '1')
            self.assertEqual(drive['revisit_matches'], '0')
            self.assertIn('truth cone ID', invalid_cone['error'])
            self.assertIn('Invalid recording header', broken['error'])
            self.assertEqual(start_only['scored_scans'], '0')
            self.assertEqual(start_only['slam_position_rmse_m'], '')
            self.assertEqual(len(list((summary.parent / drive['report_dir']).glob('*.csv'))), 3)

    def test_revisit_mismatches_count_only_accepted_revisits(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            reports = ReportPaths(root / 'accuracy.csv', root / 'associations.csv', root / 'cone_map.csv')
            reports.accuracy.write_text('pose_index\n0\n', encoding='utf-8')
            reports.cone_map.write_text('status,position_error_m\n', encoding='utf-8')
            reports.associations.write_text(
                'status,revisit,truth_cone_id,landmark_origin_truth_cone_id\n'
                'matched,True,3,3\n'
                'matched,True,4,5\n'
                'deferred,True,6,7\n'
                'matched,False,8,9\n',
                encoding='utf-8',
            )
            results = summarize(reports)

        self.assertEqual(results['revisit_matches'], 2)
        self.assertEqual(results['revisit_mismatches'], 1)
        self.assertEqual(results['deferred_revisits'], 1)
