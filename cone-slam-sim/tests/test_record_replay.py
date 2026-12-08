import csv
import json
import os
import subprocess
import sys
import tempfile
import unittest
from contextlib import chdir, redirect_stdout
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import yaml

import main
from replay import replay


PROJECT = Path(__file__).resolve().parents[1]


def car_state(timestamp, x):
    return SimpleNamespace(
        timestamp=timestamp,
        kinematics_estimated=SimpleNamespace(
            position=SimpleNamespace(x_val=x, y_val=0.0),
            orientation=SimpleNamespace(x_val=0.0, y_val=0.0, z_val=0.0, w_val=1.0),
            linear_velocity=SimpleNamespace(x_val=2.0, y_val=0.0),
            angular_velocity=SimpleNamespace(z_val=0.0),
        ),
    )


class FakeFSDS:
    def reset(self):
        self.states = iter([
            car_state(1_000_000_000, 0.0),
            car_state(1_010_000_000, 0.02),
            car_state(1_030_000_000, 0.06),
            car_state(1_150_000_000, 0.30),
            car_state(1_170_000_000, 0.34),
        ])

    def getCarState(self):
        state = next(self.states, None)
        if state is None:
            raise KeyboardInterrupt
        return state

    def getRefereeState(self):
        return SimpleNamespace(cones=[{'x': 500, 'y': 100}], initial_position=SimpleNamespace(x=0, y=0))


class RecordReplayTest(unittest.TestCase):
    def test_live_recording_uses_the_configuration_read_at_startup(self):
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            config_path = directory / 'config.yaml'
            config = yaml.safe_load((PROJECT / 'config.yaml').read_text(encoding='utf-8'))
            config['odometry']['gaussian_noise_vx_sigma'] = 0.5
            config['cone_observation']['observation_radius'] = 1.0
            config_path.write_text(yaml.safe_dump(config), encoding='utf-8')

            class ConfigRemovedOnResetFSDS(FakeFSDS):
                def reset(self):
                    super().reset()
                    config_path.unlink()

            recording = directory / 'drive.jsonl'
            fake_clock = SimpleNamespace(perf_counter=iter([0.0, 0.0, 0.02, 0.14, 0.16]).__next__)
            with (
                chdir(directory),
                patch.object(main, 'load_fsds', return_value=SimpleNamespace(FSDSClient=ConfigRemovedOnResetFSDS)),
                patch.object(main, 'time', fake_clock),
                patch('odometry_model.np.random.normal', side_effect=lambda _mean, scale: scale),
                redirect_stdout(StringIO()),
            ):
                main.main(record_path=recording)

            header, initial_frame, first_update, *_ = [
                json.loads(line) for line in recording.read_text(encoding='utf-8').splitlines()
            ]
            self.assertEqual(header['config'], config)
            self.assertEqual(initial_frame['scan']['observations'], [])  # The cone is 5 m away.
            self.assertAlmostEqual(first_update['odometry_delta']['x'], 0.05)  # (2.0 + 0.5) m/s over 20 ms.

    def test_live_recording_preserves_loop_closure_correction_on_the_next_scan(self):
        recording = PROJECT / 'recordings' / 'fsds-run-20261204T173742825105Z.jsonl'
        with tempfile.TemporaryDirectory() as directory, redirect_stdout(StringIO()):
            reports = replay(recording, Path(directory))
            with reports.accuracy.open(newline='', encoding='utf-8') as file:
                accuracy = {int(row['pose_index']): row for row in csv.DictReader(file)}
            with reports.associations.open(newline='', encoding='utf-8') as file:
                associations = list(csv.DictReader(file))

        closure, next_scan, duplicate_scan = 3197, 3206, 3215
        self.assertTrue(any(
            int(row['pose_index']) == closure and row['status'] == 'matched' and row['revisit'] == 'True'
            for row in associations
        ))
        self.assertLess(float(accuracy[closure]['position_error_m']), 0.20)
        self.assertLess(float(accuracy[next_scan]['position_error_m']), 0.20)
        self.assertFalse(any(
            int(row['pose_index']) == duplicate_scan
            and row['status'] == 'new'
            and int(row['truth_cone_id']) in {92, 94, 95, 190, 191}
            for row in associations
        ))

    def test_reset_saves_current_recording_without_starting_another(self):
        class ResetCountingFSDS(FakeFSDS):
            resets = 0

            def reset(self):
                self.resets += 1
                super().reset()

        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            (directory / 'config.yaml').write_bytes((PROJECT / 'config.yaml').read_bytes())
            requests = iter([False, True])
            client = ResetCountingFSDS()
            recording = directory / 'recordings' / 'drive.jsonl'
            with (
                chdir(directory),
                patch.object(main, 'load_fsds', return_value=SimpleNamespace(FSDSClient=lambda: client)),
                redirect_stdout(StringIO()),
            ):
                main.main(recording, reset_requested=lambda: next(requests, False))

            self.assertEqual(client.resets, 2)
            self.assertEqual(list((directory / 'recordings').glob('*.jsonl')), [recording])
            header, frame, *_ = recording.read_text(encoding='utf-8').splitlines()
            self.assertEqual(json.loads(header)['format'], 'cone-slam')
            self.assertEqual(json.loads(frame)['sim_timestamp_ns'], 1_010_000_000)
            self.assertEqual(len(list((directory / 'logs').glob('cone_map_*.csv'))), 1)

    def test_record_flag_creates_and_reports_a_recording_path(self):
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            (directory / 'config.yaml').write_bytes((PROJECT / 'config.yaml').read_bytes())
            fake_client = directory / 'fsds'
            fake_client.mkdir()
            (fake_client / '__init__.py').write_text(
                'from tests.test_record_replay import FakeFSDS as FSDSClient\n', encoding='utf-8',
            )

            result = subprocess.run(
                [sys.executable, str(PROJECT / 'main.py'), '--record'],
                cwd=directory,
                env={**os.environ, 'FSDS_LIB_PATH': str(directory)},
                capture_output=True,
                text=True,
                timeout=15,
            )

            self.assertEqual(result.returncode, 0, result.stderr)
            recording, = (directory / 'recordings').glob('*.jsonl')
            header, first_frame, *_ = recording.read_text(encoding='utf-8').splitlines()
            self.assertEqual(json.loads(header)['format'], 'cone-slam')
            self.assertEqual(json.loads(first_frame)['sim_timestamp_ns'], 1_010_000_000)
            self.assertIn('Ctrl+C', result.stdout)
            self.assertIn(str(recording), result.stdout.splitlines()[-1])

    def test_live_recording_replays_to_the_same_reports_without_fsds_or_local_config(self):
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            config = directory / 'config.yaml'
            config.write_bytes((PROJECT / 'config.yaml').read_bytes())
            recording = directory / 'recordings' / 'drive.jsonl'
            fake_clock = SimpleNamespace(perf_counter=iter([0.0, 0.0, 0.02, 0.14, 0.16]).__next__)
            with (
                chdir(directory),
                patch.object(main, 'load_fsds', return_value=SimpleNamespace(FSDSClient=FakeFSDS)),
                patch.object(main, 'time', fake_clock),
                redirect_stdout(StringIO()),
            ):
                main.main(record_path=recording)

            rows = [json.loads(line) for line in recording.read_text(encoding='utf-8').splitlines()]
            self.assertEqual([row['sim_timestamp_ns'] for row in rows[1:]],
                             [1_010_000_000, 1_030_000_000, 1_150_000_000, 1_170_000_000])
            self.assertEqual([row['scan'] is not None for row in rows[1:]], [True, False, True, False])
            self.assertEqual(rows[3]['truth_pose']['x'], 0.30)
            config.unlink()

            replay_dir = directory / 'replay-logs'
            result = subprocess.run(
                [sys.executable, str(PROJECT / 'replay.py'), str(recording), '--output-dir', str(replay_dir)],
                cwd=directory,
                env={**os.environ, 'FSDS_LIB_PATH': str(directory / 'absent')},
                capture_output=True,
                text=True,
                timeout=15,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            for prefix in ['slam_accuracy_', 'cone_associations_', 'cone_map_']:
                live_report, = (directory / 'logs').glob(f'{prefix}*.csv')
                replay_report, = replay_dir.glob(f'{prefix}*.csv')
                self.assertEqual(replay_report.read_bytes(), live_report.read_bytes())

            accuracy_report, = replay_dir.glob('slam_accuracy_*.csv')
            with accuracy_report.open(newline='', encoding='utf-8') as file:
                self.assertEqual([row['pose_index'] for row in csv.DictReader(file)], ['0', '2'])
