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
from threading import Event
from types import SimpleNamespace
from unittest.mock import patch

import yaml

import main
from batch_replay import run_batch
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
    def test_hotkeys_reset_idle_discard_active_and_save_only_completed_attempts(self):
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            (directory / 'config.yaml').write_bytes((PROJECT / 'config.yaml').read_bytes())
            client = FakeFSDS()
            existing = directory / 'recordings' / 'previous.jsonl'
            existing.parent.mkdir()
            existing.write_text('previous recording', encoding='utf-8')
            keys = iter([('F7', False), ('F9', False), (None, False), ('F7', False),
                         ('F9', True), (None, False), ('F9', False)])
            score_started = Event()
            allow_score_to_finish = Event()

            def score_batch(*args):
                score_started.set()
                if not allow_score_to_finish.wait(5):
                    raise TimeoutError('Hotkey polling did not resume while scoring')
                return run_batch(*args)

            def poll_key():
                try:
                    key, moved = next(keys)
                except StopIteration:
                    self.assertTrue(score_started.wait(5), 'Saving with F9 did not start background scoring')
                    allow_score_to_finish.set()
                    raise KeyboardInterrupt from None
                # An active attempt must stay out of the replay input directory.
                self.assertEqual(list(existing.parent.glob('*.jsonl')), [existing])
                if moved:
                    client.states = iter([car_state(2_000_000_000, 4.0), car_state(2_120_000_000, 4.24)])
                return key

            clock = SimpleNamespace(perf_counter=iter([0.0, 0.12, 0.0, 0.12]).__next__)
            events = []
            with (
                chdir(directory),
                patch.object(main, 'time', clock),
                patch.object(client, 'reset', wraps=client.reset) as reset,
                patch('batch_replay.run_batch', side_effect=score_batch),
                redirect_stdout(StringIO()) as output,
            ):
                main.record_hotkey_runs(client, poll_key, events.append)

            self.assertEqual(reset.call_count, 2)
            self.assertEqual(events, ['reset', 'start', 'cancel', 'start', 'save'])
            self.assertEqual(existing.read_text(encoding='utf-8'), 'previous recording')
            recording, = [path for path in existing.parent.iterdir() if path != existing]
            header, first, last = map(json.loads, recording.read_text(encoding='utf-8').splitlines())
            self.assertEqual(header['format'], 'cone-slam')
            self.assertEqual(first['truth_pose']['x'], 4.0)
            self.assertEqual(last['sim_timestamp_ns'], 2_120_000_000)
            self.assertIn(str(recording), output.getvalue())
            self.assertIn('2 cone scans', output.getvalue())
            self.assertIn('F7 discards and resets', output.getvalue())
            self.assertIn('RMSE (SLAM / odometry)', output.getvalue())
            summary, = (directory / 'logs').glob('batch_*/summary.csv')
            with summary.open(newline='', encoding='utf-8') as file:
                score, = csv.DictReader(file)
            self.assertEqual(Path(score['recording']), recording)
            self.assertEqual(score['status'], 'ok')
            self.assertEqual(score['scored_scans'], '1')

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
        recording = PROJECT / 'recordings' / 'fsds-run-20261211T035058941698Z.jsonl'
        with tempfile.TemporaryDirectory() as directory, redirect_stdout(StringIO()):
            reports = replay(recording, Path(directory))
            with reports.accuracy.open(newline='', encoding='utf-8') as file:
                accuracy = {int(row['pose_index']): row for row in csv.DictReader(file)}
            with reports.associations.open(newline='', encoding='utf-8') as file:
                associations = list(csv.DictReader(file))

        closure, next_scan, following_scan = 3280, 3290, 3300
        revisited_cones = {
            row['truth_cone_id']
            for row in associations
            if int(row['pose_index']) == closure and row['status'] == 'matched' and row['revisit'] == 'True'
        }
        self.assertTrue(revisited_cones)
        self.assertLess(float(accuracy[closure]['position_error_m']), 0.10)
        self.assertLess(float(accuracy[next_scan]['position_error_m']), 0.07)
        self.assertFalse(any(
            int(row['pose_index']) in {next_scan, following_scan}
            and row['status'] == 'new'
            and row['truth_cone_id'] in revisited_cones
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
