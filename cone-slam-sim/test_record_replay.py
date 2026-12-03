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

import main


PROJECT = Path(__file__).resolve().parent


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
