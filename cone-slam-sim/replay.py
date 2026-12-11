import argparse
from contextlib import ExitStack
from pathlib import Path

import yaml

from run_recording import read_frames, read_header
from slam_run import ReportPaths, SLAMRun, run_timestamp


def replay(recording: Path, output_dir: Path, config_path: Path | None = None) -> ReportPaths:
    with ExitStack() as files:
        source = files.enter_context(recording.open(encoding='utf-8'))
        config, truth_cones = read_header(source)
        if config_path is not None:
            with config_path.open(encoding='utf-8') as file:
                config = yaml.safe_load(file)
        run = SLAMRun(config, files, output_dir, f'replay_{run_timestamp()}')
        for frame in read_frames(source, len(truth_cones)):
            run.process(frame)
        run.write_map(truth_cones)
    return run.report_paths


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Replay a cone SLAM recording without FSDS.')
    parser.add_argument('recording', type=Path, help='JSON Lines file created by main.py --record or --hotkeys')
    parser.add_argument('--output-dir', type=Path, default=Path('logs'), help='report directory (default: logs)')
    parser.add_argument('--config', type=Path, help='use these settings in place of the recorded configuration')
    args = parser.parse_args()
    try:
        replay(args.recording, args.output_dir, args.config)
    except (OSError, ValueError, yaml.YAMLError) as exc:
        parser.exit(1, f'Replay failed: {exc}\n')
