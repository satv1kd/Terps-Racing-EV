import json
from dataclasses import asdict, dataclass

from cone_observation import ConeObservation
from pose2d import Pose2D


@dataclass
class ConeScan:
    observations: list[ConeObservation]
    truth_ids: list[int]
    odometry_pose: Pose2D


@dataclass
class RunFrame:
    sim_timestamp_ns: int
    elapsed_s: float
    truth_pose: Pose2D
    odometry_delta: Pose2D | None
    scan: ConeScan | None


def write_header(file, config, truth_cones):
    write_row(file, {'format': 'cone-slam', 'version': 1, 'config': config, 'truth_cones': truth_cones})


def write_frame(file, frame: RunFrame):
    write_row(file, asdict(frame))


def write_row(file, row):
    file.write(json.dumps(row, allow_nan=False, separators=(',', ':')) + '\n')


def read_header(file):
    try:
        header = json.loads(file.readline())
        if header['format'] != 'cone-slam' or header['version'] != 1:
            raise ValueError('unsupported recording format or version')
        config = header['config']
        if not isinstance(config, dict):
            raise ValueError('missing or invalid recorded configuration')
        truth_cones = [(float(x), float(y)) for x, y in header['truth_cones']]
        return config, truth_cones
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f'Invalid recording header: {exc}') from exc


def read_frames(file, truth_cone_count: int):
    seen_frame = False
    for line_number, line in enumerate(file, start=2):
        try:
            row = json.loads(line)
            delta = row['odometry_delta']
            scan = row['scan']
            if scan is not None:
                observations = [ConeObservation(**point) for point in scan['observations']]
                truth_ids = scan['truth_ids']
                if not isinstance(truth_ids, list) or any(
                    type(cone_id) is not int or not 0 <= cone_id < truth_cone_count for cone_id in truth_ids
                ):
                    raise ValueError('truth cone IDs must be valid indices into the recorded cone map')
                if len(observations) != len(truth_ids):
                    raise ValueError('cone detection count does not match the truth ID count')
                scan = ConeScan(observations, truth_ids, Pose2D(**scan['odometry_pose']))
            frame = RunFrame(
                row['sim_timestamp_ns'],
                row['elapsed_s'],
                Pose2D(**row['truth_pose']),
                Pose2D(**delta) if delta is not None else None,
                scan,
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f'Invalid recording frame on line {line_number}: {exc}') from exc
        seen_frame = True
        yield frame
    if not seen_frame:
        raise ValueError('Recording contains no frames')
