# FSDS recording index

| Recording | Drive | Purpose |
| --- | --- | --- |
| [fsds-run-20261211T035058941698Z.jsonl](fsds-run-20261211T035058941698Z.jsonl) | 35.9 seconds, 387 m, 196 track cones | Baseline for preserving the pose correction after loop closure. The [replay regression test](../tests/test_record_replay.py) uses this file. |
| [fsds-run-20261211T035531211325Z.jsonl](fsds-run-20261211T035531211325Z.jsonl) | 34.0 seconds, 487 m, 242 track cones | Replay benchmark on a second cone layout. |
| [fsds-run-20261211T035910828939Z.jsonl](fsds-run-20261211T035910828939Z.jsonl) | 34.0 seconds, 326 m, 186 track cones | Replay benchmark on a third cone layout. |

The recordings include simulator timestamps, the settings used for capture,
the measurements that entered SLAM, and ground truth. They do not store the
track name. For future shared recordings, note the map, route or lap count, and
what the drive is meant to test.

From `cone-slam-sim`, run `python batch_replay.py recordings/` to replay all three.
