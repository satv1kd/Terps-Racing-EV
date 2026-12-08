# FSDS recording index

| Recording | Drive | Purpose |
| --- | --- | --- |
| [fsds-smoke-test.jsonl](fsds-smoke-test.jsonl) | 4.1 seconds, 47 m, mostly straight | Quick check that a real FSDS capture replays and produces pose, association, and cone map reports. |
| [fsds-run-20261204T173742825105Z.jsonl](fsds-run-20261204T173742825105Z.jsonl) | 36.8 seconds, 382 m, returns close to the start | Baseline for the pose jump after loop closure. The [replay regression test](../tests/test_record_replay.py) uses this exact filename. |

Both recordings include simulator timestamps, the settings used for capture,
the measurements that entered SLAM, and ground truth. They do not store the
track name. For future shared recordings, note the map, route or lap count, and
what the drive is meant to test.

From `cone-slam-sim`, run `python batch_replay.py recordings/` to replay both.
