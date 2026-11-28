# field_deployment

Split on 2026-11-28 into two self-contained folders. Each script runs from its own folder.

| Folder | Experiment | Holds |
| --- | --- | --- |
| `STATIC/` | July 2026 field trials (Paper 2, static obstacles) | the July bridge `udp_live_rl.py` and its Paper 2 policy (`best_model.zip`, `sac_model_1M.zip`), `rl_env.py`, the viewers `log_viewer.py` and `rl_log_viewer.py`, `udp_listener.py`, `udp_send_receive_template.py`; the field logs and videos of February (`data/`), April, May and July 2026; `metrics.json`, `Parameters.txt`, `udp_live_rl_record.mp4` |
| `DYNAMIC/` | November 2026 calibration and field trials (Paper 3, dynamic obstacles) | the Paper 3 bridge `udp_live_p3.py` and `p3_*`, `udp_raw_logger.py`, `udp_manoeuvre.py`, `telemetry_view.py`, `log_replay_view.py`, `ros2_relay.py`, `ros2_relay_check.py`, `ego_estimate_check.py`, `trial_analysis/`; the 2026-11-26 session (`2026-11-26/`), `p3_bench/`, `p3_runs/`, the guides (`FIELD_SCRIPTS_GUIDE.md`, `FIELD_GUIDE_2026-11-26.pdf`, `D0_OPERATIONS_2026-11-26.md`, `README_P3_BRIDGE.md`, `UDP_BENCH_HANDOVER.md`, `ROS2_BASICS.md`, `RELAY_LAB_TEST_PLAN.md`) |

In both folders (copies; a change to one is made to both by hand):

- scripts: `udp_live_rl.py`, `log_parser.py`, `log_viewer.py`, `policy_render.py`, `test_run.py`,
  `lidar_pooling.py`, `asv_lidar.py`, `ship_model.py`, `images.py`, `fake_vessel_replay.py`. The
  Paper 3 bridge takes its decoder and parts of the July bridge from them; the replays and bench
  tools stream the earlier logs through `fake_vessel_replay.py`.
- logs: the `.log` files of `data/` (February 2026), `2026-04-16/`, `2026-05-08/`, `2026-07-02/`
  and `2026-07-03/`, which the Paper 3 replays, bench checks and decoder checks read. Their videos
  stay in `STATIC/` only.

The simulator is `../static_dynamic_obstacles/` from here (`../../static_dynamic_obstacles/` from
either folder). The calibration scripts in `static_dynamic_obstacles/bluefin/` read the February
and July logs from `STATIC/`.
