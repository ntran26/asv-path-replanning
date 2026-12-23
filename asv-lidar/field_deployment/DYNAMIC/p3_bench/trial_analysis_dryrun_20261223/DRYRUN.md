# Trial analysis: dry run on bridge logs (2026-12-23)

The whole chain of `trial_analysis/` (self-test, `trial_io`, `trial_metrics`, `twin`, `open_loop`,
`coverage`, `make_tables`) run on bridge logs that already exist, before the trials. None of these
runs is a trial: the point is whether every step runs on real bridge logs and gives sensible
numbers, not the numbers themselves. The logs stay where they are; this folder keeps the run
sheet, the stand-in target tracks and the outputs (no logs, no twin trajectories).

## Session

| Run | Source | Sheet label | Why |
| --- | --- | --- | --- |
| lab-R2 | `p3_runs/lab-R2` (lab 2026-12-03, carried by hand, `--no-send`) | A, none, L1 | surge given to the policy up to 7.3 m/s (review item A7) |
| lab-C6 | `p3_runs/lab-C6` (lab, carried by hand, commands sent) | B, head_on, L1 | a stand-in head-on target track (straight line, 0.3 m/s, not measured) |
| replay-lab-C6 | `p3_runs/replay-lab-C6` | A, none, L1, invalid | an invalid run in the sheet |
| mock-feb-test3 | `p3_runs/mock-feb-test3` (February log replayed) | A, none, open | `--test-case` scenario |
| july-2026-07-03-1 | `p3_bench/shadow_replay/a7_20261223_udp1` (new log fields) | C, crossing_port, L1, no target truth | new format; watchdog stop at the end of the stream; exercises C-17 |
| july-2026-07-03-2 | `p3_bench/shadow_replay/july_udp` (old log fields) | A, none, L1 | old format |
| fx-goal | `make_stop_fixtures.py` | B, crossing_starboard, open, outcome goal | goal stop (`--stop-at-goal`); stand-in crossing target |
| fx-pose-lost | `make_stop_fixtures.py` | A, none, open, outcome goal (deliberately wrong) | pose-lost stop; the sheet contradicts the log |
| fx-path-end | `make_stop_fixtures.py` | A, none, open | path-end stop, 1.9 m wide |

The three `fx-` runs are the real bridge (`FrameHandler`) on synthetic telemetry; their release
times are synthetic seconds, so their command-path latencies (and with them the C-15 p99 in
`tables/verdicts.json`) are meaningless. Plant twins: 2 seeds, the training model and the stand-in
calibrated set of the self-test (`trial_analysis_selftest/standin_calibrated.json`).

## What ran

| Step | Result |
| --- | --- |
| `selftest.py` before the fixes | identical to the committed `trial_analysis_selftest/selftest_report.json` (11/11 rule checks, 12/12 twin outcomes, 0.18 m) |
| `selftest.py` after the fixes (4 parts) | identical except one open-loop figure, 0.728 to 0.727 deg, from the commands now read from the sent `$CMD` (2 decimals) |
| `trial_io.load_run` on every bridge log in `p3_runs/` and `p3_bench/shadow_replay/` | 80 of 80 load (36 old format, 44 new; 6 with a watchdog stop) |
| `twin.py` (3 single-process parts) | 32 episodes, the 8 valid runs; every rebuilt scenario (layout L1, `--test-case` 0 and 1, the leg) matches the logged path |
| `open_loop.py --session` | the 4 runs whose commands were sent; the `--no-send` runs skipped |
| `coverage.py` | F4 and C-19 on the stand-in set (2,000 draws) |
| `make_tables.py` | F1, F2, F3, F5, per-run metrics and every verdict produced |

Numbers that check the chain rather than the policy:

- C-15 water part: 1,088 observations, none outside the observation space. Command path over the
  six real bridge runs: p50 0.11 s, p99 0.24 s, maximum 0.35 s (below 0.5 s).
- Each automatic stop is recognised: `bridge_stop` = goal at decision 50 (the bridge's own goal
  decision; goal capture 25.0 s), pose lost at 12, path end at 53, telemetry lost after the last
  decision of july-2026-07-03-1; F1 counts them as bridge goal and bridge fault stops.
- `log_check` flags what the sheet and log disagree on: the deliberately wrong goal of
  fx-pose-lost, the goal test passed in mock-feb-test3, the panel contacts of the hand-carried
  lab-R2, the boundary crossing of the July run (the known registration offset), the stand-in
  target passing through the near-stationary lab-C6, and every `--no-send` run.
- The A7-affected surge of lab-R2 enters no metric: field speed comes from the logged pose
  (mean 0.14 m/s), and the twin start speed from the track.

## Faults found and fixed (in `trial_analysis/` only)

1. **An automatic stop was read as policy control.** After the bridge's stop, `command.source`
   stays `policy` and `command` holds the policy's action, while `$CMD,0.00,0.00` is sent. The
   analysis counted those decisions as policy decisions (open loop on commands never sent, C-16
   eligibility, scored states). `trial_io` now reads `sent_message`, `auto_stop`, the
   `{"type": "stop"}` record (or `summary.json`), and marks those decisions `auto stop: <kind>`.
2. **A goal stop would have lost its goal.** The goal test searched the states before the first
   decision not under the policy; the bridge's goal decision is that decision. The state at that
   decision is now included (it was reached under the policy).
3. **The open loop used the policy's commands, not the transmitted ones.** It now uses
   `sent_message` (or the logged message in old logs), held over a failed send, and skips
   `--no-send` runs.
4. **The twin start speed came from the bridge's speed estimate** of the first decision, which is
   zero there (no window yet) and before 2026-12-23 could be a 20 ms pose difference (A7). It now
   comes from the own track's ground speed.
5. **F1's simulated column ignored `--variants`** while C-17 applied it.
6. New per-run columns: `bridge_stop`, `auto_stop_reason`, `auto_stop_decision`,
   `commands_sent`, `no_send`, `log_check`; `bridge_stop` in F2.

Nothing in the analysis recomputes the speed from `telemetry.log`; it reads `decisions.jsonl`,
which records what the policy was given.
