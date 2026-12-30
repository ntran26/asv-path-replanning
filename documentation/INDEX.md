<!-- Built by documentation/tools/build_code_docs.py. -->
# Index of functions and classes

The 928 classes and functions explained in these documents, by name (a method is listed under its own name, not its class). Each links to its entry.

| Name | File | Purpose |
| --- | --- | --- |
| [`a1_bounded()`](vessel_model.md#acceptance.a1_bounded) | `acceptance.py` | States stay finite and inside physical limits over the action envelope. |
| [`a2_steady_turn()`](vessel_model.md#acceptance.a2_steady_turn) | `acceptance.py` | Turn rate grows with helm, keeps one sign, and the circle is plausible. |
| [`a3_timestep()`](vessel_model.md#acceptance.a3_timestep) | `acceptance.py` | Trajectory must not depend materially on the integration substep. |
| [`a4_determinism()`](vessel_model.md#acceptance.a4_determinism) | `acceptance.py` | Two identical runs must give identical results. |
| [`a5_randomisation()`](vessel_model.md#acceptance.a5_randomisation) | `acceptance.py` | Every domain-randomisation draw must itself be a usable simulator. |
| [`a6_field_regression()`](vessel_model.md#acceptance.a6_field_regression) | `acceptance.py` | Guard against edits that quietly undo the identification. |
| [`a7_actuator_parity()`](vessel_model.md#acceptance.a7_actuator_parity) | `acceptance.py` | The bridge's command rate limit must be reproduced in training. |
| [`Server.accepts()`](field_trials_bridge.md#field_common.Server.accepts) | `field_common.py` | Whether a datagram comes from this server. |
| [`class Actuators`](safety_layer.md#common.Actuators) | `common.py` | The controller's model of its own rudder: delay line, then servo. |
| [`EpisodeRecord.add()`](rl_policy_evaluation.md#episode_record.EpisodeRecord.add) | `episode_record.py` | Add one step; call it after every `env.step()`. |
| [`WallCorrection.add()`](field_trials_bridge.md#pool_walls.WallCorrection.add) | `pool_walls.py` | The scan of one decision, as measured, with the received heading; not `fresh`: that heading is an old one. |
| [`WallHeading.add()`](field_trials_bridge.md#pool_walls.WallHeading.add) | `pool_walls.py` | Measure one scan against the walls, and drop those older than `SPAN_S`. |
| [`EpisodeRecord._add_clearances()`](rl_policy_evaluation.md#episode_record.EpisodeRecord._add_clearances) | `episode_record.py` | Update the smallest distances to panels, walls and targets. |
| [`EpisodeRecord._add_encounters()`](rl_policy_evaluation.md#episode_record.EpisodeRecord._add_encounters) | `episode_record.py` | Counts the steps with an active encounter; returns whether there is one now. |
| [`EpisodeRecord._add_reward()`](rl_policy_evaluation.md#episode_record.EpisodeRecord._add_reward) | `episode_record.py` | Add the step's reward terms. |
| [`advance_rudder()`](vessel_model.md#dynamics.advance_rudder) | `dynamics.py` | Exact first-order approach to the command, clamped by the rate limit. |
| [`ContextManager._advance_state()`](rl_policy_perception.md#context.ContextManager._advance_state) | `context.py` | Move the encounter between `idle`, `engaged` and `clearing`. |
| [`against_heading_start()`](vessel_model.md#refit_v4.against_heading_start) | `refit_v4.py` | Pose index where sustained motion against the heading begins, or -1. |
| [`FrameHandler.anchor()`](field_trials_bridge.md#udp_live_p3.FrameHandler.anchor) | `udp_live_p3.py` | --origin start: this telemetry pose becomes the path's start. |
| [`apply()`](rl_policy_training.md#formulation_v3.apply) | `formulation_v3.py` | Install the overlay in this process's `constants` module (idempotent). |
| [`apply_config()`](field_trials_bridge.md#udp_live_p3.apply_config) | `udp_live_p3.py` | Fill in the options that the command line leaves open with the values of CONFIG. |
| [`Tracker._apply_dropout()`](rl_policy_perception.md#tracking.Tracker._apply_dropout) | `tracking.py` | Randomly discard detections (degradation study). |
| [`apply_emergency_stop()`](field_trials_bridge.md#p3_link.apply_emergency_stop) | `p3_link.py` | Advance the operator's stop by one frame, and give the propulsion it asks for. |
| [`Track.apply_evidence()`](rl_policy_perception.md#tracking.Track.apply_evidence) | `tracking.py` | Label the track from the free-space evidence. |
| [`_apply_frozen_config()`](rl_policy_training.md#training_options._apply_frozen_config) | `training_options.py` | Install the frozen baseline's run arguments, after checking that the code still matches it (the check also installs its overlay and curriculum schedule). |
| [`ScenarioMixin._apply_initial_conditions()`](rl_policy_env.md#env_scenarios.ScenarioMixin._apply_initial_conditions) | `env_scenarios.py` | Start offsets asked for in `options`: `initial_heading_deg`, `initial_heading_error_deg` (or `recovery_heading_deg`), `initial_lateral_offset_m` (or `recovery_fraction` of the half-width) and `initial_speed`. |
| [`apply_min_range()`](rl_policy_vessel_sensors.md#asv_lidar.apply_min_range) | `asv_lidar.py` | Returns closer than `min_range` are lost, i.e. read as the maximum range. |
| [`apply_stage()`](rl_policy_constants.md#curriculum.apply_stage) | `curriculum.py` | Set the propeller limits of this process. |
| [`_apply_train_to()`](rl_policy_training.md#training_options._apply_train_to) | `training_options.py` | Set the step budget of a new run from `--train-to`. |
| [`ReferencePath.arclength()`](rl_policy_world.md#path.ReferencePath.arclength) | `path.py` | Arc length of the vessel's projection on the path [m]. |
| [`as_dict()`](vessel_model.md#dynamics.as_dict) | `dynamics.py` | A parameter vector as a dictionary by name. |
| [`as_run()`](vessel_model.md#feb_logs.as_run) | `feb_logs.py` | A `build_dataset.Run` over [t_start, t_end], pose decimated to `rate` Hz (July rate). |
| [`as_vector()`](vessel_model.md#dynamics.as_vector) | `dynamics.py` | Parameters as a vector, in the order of `PARAM_NAMES`. |
| [`Tracker._associate()`](rl_policy_perception.md#tracking.Tracker._associate) | `tracking.py` | Greedy nearest-neighbour assignment of detections to tracks. |
| [`ContextManager._attach_admissibility()`](rl_policy_perception.md#context.ContextManager._attach_admissibility) | `context.py` | Work out the lateral distance still needed and whether each side has the room for it. |
| [`ContextManager._attach_gates()`](rl_policy_perception.md#context.ContextManager._attach_gates) | `context.py` | Add the proximity gate and the *in extremis* flag. |
| [`ContextManager._attach_stop_view()`](rl_policy_perception.md#context.ContextManager._attach_stop_view) | `context.py` | Add the geometry from the fitted hull, which only the stop test reads. |
| [`ContextManager._attach_truth()`](rl_policy_perception.md#context.ContextManager._attach_truth) | `context.py` | Pair the track with the nearest true target. |
| [`ContextManager.attach_truth()`](rl_policy_perception.md#context.ContextManager.attach_truth) | `context.py` | Add the true geometry when perception and physical state differ. |
| [`ScenarioGenerator._attempt()`](rl_policy_world.md#scenario.ScenarioGenerator._attempt) | `scenario.py` | Draw one candidate and check it. |
| [`ScenarioGenerator._backward_solve()`](rl_policy_world.md#scenario.ScenarioGenerator._backward_solve) | `scenario.py` | Find the start of a target that will produce the wanted DCPA and TCPA. |
| [`class _Band`](rl_policy_world.md#corridor._Band) | `corridor.py` | The strip along the path that head-on targets keep to in basin mode. |
| [`class Basin`](rl_policy_world.md#corridor.Basin) | `corridor.py` | A straight path inside the whole basin. |
| [`class Batch`](vessel_model.md#simulate.Batch) | `simulate.py` | Pre-gridded runs, ready for repeated simulation. |
| [`beam_bearings()`](rl_policy_vessel_sensors.md#lidar_pooling.beam_bearings) | `lidar_pooling.py` | Bearing of every beam [deg], in [-180, 180): beam 0 ahead, then clockwise. |
| [`LiveEnv.begin()`](field_trials_bridge.md#p3_bridge.LiveEnv.begin) | `p3_bridge.py` | Load the scenario's map and path and perceive the first frame (the reset observation). |
| [`best_delay()`](field_bench_tools.md#ego_estimate_check.best_delay) | `ego_estimate_check.py` | Delay d (s) minimising rms(est(T) - ref(T - d)): > 0 means the estimate is late. |
| [`best_replay_buffer_path()`](rl_policy_training.md#training_support.best_replay_buffer_path) | `training_support.py` | The buffer saved with `best_model.zip`. |
| [`bind_udp()`](field_trials_bridge.md#field_common.bind_udp) | `field_common.py` | A UDP socket that owns its port: a second program on it gets an OSError. |
| [`bluefin_run()`](field_trial_analysis.md#open_loop.bluefin_run) | `open_loop.py` | One run in the format of the identified model. |
| [`class BluefinFrame`](field_trials_link.md#log_parser.BluefinFrame) | `log_parser.py` | One LiDAR scan with the vessel's latest pose, speed and readings. |
| [`body()`](field_bench_tools.md#ego_estimate_check.body) | `ego_estimate_check.py` | Velocity on the map to surge and sway. |
| [`body_offset()`](rl_policy_perception.md#geometry.body_offset) | `geometry.py` | `p_to` in the body frame of a vessel at `p_from`, as (ahead, to starboard). |
| [`bootstrap()`](vessel_model.md#fit_final.bootstrap) | `fit_final.py` | Refit on resampled runs. |
| [`ASVLidarEnv._border_clearance()`](rl_policy_env.md#env.ASVLidarEnv._border_clearance) | `env.py` | Distance to the nearest channel limit; negative outside. |
| [`boundary_clearance()`](safety_layer.md#common.boundary_clearance) | `common.py` | Distance from the hull to the map polygon, (K, n), per edge along its normal. |
| [`boundary_clearance()`](field_trial_analysis.md#trial_metrics.boundary_clearance) | `trial_metrics.py` | `ASVLidarEnv._hull_boundary_distance`: hull to the boundary polygon, 0 once a corner is out. |
| [`boundary_distance()`](rl_policy_vessel_sensors.md#boundary_raycast.boundary_distance) | `boundary_raycast.py` | Scalar convenience wrapper over `points_boundary_distance`. |
| [`boundary_ranges()`](rl_policy_vessel_sensors.md#boundary_raycast.boundary_ranges) | `boundary_raycast.py` | Raw metric ranges, for tests, rendering and diagnostics. |
| [`boundary_scan()`](rl_policy_vessel_sensors.md#boundary_raycast.boundary_scan) | `boundary_raycast.py` | The `boundary` branch: 7 rays, scaled to closeness like the LiDAR sectors. |
| [`bow_crossing_factor()`](rl_policy_perception.md#cpa_cri.bow_crossing_factor) | `cpa_cri.py` | Higher risk when the own ship lies across the target's bow. |
| [`braking_profile()`](rl_policy_vessel_sensors.md#stopping.braking_profile) | `stopping.py` | (time [s], distance along the heading [m]) from surge `u0` until the vessel has stopped. |
| [`braking_thrust()`](rl_policy_vessel_sensors.md#ship.braking_thrust) | `ship.py` | Reverse thrust at a negative command [N], from the forward law and the reverse efficiency. |
| [`branch_feature_names()`](rl_policy_perception.md#observation.branch_feature_names) | `observation.py` | Human names for one branch's dimensions, for the panel's drill-down. |
| [`class Bridge`](field_trials_bridge.md#p3_bridge.Bridge) | `p3_bridge.py` | Perception, policy and command for each sensor frame. |
| [`bridge_logs()`](field_trial_analysis.md#synthetic.bridge_logs) | `synthetic.py` | The logs the bridge would write for a simulated episode. |
| [`bridge_scenario()`](field_trial_analysis.md#twin.bridge_scenario) | `twin.py` | The scenario the bridge used, from its log. |
| [`ContextManager._build()`](rl_policy_perception.md#context.ContextManager._build) | `context.py` | Build the context of one track from its perceived motion. |
| [`build()`](rl_policy_world.md#corridor.build) | `corridor.py` | Build one corridor from explicit parameters, centred in the basin. |
| [`build()`](rl_policy_evaluation.md#field_test_cases.build) | `field_test_cases.py` | The scenario generator's draw for a case (None if the draw caps out). |
| [`ObservationBuilder.build()`](rl_policy_perception.md#observation.ObservationBuilder.build) | `observation.py` | Assemble one observation, building this step's contexts as it goes. |
| [`build()`](rl_policy_evaluation.md#test_set_builder.build) | `test_set_builder.py` | (episodes, report) of a version, "1.0" to "4.0"; version 1 takes about 25 minutes. |
| [`build_basin()`](rl_policy_world.md#corridor.build_basin) | `corridor.py` | Build a leg across the open basin from its two end points. |
| [`InfoMixin._build_info()`](rl_policy_env.md#env_info.InfoMixin._build_info) | `env_info.py` | One step's `info`: motion, command, scene, perception, outcome, reward and panel. |
| [`ASVLidarEnv._build_observation()`](rl_policy_env.md#env.ASVLidarEnv._build_observation) | `env.py` | Collect the measured values and hand them to the `ObservationBuilder`. |
| [`build_parser()`](field_trials_bridge.md#udp_live_p3.build_parser) | `udp_live_p3.py` | The command-line options. |
| [`build_parser()`](field_trials_manoeuvre.md#udp_manoeuvre.build_parser) | `udp_manoeuvre.py` | The command-line options, one sub-command per manoeuvre. |
| [`build_parser()`](field_trials_link.md#udp_raw_logger.build_parser) | `udp_raw_logger.py` | The command-line options. |
| [`ScenarioMixin._build_path()`](rl_policy_env.md#env_scenarios.ScenarioMixin._build_path) | `env_scenarios.py` | Straight or curved path between the start and the goal. |
| [`build_stopping_table()`](field_trials_bridge.md#p3_bridge.build_stopping_table) | `p3_bridge.py` | Compute the stopping profiles for all speeds and save them. |
| [`build_v4()`](rl_policy_evaluation.md#test_set_builder.build_v4) | `test_set_builder.py` | Build version 4: replace every episode the oracle rejects. |
| [`by_walls()`](field_bench_tools.md#position_check.by_walls) | `position_check.py` | (base_link in the pool, m from its left and near walls; heading in the pool), or None where a direction has no wall. |
| [`c15_water()`](field_trial_analysis.md#make_tables.c15_water) | `make_tables.py` | C-15, water part: every decision's observation inside its space; command path p99 < 0.5 s. |
| [`c16_verdict()`](field_trial_analysis.md#trial_metrics.c16_verdict) | `trial_metrics.py` | C-16: in each core encounter type of family B, at least 2 of the runs that reach the closest approach without a stop pass the rule conditions (registered with 3 runs per type). |
| [`c17()`](field_trial_analysis.md#make_tables.c17) | `make_tables.py` | C-17: pooled family C field successes not below the one-sided 95 % binomial lower bound of the pooled simulated rate of the same cells, for the same number of runs. |
| [`c18_open_loop_verdict()`](field_trial_analysis.md#open_loop.c18_open_loop_verdict) | `open_loop.py` | C-18: is the calibrated model better than the training model at every window? |
| [`c19_verdict()`](field_trial_analysis.md#coverage.c19_verdict) | `coverage.py` | C-19: is every quantity inside the range seen in training? |
| [`c20()`](field_trial_analysis.md#make_tables.c20) | `make_tables.py` | C-20: how often the safety layer would have changed a command. |
| [`RewardFunction.__call__()`](rl_policy_reward.md#reward.RewardFunction.__call__) | `reward.py` | Compute the reward of one step. |
| [`_centre_in_basin()`](rl_policy_world.md#corridor._centre_in_basin) | `corridor.py` | Rotate the corridor so that its chord lies on the basin's long axis, then centre it. |
| [`channel_room()`](rl_policy_perception.md#geometry.channel_room) | `geometry.py` | Distance to the channel limits abeam, `(starboard, port)` [m], from the map. |
| [`check()`](vessel_model.md#acceptance.check) | `acceptance.py` | Print and record the result of one test. |
| [`check()`](field_bench_tools.md#position_check.check) | `position_check.py` | {topic, "walls" or "bridge": end, to_goal_m, error_m, heading_error_deg, jump_m, jumps} of one run. |
| [`check_file()`](field_trials_link.md#udp_raw_logger.check_file) | `udp_raw_logger.py` | Count the kinds of lines in a saved log. |
| [`check_formulation()`](field_trials_bridge.md#p3_bridge.check_formulation) | `p3_bridge.py` | The run record against the constants the bridge runs with. |
| [`check_layer()`](field_trial_analysis.md#selftest.check_layer) | `selftest.py` | A layer stop counts only while the run goes on. |
| [`check_observation()`](rl_policy_evaluation.md#play.check_observation) | `play.py` | Validate one observation against the frozen contract. |
| [`check_open_loop()`](field_trial_analysis.md#selftest.check_open_loop) | `selftest.py` | The logged commands must reproduce the track with the right vessel. |
| [`check_rules()`](field_trial_analysis.md#selftest.check_rules) | `selftest.py` | The rule checks must give the same result on the logs as in the simulator. |
| [`check_run()`](field_bench_tools.md#p3_shadow_replay.check_run) | `p3_shadow_replay.py` | Check the logs of one run. |
| [`_check_same_formulation()`](rl_policy_training.md#training_options._check_same_formulation) | `training_options.py` | Stop a resume if the reward or the scenarios changed since the run started. |
| [`check_twins()`](field_trial_analysis.md#selftest.check_twins) | `selftest.py` | A run simulated again must repeat itself. |
| [`check_twins_by_session()`](field_trial_analysis.md#selftest.check_twins_by_session) | `selftest.py` | The twins of a run are looked up in its own session folder. |
| [`_checked()`](rl_policy_training.md#field_training._checked) | `field_training.py` | Walls, panel gaps, not a near-duplicate, an A* route: the layout, or None. |
| [`class _CheckedLabel`](safety_layer.md#safety_v21._CheckedLabel) | `safety_v21.py` | Presents a V21 fallback plan to the stop detector as the checked `brake` branch. |
| [`checkpoint_steps()`](rl_policy_training.md#training_options.checkpoint_steps) | `training_options.py` | The step counts of a run's checkpoints, `<algo>_<steps>_steps.zip`. |
| [`choose_episodes()`](rl_policy_evaluation.md#test_asv.choose_episodes) | `test_asv.py` | Episodes as {"id", "built" (the scenario), "seed", "class", "about"}. |
| [`clamp_to_corridor()`](rl_policy_world.md#targets.clamp_to_corridor) | `targets.py` | Keep a confined target inside the channel by turning it towards the channel's direction. |
| [`classify()`](vessel_model.md#build_dataset.classify) | `build_dataset.py` | Label a run 'moving' or 'static'. |
| [`classify()`](rl_policy_perception.md#encounter.classify) | `encounter.py` | Classify one encounter from its geometry; no state. |
| [`ScenarioGenerator._classify()`](rl_policy_world.md#scenario.ScenarioGenerator._classify) | `scenario.py` | Class computed from the finished geometry. |
| [`classify()`](field_trials_link.md#udp_raw_logger.classify) | `udp_raw_logger.py` | (kind, what the bridges' decoder does with the line). |
| [`clean_replay_buffers()`](rl_policy_training.md#training_support.clean_replay_buffers) | `training_support.py` | After training: delete the run's buffers except those asked for. |
| [`ASVLidarEnv._clear_state()`](rl_policy_env.md#env.ASVLidarEnv._clear_state) | `env.py` | Set every per-episode variable to its starting value. |
| [`_clip_convex()`](rl_policy_world.md#corridor._clip_convex) | `corridor.py` | Sutherland-Hodgman: `subject` clipped to the convex, CCW `clip`. |
| [`ASVLidarEnv.close()`](rl_policy_env.md#env.ASVLidarEnv.close) | `env.py` | Close the window. |
| [`UdpLink.close()`](field_trials_link.md#ros2_relay.UdpLink.close) | `ros2_relay.py` | Send zero commands if needed, then close the sockets and the log. |
| [`TelemetryView.close()`](field_trials_link.md#telemetry_view.TelemetryView.close) | `telemetry_view.py` | Finish the video and close the window. |
| [`Runner.close_files()`](field_trials_manoeuvre.md#udp_manoeuvre.Runner.close_files) | `udp_manoeuvre.py` | Close the log files and write the `.meta.json` file. |
| [`closeness_from_ranges()`](rl_policy_vessel_sensors.md#lidar_pooling.closeness_from_ranges) | `lidar_pooling.py` | Scale ranges to closeness: 1 = touching, 0 = clear to the maximum range. |
| [`class Cluster`](rl_policy_perception.md#tracking.Cluster) | `tracking.py` | One segment of the scan: its centroid and returns in the world frame. |
| [`cluster_scan()`](rl_policy_perception.md#tracking.cluster_scan) | `tracking.py` | `segment_scan`, but only the centroids. |
| [`cmd_boot()`](vessel_model.md#fit_final.cmd_boot) | `fit_final.py` | Bootstrap resamples [n0, n1). |
| [`cmd_dry()`](vessel_model.md#refit_v4.cmd_dry) | `refit_v4.py` | Report the cuts and time one evaluation of the objective. |
| [`cmd_fit()`](vessel_model.md#refit_feb.cmd_fit) | `refit_feb.py` | Fit to the July and February data together. |
| [`cmd_fit()`](vessel_model.md#refit_v4.cmd_fit) | `refit_v4.py` | Fit from three starts and save the best. |
| [`cmd_percent_to_angle()`](vessel_model.md#dynamics.cmd_percent_to_angle) | `dynamics.py` | Map a *transmitted* `$CMD` rudder percent to commanded rudder angle (rad). |
| [`cmd_report()`](vessel_model.md#refit_v4.cmd_report) | `refit_v4.py` | Compare the refit with the present model on the test runs. |
| [`cmd_start()`](vessel_model.md#fit_final.cmd_start) | `fit_final.py` | One optimiser start. |
| [`collision_contact_times()`](safety_layer.md#safety_v21.collision_contact_times) | `safety_v21.py` | First predicted scored-collision time per column (inflated own hull); inf if none. |
| [`collision_escape_time()`](safety_layer.md#safety_v21.collision_escape_time) | `safety_v21.py` | safety_estop.escape_time with the scored collision geometry. |
| [`ASVLidarEnv.collision_kind()`](rl_policy_env.md#env.ASVLidarEnv.collision_kind) | `env.py` | "boundary", "obstacle", "target" or None. |
| [`InfoMixin._colregs_block()`](rl_policy_env.md#env_info.InfoMixin._colregs_block) | `env_info.py` | The COLREGs block of the display panel. |
| [`colregs_group()`](rl_policy_reward.md#terms.colregs_group) | `terms.py` | The COLREGs terms combined into one value. |
| [`class Command`](field_trials_bridge.md#p3_bridge.Command) | `p3_bridge.py` | One command to the vessel. |
| [`ReferenceController._command()`](rl_policy_evaluation.md#reference_controller.ReferenceController._command) | `reference_controller.py` | Turn the chosen offset and speed into an action. |
| [`common_args()`](field_trials_manoeuvre.md#udp_manoeuvre.common_args) | `udp_manoeuvre.py` | The link and safety options, accepted before or after the manoeuvre name. |
| [`comparable()`](field_bench_tools.md#p3_parity_replay.comparable) | `p3_parity_replay.py` | A decision's diagnostics as JSON, run times and the bulky keys left out. |
| [`compare()`](field_bench_tools.md#p3_parity_replay.compare) | `p3_parity_replay.py` | Compare the simulator and the bridge, decision by decision. |
| [`compare()`](field_trial_analysis.md#twin.compare) | `twin.py` | Field against one model's twins: outcome agreement and each metric's percentile. |
| [`compare_decision()`](field_bench_tools.md#p3_parity_replay.compare_decision) | `p3_parity_replay.py` | Compare two decisions of the safety layer. |
| [`compare_imu()`](field_bench_tools.md#ros2_relay_check.compare_imu) | `ros2_relay_check.py` | Compare the two IMU records, axis by axis. |
| [`compare_trace()`](field_bench_tools.md#p3_parity_replay.compare_trace) | `p3_parity_replay.py` | Compare a simulation with its recorded trace. |
| [`compliance_cost_ratio()`](rl_policy_reward.md#audit.compliance_cost_ratio) | `audit.py` | Cost of violating the rules over the cost of following them, for one encounter. |
| [`config_table()`](field_trials_bridge.md#udp_live_p3.config_table) | `udp_live_p3.py` | What each name in CONFIG stands for. |
| [`config_tests()`](field_bench_tools.md#p3_stop_tests.config_tests) | `p3_stop_tests.py` | A run started by hand: CONFIG, the command line over it, wrong values, and the run's name. |
| [`confinement_geometry()`](rl_policy_world.md#scenario.confinement_geometry) | `scenario.py` | The water a confined target keeps to. |
| [`confinement_violation()`](rl_policy_world.md#targets.confinement_violation) | `targets.py` | How far a confined target is outside its channel [m]; None if inside or unconfined. |
| [`class ConsoleLog`](rl_policy_training.md#training_process.ConsoleLog) | `training_process.py` | Copies the console output to a file while the `with` block runs. |
| [`_constants()`](rl_policy_constants.md#baseline_config._constants) | `baseline_config.py` | Every upper-case setting in `constants.py`: a changed number anywhere in the formulation is a mismatch; a changed comment is not. |
| [`constants_record()`](field_trials_bridge.md#p3_bridge.constants_record) | `p3_bridge.py` | The constants that define the observation and the commands. |
| [`ScenarioGenerator._containment_ok()`](rl_policy_world.md#scenario.ScenarioGenerator._containment_ok) | `scenario.py` | Confined targets start and stay inside the channel; crossing targets start outside it. |
| [`class Context`](field_trials_manoeuvre.md#udp_manoeuvre.Context) | `udp_manoeuvre.py` | What a manoeuvre may use: a clock, a wait and the event log. |
| [`context_features()`](rl_policy_perception.md#observation.context_features) | `observation.py` | The encounter state that the reward uses, from perceived values and the map only. |
| [`continuation()`](safety_layer.md#safety_v3.continuation) | `safety_v3.py` | The stored plan one step on (its certified steps only; empty when spent), padded to the horizon for checking with the rudder centred and coasting propulsion -- never a brake held past the plan. |
| [`continuation_bank()`](safety_layer.md#safety_estop.continuation_bank) | `safety_estop.py` | (tails, decisions - 1, 2): stop, turn-then-stop and turn-cruise-stop tails, truncated. |
| [`corners()`](safety_layer.md#safety_v20_contingency.corners) | `safety_v20_contingency.py` | Inflated hull corners, (..., 4, 2). |
| [`corners_outside()`](safety_layer.md#safety_estop.corners_outside) | `safety_estop.py` | True where any true-hull corner lies outside the map polygon, (K, n). |
| [`FrameHandler.correction_deg()`](field_trials_bridge.md#udp_live_p3.FrameHandler.correction_deg) | `udp_live_p3.py` | What --correct-heading adds to the received heading now, deg clockwise (--map-rotation is not part of it). |
| [`ASVLidarEnv.corridor_bounds_x()`](rl_policy_env.md#env.ASVLidarEnv.corridor_bounds_x) | `env.py` | Smallest and largest x of the channel edges. |
| [`ASVLidarEnv.corridor_breadths`](rl_policy_env.md#env.ASVLidarEnv.corridor_breadths) | `env.py` | Channel width in ship breadths. |
| [`coverage()`](field_trial_analysis.md#coverage.coverage) | `coverage.py` | Compare the identified vessel with the vessels seen in training. |
| [`cpa()`](rl_policy_perception.md#cpa_cri.cpa) | `cpa_cri.py` | Distance [m] and time [s] of the closest point of approach. |
| [`_cpa_from()`](rl_policy_vessel_sensors.md#stopping._cpa_from) | `stopping.py` | Closest distance of a point that moves at constant velocity. |
| [`cpa_products()`](rl_policy_perception.md#geometry.cpa_products) | `geometry.py` | DCPA, TCPA and two quantities at the predicted CPA. |
| [`create_safety_filter()`](rl_policy_env.md#safety_filters.create_safety_filter) | `safety_filters.py` | `safety_v<N>.SafetyFilterV<N>`; a number above the newest version gives version 3. |
| [`cri()`](rl_policy_perception.md#cpa_cri.cri) | `cpa_cri.py` | How dangerous the encounter is: the collision risk index, from 0 to 1. |
| [`crossing_escape_feasible()`](rl_policy_world.md#scenario.crossing_escape_feasible) | `scenario.py` | Can the own ship still avoid this crossing by a lawful action? |
| [`_crossing_port()`](rl_policy_perception.md#encounter._crossing_port) | `encounter.py` | Target on the port bow, crossing from left to right. |
| [`crossing_side()`](rl_policy_perception.md#encounter.crossing_side) | `encounter.py` | Side the target crosses from: "starboard", "port" or "none". |
| [`_crossing_starboard()`](rl_policy_perception.md#encounter._crossing_starboard) | `encounter.py` | Target on the starboard bow, crossing from right to left. |
| [`ReferencePath.curvature()`](rl_policy_world.md#path.ReferencePath.curvature) | `path.py` | Signed curvature at a vertex [1/m], positive to starboard (Menger curvature). |
| [`curved_points()`](rl_policy_world.md#path.curved_points) | `path.py` | Quadratic Bezier curve with a random control point (path modes "curve" and "mixed"). |
| [`d_req()`](rl_policy_perception.md#geometry.d_req) | `geometry.py` | Required distance between the centres of two vessels abeam [m]: `2 * d_abeam`. |
| [`danger_passed()`](field_trials_bridge.md#emergency_stop.danger_passed) | `emergency_stop.py` | True when no active encounter is still close and closing. |
| [`datasets()`](vessel_model.md#refit_feb.datasets) | `refit_feb.py` | The July runs and the February segments. |
| [`datasets()`](vessel_model.md#refit_v4.datasets) | `refit_v4.py` | The July runs, split into training and test, before and after `trim()`. |
| [`dcpa_over_stop()`](rl_policy_vessel_sensors.md#stopping.dcpa_over_stop) | `stopping.py` | Smallest centre distance to a target while the own ship stops and afterwards [m]. |
| [`SafetyLayer.decide()`](field_trials_bridge.md#p3_bridge.SafetyLayer.decide) | `p3_bridge.py` | One decision on the environment's current perception (as `env.step` calls it). |
| [`class Decision`](field_trials_bridge.md#p3_bridge.Decision) | `p3_bridge.py` | Everything about one decision. |
| [`decision_record()`](field_trials_bridge.md#p3_bridge.decision_record) | `p3_bridge.py` | A decision as one line of `decisions.jsonl`. |
| [`decode()`](field_bench_tools.md#p3_parity_replay.decode) | `p3_parity_replay.py` | Send the sensor data through the text format and read it back. |
| [`default_cases()`](field_trial_analysis.md#synthetic.default_cases) | `synthetic.py` | The test episodes used when none are named. |
| [`ScenarioMixin.define_stage()`](rl_policy_env.md#env_scenarios.ScenarioMixin.define_stage) | `env_scenarios.py` | Add a curriculum stage in this process and switch to it. |
| [`Lidar._degrade()`](rl_policy_vessel_sensors.md#asv_lidar.Lidar._degrade) | `asv_lidar.py` | Apply the masked arc astern and the random loss of beams. |
| [`ShipModel._delayed_command()`](rl_policy_vessel_sensors.md#ship.ShipModel._delayed_command) | `ship.py` | Pure delay of the rudder command, as in `ship_model_v3.ShipModel`. |
| [`derivatives()`](vessel_model.md#dynamics.derivatives) | `dynamics.py` | Rate of change of the vessel's state: the equations of motion. |
| [`descend()`](field_trials_manoeuvre.md#calibration_report.descend) | `calibration_report.py` | Levenberg-Marquardt from one start. |
| [`describe()`](field_trials_manoeuvre.md#udp_manoeuvre.describe) | `udp_manoeuvre.py` | The manoeuvre in one line of text. |
| [`development_set()`](rl_policy_training.md#validation.development_set) | `validation.py` | The decoupled validation scenarios: `per_class` of each encounter type, stage 5. |
| [`differential_evolution()`](vessel_model.md#fit_model.differential_evolution) | `fit_model.py` | Vectorised DE/rand/1/bin. |
| [`_dilate()`](rl_policy_world.md#feasibility_st._dilate) | `feasibility_st.py` | Grow the marked area of a grid. |
| [`disable_efficiency_mode()`](rl_policy_training.md#training_support.disable_efficiency_mode) | `training_support.py` | Keep Windows from moving this process to the slow cores when it runs in the background (measured on TQC: 14 steps/s against 4-5). |
| [`class Display`](field_trials_bridge.md#udp_live_p3.Display) | `udp_live_p3.py` | A plain operator panel: map, scan, tracks, command, stop and shadow state. |
| [`distance_to_domain()`](rl_policy_perception.md#cpa_cri.distance_to_domain) | `cpa_cri.py` | Distance from the edge of the ship domain to the target; 0 inside it. |
| [`domain_intrusion()`](rl_policy_reward.md#terms.domain_intrusion) | `terms.py` | Deepest intrusion into the ship domain over the true targets, in [0, 1]. |
| [`domain_scale()`](rl_policy_perception.md#cpa_cri.domain_scale) | `cpa_cri.py` | Radius of the ship domain at a relative bearing. |
| [`_downsample_stride()`](field_trials_link.md#log_parser._downsample_stride) | `log_parser.py` | Take evenly spaced elements of an array. |
| [`Runner.drain()`](field_trials_manoeuvre.md#udp_manoeuvre.Runner.drain) | `udp_manoeuvre.py` | Receive until the monotonic time `until` (at least one short wait). |
| [`class _Draw`](field_trials_bridge.md#p3_bridge._Draw) | `p3_bridge.py` | Stands in for the staleness stream: staleness is supplied, never drawn. |
| [`Renderer.draw()`](rl_policy_evaluation.md#render.Renderer.draw) | `render.py` | Draw one frame of the scene and its panel. |
| [`TargetHull.draw()`](field_trials_bridge.md#target_hull.TargetHull.draw) | `target_hull.py` | The scan of a decision, with the hull and the squares drawn (`drawn`), or as it came where there is nothing to draw. |
| [`TelemetryView._draw()`](field_trials_link.md#telemetry_view.TelemetryView._draw) | `telemetry_view.py` | Draw one frame. |
| [`ScenarioMixin._draw_handback()`](rl_policy_env.md#env_scenarios.ScenarioMixin._draw_handback) | `env_scenarios.py` | Decide whether this episode starts from a recorded state, and draw it. |
| [`ScenarioMixin._draw_scenario()`](rl_policy_env.md#env_scenarios.ScenarioMixin._draw_scenario) | `env_scenarios.py` | A collided layout to replay, a field layout, or a scenario of the current stage. |
| [`Tracker._draw_velocity_noise()`](rl_policy_perception.md#tracking.Tracker._draw_velocity_noise) | `tracking.py` | Draw the velocity error of one track for this step. |
| [`drift_iqr()`](vessel_model.md#simulate.drift_iqr) | `simulate.py` | Pooled interquartile range of the drift angle (course minus heading). |
| [`effective_speed_reference()`](rl_policy_reward.md#terms.effective_speed_reference) | `terms.py` | Speed reference of the path term and scale of the time cost, with the reason for each. |
| [`class EgoWindow`](field_trials_bridge.md#udp_live_p3.EgoWindow) | `udp_live_p3.py` | Ego motion (surge, sway, yaw rate) from the pose lines over about one decision interval. |
| [`ASVLidarEnv._emergency_stop_override()`](rl_policy_env.md#env.ASVLidarEnv._emergency_stop_override) | `env.py` | Run the stop for this step; returns its propulsion command, or None when inactive. |
| [`class EmergencyStop`](field_trials_bridge.md#emergency_stop.EmergencyStop) | `emergency_stop.py` | The operator's stop: full astern until the vessel has stopped, then a hold until it may end. |
| [`class EmergencyStopMixin`](safety_layer.md#safety_estop.EmergencyStopMixin) | `safety_estop.py` | Commit to a permanent centred full-astern stop when contact is predicted certain. |
| [`UdpLink.emit()`](field_trials_link.md#ros2_relay.UdpLink.emit) | `ros2_relay.py` | Send one line to every connected program. |
| [`encounter_behaviour()`](field_trial_analysis.md#trial_metrics.encounter_behaviour) | `trial_metrics.py` | How the vessel behaved towards the target, by the rules of the simulator's checks. |
| [`ASVLidarEnv.encounter_contexts`](rl_policy_env.md#env.ASVLidarEnv.encounter_contexts) | `env.py` | The encounter with each tracked target, as of the last observation. |
| [`class EncounterClassifier`](rl_policy_perception.md#encounter.EncounterClassifier) | `encounter.py` | Holds the class of each track until another one has persisted. |
| [`class EncounterContext`](rl_policy_perception.md#context.EncounterContext) | `context.py` | Everything the reward, the observation and the metrics need about one target. |
| [`ContextManager._engage()`](rl_policy_perception.md#context.ContextManager._engage) | `context.py` | Start an encounter: record the class, side, heading and speed at this moment. |
| [`class EntropyBoost`](rl_policy_training.md#finetune_field.EntropyBoost) | `finetune_field.py` | Raise SAC's exploration at the start of a fine-tuning run. |
| [`env_kwargs()`](rl_policy_evaluation.md#setups.env_kwargs) | `setups.py` | `ASVLidarEnv` arguments for the set-up's plant ("identified" or "randomised"; `plant` overrides it). |
| [`class EpisodeActor`](rl_policy_training.md#training_support.EpisodeActor) | `training_support.py` | Deterministic actions of a trained policy; call `reset()` at each episode start. |
| [`class EpisodeViewer`](rl_policy_evaluation.md#episode_viewer.EpisodeViewer) | `episode_viewer.py` | Shows an environment's frames in the window, records them, or both. |
| [`escape_time()`](safety_layer.md#safety_estop.escape_time) | `safety_estop.py` | T*: the longest predicted time before contact over all candidate sequences. |
| [`ASVLidarEnv.estimated_pose()`](rl_policy_env.md#env.ASVLidarEnv.estimated_pose) | `env.py` | The last pose estimate received (x, y, heading). |
| [`SafetyFilterV2._evaluate()`](safety_layer.md#safety_v2.SafetyFilterV2._evaluate) | `safety_v2.py` | (time of first violation or inf, minimum clearance) per rollout column. |
| [`evaluate()`](rl_policy_evaluation.md#test_set.evaluate) | `test_set.py` | Run the whole set and write its result files. |
| [`FormulationEvalCallback._evaluate()`](rl_policy_training.md#validation.FormulationEvalCallback._evaluate) | `validation.py` | Run the validation set and keep the model if it is the best so far. |
| [`Runner.event()`](field_trials_manoeuvre.md#udp_manoeuvre.Runner.event) | `udp_manoeuvre.py` | Record something that happened, with its time. |
| [`Tracker._evidence()`](rl_policy_perception.md#tracking.Tracker._evidence) | `tracking.py` | Compare a detection with the track's oldest observation inside the window. |
| [`explain_colregs()`](rl_policy_reward.md#terms.explain_colregs) | `terms.py` | In words, why each COLREGs term has its value (for the panel). |
| [`ScanFrame.explains()`](rl_policy_perception.md#tracking.ScanFrame.explains) | `tracking.py` | True where this scan had a return within `radius` of each point. |
| [`_extend_budget()`](rl_policy_training.md#training_options._extend_budget) | `training_options.py` | Raise the step budget. |
| [`extended_tails()`](safety_layer.md#safety_v20_contingency.extended_tails) | `safety_v20_contingency.py` | Stop tails plus turn-then-cruise-then-stop tails, (71, decisions - 1, 2). |
| [`f1()`](field_trial_analysis.md#make_tables.f1) | `make_tables.py` | Table F1: field and simulated results per scenario. |
| [`facility_walls()`](rl_policy_world.md#corridor.facility_walls) | `corridor.py` | The room around the basin, as seen by the LiDAR before the boundary gate. |
| [`SafetyFilterV21._fallback()`](safety_layer.md#safety_v21.SafetyFilterV21._fallback) | `safety_v21.py` | Search again for a safe plan with braking or smaller distances. |
| [`feasibility_pool()`](rl_policy_vessel_sensors.md#lidar_pooling.feasibility_pool) | `lidar_pooling.py` | Largest distance in a sector that the vessel can still reach (Algorithm 1). |
| [`ScenarioMixin._feasible_layout()`](rl_policy_env.md#env_scenarios.ScenarioMixin._feasible_layout) | `env_scenarios.py` | A layout that leaves a route from start to goal: redrawn up to `FEASIBILITY_REDRAWS` times, then thinned from the path outwards. |
| [`_features()`](rl_policy_evaluation.md#test_set_builder._features) | `test_set_builder.py` | A scenario as a vector of fixed length, for measuring how alike two of them are. |
| [`feb_objective()`](vessel_model.md#refit_feb.feb_objective) | `refit_feb.py` | Prediction error on the February segments. |
| [`TelemetryView.feed()`](field_trials_link.md#telemetry_view.TelemetryView.feed) | `telemetry_view.py` | Take one telemetry line for the drawing. |
| [`field_development_set()`](rl_policy_training.md#formulation_v3.field_development_set) | `formulation_v3.py` | The v3 field development set (150 episodes; see the module docstring). |
| [`field_feasible()`](rl_policy_evaluation.md#paper2_set.field_feasible) | `paper2_set.py` | The field rules on one nominal run (see the module docstring). |
| [`ObstacleSampler.field_repair()`](rl_policy_world.md#obstacles.ObstacleSampler.field_repair) | `obstacles.py` | Perturbations of the recorded side-choice failure layout. |
| [`field_scenario()`](field_trials_bridge.md#p3_bridge.field_scenario) | `p3_bridge.py` | A basin leg from start to goal, as the simulator builds one (`corridor.build_basin`). |
| [`class FieldEvalCallback`](rl_policy_training.md#validation.FieldEvalCallback) | `validation.py` | The decoupled and the coupled validation scenarios: selected on together, reported apart (`dev/*`, `field/*`). |
| [`class FieldRun`](field_trial_analysis.md#trial_io.FieldRun) | `trial_io.py` | Everything the bridge logged in one run, as arrays with one entry per decision. |
| [`figure()`](field_bench_tools.md#ego_estimate_check.figure) | `ego_estimate_check.py` | Plot the estimates against the reference. |
| [`_fill_slots()`](rl_policy_evaluation.md#test_set_builder._fill_slots) | `test_set_builder.py` | A solvable replacement for every slot; returns ({slot: (scenario, seed)}, log of candidates). |
| [`SafetyFilterV2.filter()`](safety_layer.md#safety_v2.SafetyFilterV2.filter) | `safety_v2.py` | Return (action to execute, whether the filter changed it); a chosen brake is requested from the environment's stop latch. |
| [`SafetyFilterV21._filter()`](safety_layer.md#safety_v21.SafetyFilterV21._filter) | `safety_v21.py` | Check the action; try the fallback when no safe candidate was found. |
| [`SafetyFilterV4.filter()`](safety_layer.md#safety_v4.SafetyFilterV4.filter) | `safety_v4.py` | Check the policy's action and replace it if needed. |
| [`ASVLidarEnv._filter_action()`](rl_policy_env.md#env.ASVLidarEnv._filter_action) | `env.py` | Pass the action through the safety layer, when the environment has one. |
| [`finalise()`](field_trials_manoeuvre.md#udp_manoeuvre.finalise) | `udp_manoeuvre.py` | Derived values and checks; raises SystemExit with a plain message. |
| [`find_model()`](rl_policy_evaluation.md#trained_runs.find_model) | `trained_runs.py` | A `.zip` or a run directory (its `best_model.zip`), named by `model` or by the learner and seed. |
| [`find_replay_buffer()`](rl_policy_training.md#training_support.find_replay_buffer) | `training_support.py` | The buffer saved at a checkpoint: outside the repository, or in the run folder. |
| [`finish()`](field_trials_bridge.md#udp_live_p3.finish) | `udp_live_p3.py` | Close the logs and write `summary.json`. |
| [`Runner.finish()`](field_trials_manoeuvre.md#udp_manoeuvre.Runner.finish) | `udp_manoeuvre.py` | End the run: close everything and print a summary. |
| [`first_contact_times()`](safety_layer.md#safety_estop.first_contact_times) | `safety_estop.py` | First sample time of predicted physical contact per column; inf if none. |
| [`first_difference()`](field_bench_tools.md#p3_parity_replay.first_difference) | `p3_parity_replay.py` | Where two nested values first differ. |
| [`fit()`](field_trials_manoeuvre.md#calibration_report.fit) | `calibration_report.py` | Fit the model to the logs and estimate the uncertainty. |
| [`fit()`](vessel_model.md#fit_model.fit) | `fit_model.py` | Fit the model to the runs with the windowed objective. |
| [`Tracker._fit()`](rl_policy_perception.md#tracking.Tracker._fit) | `tracking.py` | A reliable hull fit for a detection, or None. |
| [`fit_once()`](vessel_model.md#fit_final.fit_once) | `fit_final.py` | One fit: differential evolution, then `polish()`. |
| [`fit_once()`](vessel_model.md#refit_v4.fit_once) | `refit_v4.py` | One fit: differential evolution, then `polish()`. |
| [`MapPosition.fix()`](field_trials_bridge.md#udp_live_p3.MapPosition.fix) | `udp_live_p3.py` | Keep the present angle between the two frames for the rest of the run. |
| [`ScenarioMixin._flagged_panels()`](rl_policy_env.md#env_scenarios.ScenarioMixin._flagged_panels) | `env_scenarios.py` | Panels placed on purpose, for scenarios flagged `conflict` or `occlusion`. |
| [`flags_for()`](rl_policy_evaluation.md#field_test_cases.flags_for) | `field_test_cases.py` | The generator flags of a case: the leg, the panels, the field stop box, the crossing side. |
| [`fmt()`](vessel_model.md#make_model.fmt) | `make_model.py` | Write a dictionary as Python source. |
| [`FrameHandler._follow_walls()`](field_trials_bridge.md#udp_live_p3.FrameHandler._follow_walls) | `udp_live_p3.py` | --correct-heading, once per decision. |
| [`forces()`](vessel_model.md#explain_numbers.forces) | `explain_numbers.py` | Force and moment components at state s (7, 1), as in dynamics.derivatives. |
| [`class Formatter`](field_trials_link.md#ros2_relay.Formatter) | `ros2_relay.py` | Turns ROS messages into the vessel's text lines. |
| [`formulation()`](rl_policy_constants.md#baseline_config.formulation) | `baseline_config.py` | Everything in the code that defines the learning problem. |
| [`formulation_switches()`](rl_policy_training.md#train_formulation.formulation_switches) | `train_formulation.py` | The settings of the reward and scenario draw that a resumed run must share. |
| [`ASVFeaturesExtractor.forward()`](rl_policy_perception.md#features_extractor.ASVFeaturesExtractor.forward) | `features_extractor.py` | Turn a batch of observations into feature vectors. |
| [`forward_thrust()`](rl_policy_vessel_sensors.md#ship.forward_thrust) | `ship.py` | Identified forward thrust at a command, newtons (zero for rpm <= 0). |
| [`frame_tests()`](field_bench_tools.md#p3_stop_tests.frame_tests) | `p3_stop_tests.py` | Test the bridge's decision step on made-up telemetry. |
| [`frame_to_gym_obs()`](field_trials_link.md#log_parser.frame_to_gym_obs) | `log_parser.py` | The frame as the observation of Paper 2. |
| [`frame_to_sensor()`](field_trials_bridge.md#p3_bridge.frame_to_sensor) | `p3_bridge.py` | A decoded `log_parser.BluefinFrame` in the simulator's frame and conventions. |
| [`class _FrameClock`](rl_policy_evaluation.md#episode_viewer._FrameClock) | `episode_viewer.py` | Replaces the renderer's clock: runs the window at `fps`, or does not wait (None). |
| [`frames_from_file()`](field_trials_link.md#log_parser.frames_from_file) | `log_parser.py` | Read a log and give its frames one after another. |
| [`free_grid()`](rl_policy_world.md#feasibility.free_grid) | `feasibility.py` | Boolean occupancy over `nav`'s bounding box: True where the hull fits. |
| [`free_name()`](field_trials_link.md#udp_raw_logger.free_name) | `udp_raw_logger.py` | `path`, or `path` with _2, _3, ... before the extension if it exists. |
| [`ScanFrame.from_scan()`](rl_policy_perception.md#tracking.ScanFrame.from_scan) | `tracking.py` | Build a `ScanFrame` from the ranges of one revolution. |
| [`frozen_baseline()`](rl_policy_evaluation.md#trained_runs.frozen_baseline) | `trained_runs.py` | The frozen configuration the run trained on (baseline-v3 when it does not say). |
| [`ObstacleSampler.gate()`](rl_policy_world.md#obstacles.ObstacleSampler.gate) | `obstacles.py` | Two obstacles either side of the path, leaving a drivable gap. |
| [`gate_beams()`](rl_policy_vessel_sensors.md#boundary_raycast.gate_beams) | `boundary_raycast.py` | Remove returns that end more than `margin` outside the boundary polygon. |
| [`Runner.generator()`](field_trials_manoeuvre.md#udp_manoeuvre.Runner.generator) | `udp_manoeuvre.py` | The generator of the chosen manoeuvre. |
| [`geometry_name()`](field_trials_bridge.md#udp_live_p3.geometry_name) | `udp_live_p3.py` | The case in the run's name: hard_3, L1, open (a leg by --start and --goal), july-1. |
| [`geometry_record()`](field_trials_bridge.md#p3_bridge.geometry_record) | `p3_bridge.py` | The map, path and panels, for the run's log. |
| [`ASVLidarEnv._get_obs()`](rl_policy_env.md#env.ASVLidarEnv._get_obs) | `env.py` | The observation of the current frame, built from estimates only. |
| [`git_head()`](field_trials_bridge.md#p3_bridge.git_head) | `p3_bridge.py` | The commit of the repository, or `unknown`. |
| [`_git_state()`](rl_policy_training.md#training_support._git_state) | `training_support.py` | The commit, and whether `src/` had uncommitted changes. |
| [`goal_reached()`](field_trials_bridge.md#udp_live_p3.goal_reached) | `udp_live_p3.py` | `ASVLidarEnv._reached_goal` on the current estimated pose, without changing the environment (the bridge never steps it, so its own path errors and goal distance are not kept up). |
| [`InfoMixin._governing_context()`](rl_policy_env.md#env_info.InfoMixin._governing_context) | `env_info.py` | The encounter the COLREGs reward was computed for, otherwise the closest one. |
| [`Server.greet()`](field_trials_bridge.md#field_common.Server.greet) | `field_common.py` | Send the handshake or the sign of life when it is due. |
| [`ground_speed()`](field_trial_analysis.md#trial_io.ground_speed) | `trial_io.py` | Speed over the track by centred differences spanning about 2 x `half_span_s`. |
| [`gyro_mean()`](field_bench_tools.md#ego_estimate_check.gyro_mean) | `ego_estimate_check.py` | Mean of the GYRO z samples in (T - span, T], minus the bias; span 0: the last sample. |
| [`SafetyFilterV3._handback_state()`](safety_layer.md#safety_v3.SafetyFilterV3._handback_state) | `safety_v3.py` | Is the vessel fast and straight enough to give the helm back to the policy? |
| [`FrameHandler.handle()`](field_trials_bridge.md#udp_live_p3.FrameHandler.handle) | `udp_live_p3.py` | Make one decision and send its command. |
| [`header_line()`](field_trials_link.md#ros2_relay.header_line) | `ros2_relay.py` | The `#RELAY,{...}` line at the head of --log: which pose topic and options the lines carry. |
| [`heading_intersection_deg()`](rl_policy_perception.md#cpa_cri.heading_intersection_deg) | `cpa_cri.py` | Angle between the headings, in [0, 360); 180 means reciprocal courses. |
| [`_heading_profile()`](rl_policy_world.md#corridor._heading_profile) | `corridor.py` | Heading along the corridor, from a raised-cosine turn rate. |
| [`horizon_table()`](field_trial_analysis.md#open_loop.horizon_table) | `open_loop.py` | Prediction error of every model against the length of the prediction. |
| [`ASVLidarEnv._hull_boundary_distance()`](rl_policy_env.md#env.ASVLidarEnv._hull_boundary_distance) | `env.py` | Distance from the hull to the boundary polygon; 0 when a corner is outside. |
| [`hull_fit_centre()`](rl_policy_perception.md#tracking.hull_fit_centre) | `tracking.py` | Centre of a hull of known size fitted to the returns from its visible faces. |
| [`ASVLidarEnv.hull_polygon()`](rl_policy_env.md#env.ASVLidarEnv.hull_polygon) | `env.py` | The four corners of the own hull, with the safety margin. |
| [`hull_polygon()`](rl_policy_world.md#targets.hull_polygon) | `targets.py` | `HULL_OFFSETS` placed at a pose; heading 0 is +y, clockwise positive. |
| [`hull_separation()`](rl_policy_evaluation.md#reference_controller.hull_separation) | `reference_controller.py` | Gap between two inflated hulls [m], a lower bound of the true distance; negative if they overlap. |
| [`ContextManager._hysteretic()`](rl_policy_perception.md#context.ContextManager._hysteretic) | `context.py` | Change the answer only when the margin leaves a +/-`band` metre zone. |
| [`imu_lines()`](field_trials_link.md#ros2_relay.imu_lines) | `ros2_relay.py` | GYRO (deg/s), ACCEL (m/s^2) and QUAT lines with a millisecond counter from the message stamp. |
| [`Lidar.__init__()`](rl_policy_vessel_sensors.md#asv_lidar.Lidar.__init__) | `asv_lidar.py` | Prepare the beam and sector bearings and an empty scan. |
| [`ContextManager.__init__()`](rl_policy_perception.md#context.ContextManager.__init__) | `context.py` | Store the thresholds and start without encounters. |
| [`EpisodeRecord.__init__()`](rl_policy_evaluation.md#episode_record.EpisodeRecord.__init__) | `episode_record.py` | Start an empty record. |
| [`ASVFeaturesExtractor.__init__()`](rl_policy_perception.md#features_extractor.ASVFeaturesExtractor.__init__) | `features_extractor.py` | Check the widths of the branches and build the two encoders. |
| [`Server.__init__()`](field_trials_bridge.md#field_common.Server.__init__) | `field_common.py` | The tool's side of the link: whom it listens to. |
| [`BluefinStreamDecoder.__init__()`](field_trials_link.md#log_parser.BluefinStreamDecoder.__init__) | `log_parser.py` | Set how the lines are read. |
| [`ObservationBuilder.__init__()`](rl_policy_perception.md#observation.ObservationBuilder.__init__) | `observation.py` | Create the slot manager and the context manager. |
| [`LiveEnv.__init__()`](field_trials_bridge.md#p3_bridge.LiveEnv.__init__) | `p3_bridge.py` | The simulator's environment, fed with measurements. |
| [`SafetyLayer.__init__()`](field_trials_bridge.md#p3_bridge.SafetyLayer.__init__) | `p3_bridge.py` | Create the layer in its E1 configuration. |
| [`ReferencePath.__init__()`](rl_policy_world.md#path.ReferencePath.__init__) | `path.py` | Store the points of the path and the distance along it. |
| [`UdpLink.__init__()`](field_trials_link.md#ros2_relay.UdpLink.__init__) | `ros2_relay.py` | Open the sockets and the log. |
| [`SafetyFilterV21.__init__()`](safety_layer.md#safety_v21.SafetyFilterV21.__init__) | `safety_v21.py` | Set the four additions of this version; E1 has all four off. |
| [`ShipModel.__init__()`](rl_policy_vessel_sensors.md#ship.ShipModel.__init__) | `ship.py` | Create a vessel at rest at the origin, heading +y. |
| [`TelemetryView.__init__()`](field_trials_link.md#telemetry_view.TelemetryView.__init__) | `telemetry_view.py` | Set up the window's content. |
| [`Track.__init__()`](rl_policy_perception.md#tracking.Track.__init__) | `tracking.py` | Start a track at a detection, with zero velocity. |
| [`Tracker.__init__()`](rl_policy_perception.md#tracking.Tracker.__init__) | `tracking.py` | Set up the tracker without any tracks. |
| [`FrameHandler.__init__()`](field_trials_bridge.md#udp_live_p3.FrameHandler.__init__) | `udp_live_p3.py` | Set up one run: logs, counters and stops. |
| [`Runner.__init__()`](field_trials_manoeuvre.md#udp_manoeuvre.Runner.__init__) | `udp_manoeuvre.py` | Prepare the run; nothing is sent yet. |
| [`FormulationEvalCallback.__init__()`](rl_policy_training.md#validation.FormulationEvalCallback.__init__) | `validation.py` | Build the validation set and the evaluation environment. |
| [`ASVLidarEnv._init_channel()`](rl_policy_env.md#env.ASVLidarEnv._init_channel) | `env.py` | A supplied channel is kept for every episode. |
| [`_init_worker()`](rl_policy_evaluation.md#common._init_worker) | `common.py` | Prepare one process of the pool: environment and model. |
| [`class InlineShadow`](field_trials_bridge.md#udp_live_p3.InlineShadow) | `udp_live_p3.py` | The shadow layer in this process, on the bridge's own environment. |
| [`_inside_box()`](rl_policy_training.md#field_training._inside_box) | `field_training.py` | Does the target start with its whole hull inside the wall box? |
| [`inside_domain()`](rl_policy_perception.md#cpa_cri.inside_domain) | `cpa_cri.py` | True when the target is inside the own ship domain. |
| [`Runner.inside_fence()`](field_trials_manoeuvre.md#udp_manoeuvre.Runner.inside_fence) | `udp_manoeuvre.py` | True or False against --fence (shrunk by the margin), None without a fence or a pose. |
| [`inside_polygon()`](safety_layer.md#safety_v20_contingency.inside_polygon) | `safety_v20_contingency.py` | Point-in-polygon for the map polygon whose vertices are `edges_a` in order. |
| [`install_overlay()`](rl_policy_evaluation.md#trained_runs.install_overlay) | `trained_runs.py` | Install the baseline's formulation overlay, if it has one, with its stage schedule. |
| [`iqm()`](rl_policy_evaluation.md#metrics.iqm) | `metrics.py` | Interquartile mean: mean of the middle 50 % of the data. |
| [`is_confined()`](rl_policy_world.md#targets.is_confined) | `targets.py` | Does this class keep the target inside the channel? |
| [`FrameHandler._issue()`](field_trials_bridge.md#udp_live_p3.FrameHandler._issue) | `udp_live_p3.py` | The command that goes out: the pause and the end of the layer's braking replace it by zeros. |
| [`SafetyLayer.issued()`](field_trials_bridge.md#p3_bridge.SafetyLayer.issued) | `p3_bridge.py` | The command that went out after this decision (`env.step`'s issued-command call). |
| [`ScenarioMixin._jittered()`](rl_policy_env.md#env_scenarios.ScenarioMixin._jittered) | `env_scenarios.py` | The state with its heading and speed varied, kept only if the hull stays clear. |
| [`jsonable()`](field_trials_bridge.md#p3_bridge.jsonable) | `p3_bridge.py` | JSON-ready copy: arrays to lists, non-finite floats to strings, dataclasses to dicts. |
| [`kasa()`](vessel_model.md#feb_analysis.kasa) | `feb_analysis.py` | Algebraic circle fit: radius and rms residual. |
| [`FrameHandler._keep_between()`](field_trials_bridge.md#udp_live_p3.FrameHandler._keep_between) | `udp_live_p3.py` | A scan between two decisions, with the last pose if that is as near as a decision's must be; dropped otherwise. |
| [`_keep_budget_model()`](rl_policy_training.md#train_asv._keep_budget_model) | `train_asv.py` | Keep the model at the frozen budget as `final_model_2500000.zip`. |
| [`ASVLidarEnv._keep_for_replay()`](rl_policy_env.md#env.ASVLidarEnv._keep_for_replay) | `env.py` | Keep a field layout that ended in a collision (`failure_replay` stages). |
| [`class Kinds`](field_trials_link.md#udp_raw_logger.Kinds) | `udp_raw_logger.py` | Counts, first example and rate of each line kind. |
| [`kinematics()`](vessel_model.md#feb_logs.kinematics) | `feb_logs.py` | Uniform grid and Savitzky-Golay derivatives (quadratic, `win` samples). |
| [`lateral_border_clearance()`](rl_policy_evaluation.md#metrics.lateral_border_clearance) | `metrics.py` | Distance from the hull to the nearer side wall [m]. |
| [`lateral_deficit()`](rl_policy_perception.md#geometry.lateral_deficit) | `geometry.py` | `max(0, d_req - DCPA)`: lateral distance still needed; 0 if the pass is already clear. |
| [`FrameHandler._layer_may_brake()`](field_trials_bridge.md#udp_live_p3.FrameHandler._layer_may_brake) | `udp_live_p3.py` | After the goal or the path's end, but never on a pose that is no longer measured. |
| [`layout_distance()`](rl_policy_training.md#field_training.layout_distance) | `field_training.py` | How far a layout is from deployment layout `lay`: the largest leg-end offset or panel mismatch (each deployment panel to the nearest panel). |
| [`layout_feasible()`](rl_policy_world.md#feasibility.layout_feasible) | `feasibility.py` | A route exists and is no longer than the Paper 2 ratio allows. |
| [`layout_scenario()`](field_trials_bridge.md#p3_bridge.layout_scenario) | `p3_bridge.py` | Paper 2's basin layouts L1-L3 (`paper2_set.LAYOUTS`), the field trials' layouts. |
| [`learner_hyperparameters()`](rl_policy_training.md#train_formulation.learner_hyperparameters) | `train_formulation.py` | The settings of the chosen learner. |
| [`learner_of()`](rl_policy_evaluation.md#trained_runs.learner_of) | `trained_runs.py` | From the run's record, else the start of the file name, else `algo`. |
| [`learners()`](rl_policy_constants.md#baseline_config.learners) | `baseline_config.py` | The hyperparameters and network sizes of each learner. |
| [`lidar_line()`](field_trials_link.md#ros2_relay.lidar_line) | `ros2_relay.py` | A LiDAR line in the vessel's format. |
| [`lidar_values()`](field_trials_link.md#ros2_relay.lidar_values) | `ros2_relay.py` | The vessel's LiDAR values: range x 10 truncated; no return (inf, nan) and <= 1.0 m give 0. |
| [`MapPosition.line()`](field_trials_bridge.md#udp_live_p3.MapPosition.line) | `udp_live_p3.py` | The line for the decoder: a pose line rewritten, or empty where it cannot be used. |
| [`live_tests()`](field_bench_tools.md#p3_stop_tests.live_tests) | `p3_stop_tests.py` | Test the live program with a stand-in vessel. |
| [`load()`](vessel_model.md#feb_logs.load) | `feb_logs.py` | Parse `test_<k>.log`. |
| [`load()`](field_trials_link.md#log_replay_view.load) | `log_replay_view.py` | (stamp, line) for every stamped line, in stamp order (vessel logs are not strictly ordered). |
| [`load()`](rl_policy_evaluation.md#setups.load) | `setups.py` | One set-up by name, checked against its record (digest). |
| [`_load()`](rl_policy_evaluation.md#test_set_builder._load) | `test_set_builder.py` | The cached version, or None if there is none or it does not match its definition. |
| [`load_all()`](vessel_model.md#build_dataset.load_all) | `build_dataset.py` | Every run of the chosen sessions. |
| [`load_best()`](vessel_model.md#fit_final.load_best) | `fit_final.py` | Best solution found so far across chunked runs. |
| [`_load_checkpoint()`](rl_policy_training.md#training_options._load_checkpoint) | `training_options.py` | The run's latest checkpoint; its recorded options replace those in `args`. |
| [`ScenarioMixin._load_generated()`](rl_policy_env.md#env_scenarios.ScenarioMixin._load_generated) | `env_scenarios.py` | Install the supplied scenario, or draw one from the current curriculum stage. |
| [`LiveEnv._load_generated()`](field_trials_bridge.md#p3_bridge.LiveEnv._load_generated) | `p3_bridge.py` | Load the map and path, without simulated targets. |
| [`load_model()`](rl_policy_evaluation.md#common.load_model) | `common.py` | A saved policy, loaded with the learner that its run recorded. |
| [`load_models()`](field_trial_analysis.md#open_loop.load_models) | `open_loop.py` | The training model and, if given, the calibrated one. |
| [`load_module()`](field_trial_analysis.md#trial_io.load_module) | `trial_io.py` | Import a file under a unique name (the tiers' `common.py` would clash otherwise). |
| [`load_params()`](field_trial_analysis.md#twin.load_params) | `twin.py` | Read model parameters from a file. |
| [`load_run()`](field_trial_analysis.md#trial_io.load_run) | `trial_io.py` | Read the logs of one run. |
| [`load_run_sheet()`](field_trial_analysis.md#trial_io.load_run_sheet) | `trial_io.py` | Read the run sheet, one dictionary per run. |
| [`ScenarioMixin._load_scenario()`](rl_policy_env.md#env_scenarios.ScenarioMixin._load_scenario) | `env_scenarios.py` | A scene given in full: start, goal, obstacles and targets, with an optional path. |
| [`load_segments()`](vessel_model.md#build_dataset.load_segments) | `build_dataset.py` | Cut one log into continuous runs. |
| [`load_session()`](field_trial_analysis.md#trial_io.load_session) | `trial_io.py` | Every run of a session's run sheet with its logs and ground truth. |
| [`load_test_case()`](field_trials_bridge.md#p3_bridge.load_test_case) | `p3_bridge.py` | A test set v4 scenario and its episode seed, checked against the set's definition. |
| [`load_track()`](field_trial_analysis.md#trial_io.load_track) | `trial_io.py` | Read a measured track (ground truth). |
| [`ASVLidarEnv.local_channel_width()`](rl_policy_env.md#env.ASVLidarEnv.local_channel_width) | `env.py` | Twice the distance from the path to the edge on the side of the deviation. |
| [`log_check()`](field_trial_analysis.md#trial_metrics.log_check) | `trial_metrics.py` | Where the run sheet's outcome and the bridge log disagree ("" when they do not). |
| [`logged_sensor()`](field_trials_bridge.md#p3_bridge.logged_sensor) | `p3_bridge.py` | The sensor frame of a logged decision, with the target's hull and the static squares, if drawn. |
| [`Square.look()`](field_trials_bridge.md#target_hull.Square.look) | `target_hull.py` | The pillars of one scan, without the target. |
| [`TargetHull._look()`](field_trials_bridge.md#target_hull.TargetHull._look) | `target_hull.py` | The pillars of one scan to the tracks, then the choice of the target. |
| [`TargetHull.look()`](field_trials_bridge.md#target_hull.TargetHull.look) | `target_hull.py` | One scan, in the order of time: where the pillars are. |
| [`FrameHandler.look_between()`](field_trials_bridge.md#udp_live_p3.FrameHandler.look_between) | `udp_live_p3.py` | The scans between two decisions, up to this time, to the hull and the squares. |
| [`m_coast()`](field_trials_manoeuvre.md#udp_manoeuvre.m_coast) | `udp_manoeuvre.py` | Run up, then switch the propulsion off. |
| [`m_hold()`](field_trials_manoeuvre.md#udp_manoeuvre.m_hold) | `udp_manoeuvre.py` | Hold one command. |
| [`m_ramp()`](field_trials_manoeuvre.md#udp_manoeuvre.m_ramp) | `udp_manoeuvre.py` | Move the rudder slowly from one side to the other. |
| [`m_sequence()`](field_trials_manoeuvre.md#udp_manoeuvre.m_sequence) | `udp_manoeuvre.py` | Play back a table of commands. |
| [`m_steps()`](field_trials_manoeuvre.md#udp_manoeuvre.m_steps) | `udp_manoeuvre.py` | Step the rudder to one side, back, to the other side and back. |
| [`m_stop()`](field_trials_manoeuvre.md#udp_manoeuvre.m_stop) | `udp_manoeuvre.py` | Stop with full astern propulsion. |
| [`m_turn()`](field_trials_manoeuvre.md#udp_manoeuvre.m_turn) | `udp_manoeuvre.py` | Turning circle: hold a fixed rudder. |
| [`m_zigzag()`](field_trials_manoeuvre.md#udp_manoeuvre.m_zigzag) | `udp_manoeuvre.py` | Zig-zag test: reverse the rudder at a given heading change. |
| [`main()`](vessel_model.md#acceptance.main) | `acceptance.py` | Run the seven acceptance tests. |
| [`main()`](rl_policy_constants.md#baseline_config.main) | `baseline_config.py` | Command line: write the configuration, check the code against it, or verify finished runs. |
| [`main()`](field_trial_analysis.md#coverage.main) | `coverage.py` | Check whether the identified vessel lies inside the range of vessels seen in training. |
| [`main()`](vessel_model.md#fit_final.main) | `fit_final.py` | Collect the fits and the bootstrap into the final parameters. |
| [`main()`](vessel_model.md#fit_model.main) | `fit_model.py` | Fit the model once to the first day of logs. |
| [`main()`](vessel_model.md#july_full_command.main) | `july_full_command.py` | Measure the yaw rate the vessel reached under full rudder commands in the July logs. |
| [`main()`](vessel_model.md#make_model.main) | `make_model.py` | Write `ship_model_v3.py` from the final parameters. |
| [`main()`](field_trial_analysis.md#make_tables.main) | `make_tables.py` | Write the tables F1 to F5 and the verdicts of the field claims. |
| [`main()`](field_trial_analysis.md#open_loop.main) | `open_loop.py` | Play the logged commands through the vessel models, and write the prediction errors. |
| [`main()`](field_bench_tools.md#p3_parity_replay.main) | `p3_parity_replay.py` | Compare the simulator and the bridge on the chosen episodes, and write the result. |
| [`main()`](field_bench_tools.md#p3_shadow_replay.main) | `p3_shadow_replay.py` | Play the July logs through the bridge (parts A and B), and write the checks. |
| [`main()`](field_bench_tools.md#p3_timing.main) | `p3_timing.py` | Time the bridge on episodes from the test set, and write the percentiles. |
| [`main()`](field_trials_link.md#ros2_relay.main) | `ros2_relay.py` | Relay the ROS 2 topics, or turn a recorded bag into a log. |
| [`main()`](field_bench_tools.md#ros2_relay_check.main) | `ros2_relay_check.py` | Compare the relay's log with the vessel's own log, and write the result. |
| [`main()`](field_trial_analysis.md#selftest.main) | `selftest.py` | Test the whole analysis on a made-up session. |
| [`main()`](field_trial_analysis.md#synthetic.main) | `synthetic.py` | Write a made-up session from simulated episodes, to test the analysis on. |
| [`main()`](rl_policy_evaluation.md#test_asv.main) | `test_asv.py` | Show the chosen episodes, or record them as a video. |
| [`main()`](rl_policy_evaluation.md#test_set.main) | `test_set.py` | Evaluate a policy on the test set, or build the set. |
| [`main()`](rl_policy_training.md#train_asv.main) | `train_asv.py` | Start or continue one training run with the settings of the paper. |
| [`main()`](rl_policy_training.md#train_formulation.main) | `train_formulation.py` | Set up the workers, the learner and the callbacks, then train. |
| [`main()`](field_trial_analysis.md#twin.main) | `twin.py` | Simulate every run of a session again, and write the comparison. |
| [`main()`](field_trials_manoeuvre.md#udp_manoeuvre.main) | `udp_manoeuvre.py` | Send one manoeuvre and record it. |
| [`main()`](field_trials_link.md#udp_raw_logger.main) | `udp_raw_logger.py` | Record the vessel's telemetry, or check a saved log. |
| [`main()`](vessel_model.md#validate.main) | `validate.py` | Run the validation tests, with the second day of logs held out. |
| [`make_batch()`](vessel_model.md#simulate.make_batch) | `simulate.py` | Put the runs on one common time grid. |
| [`make_callbacks()`](rl_policy_training.md#train_formulation.make_callbacks) | `train_formulation.py` | Curriculum, checkpoints, replay buffer and evaluation. |
| [`make_controller()`](rl_policy_evaluation.md#common.make_controller) | `common.py` | A new classical controller, or None if `policy` does not name one. |
| [`make_env()`](rl_policy_training.md#training_support.make_env) | `training_support.py` | The function that builds one worker's environment, in the worker's own process. |
| [`make_latch()`](field_trials_bridge.md#udp_live_p3.make_latch) | `udp_live_p3.py` | The operator's stop latch with the options of the command line. |
| [`make_objective()`](vessel_model.md#refit_feb.make_objective) | `refit_feb.py` | The objective of the joint fit, as one function. |
| [`make_policy()`](rl_policy_evaluation.md#common.make_policy) | `common.py` | A function from the observation to the action: a trained model, a controller or a script. |
| [`make_track()`](field_trial_analysis.md#trial_io.make_track) | `trial_io.py` | A track from samples in any order. |
| [`make_training_env()`](rl_policy_training.md#train_formulation.make_training_env) | `train_formulation.py` | The parallel environments, monitored and with the reward normalised. |
| [`_manifest_digest()`](rl_policy_evaluation.md#test_set_builder._manifest_digest) | `test_set_builder.py` | One hash over the scenarios of the whole set. |
| [`class MapPosition`](field_trials_bridge.md#udp_live_p3.MapPosition) | `udp_live_p3.py` | --pose-source map: x and y from /map_odom, the heading from /odometry/filtered (2026-12-27). |
| [`Track.mark_missed()`](rl_policy_perception.md#tracking.Track.mark_missed) | `tracking.py` | Count a scan in which the object was not detected. |
| [`markdown()`](field_trial_analysis.md#make_tables.markdown) | `make_tables.py` | A table as Markdown text. |
| [`match_text()`](field_bench_tools.md#ros2_relay_check.match_text) | `ros2_relay_check.py` | Vessel lines in the relay's span with an identical relay line within the window. |
| [`Track._matrices()`](rl_policy_perception.md#tracking.Track._matrices) | `tracking.py` | Transition matrix and process noise of the constant-velocity model. |
| [`measure()`](field_trials_manoeuvre.md#calibration_report.measure) | `calibration_report.py` | The quantities a manoeuvre is made for, such as turn rate and stopping distance. |
| [`Tracker._measure()`](rl_policy_perception.md#tracking.Tracker._measure) | `tracking.py` | Position given to the Kalman filter for a matched detection. |
| [`measure_stops()`](vessel_model.md#feb_analysis.measure_stops) | `feb_analysis.py` | Receiver sample S1 < 1300 after one >= 1490, at U > 0.6 m/s. |
| [`measure_turns()`](vessel_model.md#feb_analysis.measure_turns) | `feb_analysis.py` | Segments with S2 held at an end point; first 2 s dropped. |
| [`measured_drift_iqr()`](vessel_model.md#simulate.measured_drift_iqr) | `simulate.py` | The same range of the measured drift angle [deg]. |
| [`ASVLidarEnv._measured_ego()`](rl_policy_env.md#env.ASVLidarEnv._measured_ego) | `env.py` | The last motion estimate received (surge, sway, yaw rate deg/s). |
| [`measured_turn_rate_p90()`](vessel_model.md#simulate.measured_turn_rate_p90) | `simulate.py` | The same percentile of the measured yaw rate [deg/s]. |
| [`Runner.message()`](field_trials_manoeuvre.md#udp_manoeuvre.Runner.message) | `udp_manoeuvre.py` | The `$CMD` text for a command. |
| [`metrics()`](vessel_model.md#refit_v4.metrics) | `refit_v4.py` | All error measures of one parameter set over the runs. |
| [`min_obstacle_clearance()`](rl_policy_evaluation.md#metrics.min_obstacle_clearance) | `metrics.py` | Smallest hull-to-obstacle surface distance, or NaN when there are none. |
| [`missed_cycles()`](field_trials_bridge.md#p3_bridge.missed_cycles) | `p3_bridge.py` | Number of decision intervals skipped between two frames. |
| [`_mlp()`](rl_policy_perception.md#features_extractor._mlp) | `features_extractor.py` | Build a multilayer perceptron with ReLU after every layer. |
| [`model_errors()`](vessel_model.md#validate.model_errors) | `validate.py` | Errors of the previous model and of this one, at one window. |
| [`model_stop()`](vessel_model.md#feb_analysis.model_stop) | `feb_analysis.py` | The same manoeuvre on the model: settled at the measured speed (in a full-helm turn if the measured stop began in one), then rudder centred and a reverse force F (after `onset` s). |
| [`motion_evidence()`](rl_policy_perception.md#tracking.motion_evidence) | `tracking.py` | Count the points that appeared and vacated between two observations of a track. |
| [`class MotionEvidence`](rl_policy_perception.md#tracking.MotionEvidence) | `tracking.py` | Points of a track that appeared or vacated over the window. |
| [`Track.moves_along()`](field_trials_bridge.md#target_hull.Track.moves_along) | `target_hull.py` | It goes on in the direction `ahead`, about as fast as the case says, and in more than one step, which a jump of the pose would show too. |
| [`multistart()`](vessel_model.md#fit_final.multistart) | `fit_final.py` | The best of several fits from different starting points. |
| [`naive_heading()`](vessel_model.md#validate.naive_heading) | `validate.py` | Predicted heading (deg) under a naive rule with the same window resets. |
| [`naive_rms()`](vessel_model.md#refit_v4.naive_rms) | `refit_v4.py` | RMS heading error of a naive rule [deg]. |
| [`naive_rms()`](vessel_model.md#validate.naive_rms) | `validate.py` | RMS heading error of a naive rule [deg]. |
| [`namespaces_are_disjoint()`](rl_policy_world.md#scenario.namespaces_are_disjoint) | `scenario.py` | True when no two seed ranges share a seed. |
| [`_native_profile()`](field_trials_bridge.md#p3_bridge._native_profile) | `p3_bridge.py` | The function that computes a stopping profile, behind the table. |
| [`nav_polygon()`](rl_policy_world.md#corridor.nav_polygon) | `corridor.py` | Navigable polygon of basin mode: the basin shrunk by `inset`. |
| [`_near_deployment_layout()`](rl_policy_training.md#field_training._near_deployment_layout) | `field_training.py` | Is the layout almost the same as a published one? |
| [`nearest_decision()`](field_trial_analysis.md#trial_io.nearest_decision) | `trial_io.py` | Index of the last decision at or before each time (the state the vessel acted on). |
| [`ASVLidarEnv._nearest_obstacle_clearance()`](rl_policy_env.md#env.ASVLidarEnv._nearest_obstacle_clearance) | `env.py` | Smallest distance to a static obstacle within the sector the policy observes. |
| [`new_model()`](rl_policy_training.md#train_formulation.new_model) | `train_formulation.py` | Create an untrained model, or load `--init-model` (PPO only). |
| [`next_run_id()`](field_trials_bridge.md#udp_live_p3.next_run_id) | `udp_live_p3.py` | Name a run after its case and the next number in the output folder. |
| [`nominal_check()`](rl_policy_evaluation.md#paper2_set.nominal_check) | `paper2_set.py` | The target's nominal run (own ship holding the leg at cruise): closest approach of its hull to a panel, how far its heading turns, when it stops at the wall (None if it never does), and the nominal CPA time. |
| [`nominal_encounter()`](rl_policy_world.md#nominal.nominal_encounter) | `nominal.py` | Both tracks with the own ship on its path at `U_NOM`; call after `env.reset(...)`. |
| [`ObstacleSampler.normal()`](rl_policy_world.md#obstacles.ObstacleSampler.normal) | `obstacles.py` | Independent near-path obstacles, rejecting overlaps. |
| [`normalised_indices()`](rl_policy_env.md#env_info.normalised_indices) | `env_info.py` | The values of an observation branch that are scaled quantities and so can clip. |
| [`not_decodable()`](field_trials_bridge.md#udp_live_p3.not_decodable) | `udp_live_p3.py` | Why a line the decoder would read as a LiDAR scan must not reach it, or None. |
| [`TelemetryView.note()`](field_trials_link.md#telemetry_view.TelemetryView.note) | `telemetry_view.py` | Show a console message in the window. |
| [`_note()`](rl_policy_training.md#train_asv._note) | `train_asv.py` | Print a line and add it to `results/train_seed.log`. |
| [`FrameHandler.note_event()`](field_trials_bridge.md#udp_live_p3.FrameHandler.note_event) | `udp_live_p3.py` | A key press that changed the run: in `decisions.jsonl` and in `telemetry.log`. |
| [`FrameHandler.note_line()`](field_trials_bridge.md#udp_live_p3.FrameHandler.note_line) | `udp_live_p3.py` | Log a received line as received. |
| [`note_relay()`](field_trials_bridge.md#udp_live_p3.note_relay) | `udp_live_p3.py` | The relay's own description: logged with the run, and checked against --pose-source. |
| [`objective()`](vessel_model.md#simulate.objective) | `simulate.py` | The windowed prediction error of one parameter set. |
| [`objective_multi()`](vessel_model.md#simulate.objective_multi) | `simulate.py` | Prediction error pooled over horizons, plus a turn-rate distribution term. |
| [`objective_pop()`](vessel_model.md#simulate.objective_pop) | `simulate.py` | Prediction error for each candidate; `window=None` means free run. |
| [`obs_equal()`](field_trials_bridge.md#p3_bridge.obs_equal) | `p3_bridge.py` | Are two observations exactly equal? |
| [`InfoMixin._obs_health_rows()`](rl_policy_env.md#env_info.InfoMixin._obs_health_rows) | `env_info.py` | Per observation branch: range, share of steps at a limit, and the worst value. |
| [`obs_record()`](field_trials_bridge.md#p3_bridge.obs_record) | `p3_bridge.py` | An observation as plain lists. |
| [`ASVLidarEnv._observe()`](rl_policy_env.md#env.ASVLidarEnv._observe) | `env.py` | Build the observation of this step and keep it. |
| [`LiveEnv.observe()`](field_trials_bridge.md#p3_bridge.LiveEnv.observe) | `p3_bridge.py` | Perceive the next frame; `executed_action` is the command issued since the last one. |
| [`SafetyFilterV4.observe_issued_command()`](safety_layer.md#safety_v4.SafetyFilterV4.observe_issued_command) | `safety_v4.py` | Advance the prior after the bridge resolves limiting and stop/astern. |
| [`obstacle_room()`](rl_policy_perception.md#geometry.obstacle_room) | `geometry.py` | Distance to static obstacles on each side, `(starboard, port)` [m]; inf where clear. |
| [`ScenarioMixin._obstacles_clear_of_encounter()`](rl_policy_env.md#env_scenarios.ScenarioMixin._obstacles_clear_of_encounter) | `env_scenarios.py` | A feasible layout without the panels near the closest point of approach or within 2 m of the target's start. |
| [`offline_from_log()`](field_bench_tools.md#p3_shadow_replay.offline_from_log) | `p3_shadow_replay.py` | A fresh shadow layer fed only `decisions.jsonl` must reproduce `shadow.jsonl`. |
| [`FormulationEvalCallback._on_step()`](rl_policy_training.md#validation.FormulationEvalCallback._on_step) | `validation.py` | Evaluate when the next evaluation is due. |
| [`FormulationEvalCallback._on_training_end()`](rl_policy_training.md#validation.FormulationEvalCallback._on_training_end) | `validation.py` | Evaluate the final model. |
| [`one_hot()`](rl_policy_perception.md#encounter.one_hot) | `encounter.py` | Five-element one-hot in the frozen `cfg.ENCOUNTER_CLASSES` order. |
| [`ObstacleSampler.one_near_path()`](rl_policy_world.md#obstacles.ObstacleSampler.one_near_path) | `obstacles.py` | One obstacle on or slightly beside the reference path. |
| [`ObstacleSampler.one_offpath()`](rl_policy_world.md#obstacles.ObstacleSampler.one_offpath) | `obstacles.py` | One distractor obstacle, far enough off the path to be ignorable. |
| [`ObstacleSampler._one_target_side()`](rl_policy_world.md#obstacles.ObstacleSampler._one_target_side) | `obstacles.py` | Single slightly off-centre obstacle, so the clearer side is a choice. |
| [`TelemetryView.open()`](field_trials_link.md#telemetry_view.TelemetryView.open) | `telemetry_view.py` | Open the window. |
| [`Runner.open_files()`](field_trials_manoeuvre.md#udp_manoeuvre.Runner.open_files) | `udp_manoeuvre.py` | Open the log files of the run. |
| [`open_view()`](field_trials_link.md#telemetry_view.open_view) | `telemetry_view.py` | A SafeView, or None with the reason printed once. |
| [`options_given()`](field_trials_bridge.md#field_common.options_given) | `field_common.py` | The names of the options that stand in the command. |
| [`_oracle_init()`](rl_policy_evaluation.md#test_set_builder._oracle_init) | `test_set_builder.py` | Prepare one process of the oracle pool. |
| [`_oracle_job()`](rl_policy_evaluation.md#test_set_builder._oracle_job) | `test_set_builder.py` | Judge one candidate with the oracle. |
| [`overspeed_gate()`](rl_policy_reward.md#terms.overspeed_gate) | `terms.py` | 1 up to `u_ref * (1 + tol)`, then falling linearly to 0 over `u_ref * span`. |
| [`own_hull()`](field_trial_analysis.md#trial_metrics.own_hull) | `trial_metrics.py` | `ASVLidarEnv.hull_polygon`: the rectangle the simulator's metrics and contacts use. |
| [`own_start_s()`](rl_policy_world.md#scenario.own_start_s) | `scenario.py` | Distance along the corridor at which the own ship starts [m]. |
| [`ScenarioMixin.own_state()`](rl_policy_env.md#env_scenarios.ScenarioMixin.own_state) | `env_scenarios.py` | (x, y, heading deg, yaw rate deg/s, surge, sway, rudder angle rad). |
| [`own_track()`](field_trial_analysis.md#trial_io.own_track) | `trial_io.py` | The own ship's track: its ground truth if given, else the registered pose of the log. |
| [`ASVLidarEnv._own_velocity()`](rl_policy_env.md#env.ASVLidarEnv._own_velocity) | `env.py` | The own velocity in the world frame. |
| [`panel_banner()`](field_trials_bridge.md#udp_live_p3.panel_banner) | `udp_live_p3.py` | The banner to show: an automatic stop first (the operator has to act on it), then the latch. |
| [`panel_polygons()`](rl_policy_evaluation.md#paper2_set.panel_polygons) | `paper2_set.py` | The three panels of a published layout as squares. |
| [`InfoMixin._panel_view()`](rl_policy_env.md#env_info.InfoMixin._panel_view) | `env_info.py` | Everything the left panel of `render.py` shows, one entry per block. |
| [`parse_args()`](rl_policy_evaluation.md#command_line.parse_args) | `command_line.py` | `parser.parse_args(argv)` that also refuses a default outside its option's choices, which argparse lets through: a misspelt name in CONFIG stops the script with a message. |
| [`parse_args()`](rl_policy_evaluation.md#test_asv.parse_args) | `test_asv.py` | The command-line options, with the names of CONFIG as their defaults. |
| [`parse_args()`](rl_policy_training.md#train_asv.parse_args) | `train_asv.py` | The command-line options, checked by `argparse`. |
| [`parse_args()`](rl_policy_training.md#training_options.parse_args) | `training_options.py` | The command-line options, checked by `argparse`. |
| [`_parse_int_list_csv()`](field_trials_link.md#log_parser._parse_int_list_csv) | `log_parser.py` | The values of a LiDAR line as an array. |
| [`_parse_kv()`](vessel_model.md#build_dataset._parse_kv) | `build_dataset.py` | A `#CONFIG` or `#ACTION` line as a dictionary. |
| [`ScanFrame.passes_through()`](rl_policy_perception.md#tracking.ScanFrame.passes_through) | `tracking.py` | True where the rays of this scan went at least `tol` beyond each point. |
| [`past_path_end()`](field_trials_bridge.md#udp_live_p3.past_path_end) | `udp_live_p3.py` | The vessel is beyond the end of the path, at any cross-track distance. |
| [`path_course()`](field_trial_analysis.md#trial_metrics.path_course) | `trial_metrics.py` | Compass course of the path segment nearest a position (A19's classification heading). |
| [`ContextManager._path_heading()`](rl_policy_perception.md#context.ContextManager._path_heading) | `context.py` | Course of the path at the own ship [deg]; the own heading where there is no path. |
| [`path_heading()`](field_trials_bridge.md#udp_live_p3.path_heading) | `udp_live_p3.py` | The path's heading at the own ship's start, deg clockwise from +y (the bridge's convention). |
| [`path_start()`](field_trials_bridge.md#udp_live_p3.path_start) | `udp_live_p3.py` | Where `ASVLidarEnv._load_generated` starts the path (the own ship's start). |
| [`per_run_table()`](field_trial_analysis.md#open_loop.per_run_table) | `open_loop.py` | Per-run errors at one horizon (F3's open-loop column). |
| [`ASVLidarEnv._perceive()`](rl_policy_env.md#env.ASVLidarEnv._perceive) | `env.py` | Scan, estimate the pose, gate the scan with the map, pool it and update the tracks. |
| [`LiveEnv._perceive()`](field_trials_bridge.md#p3_bridge.LiveEnv._perceive) | `p3_bridge.py` | Put the frame's pose and motion in place, then run the simulator's perception. |
| [`percentile_row()`](field_bench_tools.md#p3_timing.percentile_row) | `p3_timing.py` | Median, high percentiles and maximum of run times [ms]. |
| [`percentiles()`](field_bench_tools.md#p3_shadow_replay.percentiles) | `p3_shadow_replay.py` | Median, high percentiles and maximum of run times [ms]. |
| [`class Perception`](safety_layer.md#common.Perception) | `common.py` | Builds one `Snapshot` per decision from onboard-available state only. |
| [`perception()`](field_trial_analysis.md#trial_metrics.perception) | `trial_metrics.py` | How well the target was detected and tracked. |
| [`InfoMixin._perception_block()`](rl_policy_env.md#env_info.InfoMixin._perception_block) | `env_info.py` | The perceived target beside the true one, with its track. |
| [`perception_record()`](field_trials_bridge.md#p3_bridge.perception_record) | `p3_bridge.py` | The tracker's tracks and the encounter contexts of this decision (truth fields are empty in the field and left out). |
| [`TargetHull.pillars()`](field_trials_bridge.md#target_hull.TargetHull.pillars) | `target_hull.py` | The middle of every group of returns that could be a pillar of this side; `points` in the scan's order. |
| [`pin_to_cpus()`](rl_policy_training.md#training_process.pin_to_cpus) | `training_process.py` | When `training` (the `train_formulation` module) starts its workers, pin them to `worker_cpus`, and this process to `learner_cpus` at AboveNormal priority. |
| [`ScenarioGenerator._place_null()`](rl_policy_world.md#scenario.ScenarioGenerator._place_null) | `scenario.py` | Place a null target: at range, on a nearly parallel course, without a close approach. |
| [`_plain()`](rl_policy_constants.md#baseline_config._plain) | `baseline_config.py` | JSON-normalised copy, so tuples, numpy scalars and lists compare equal. |
| [`plan()`](rl_policy_training.md#train_asv.plan) | `train_asv.py` | The run a request asks for; stops on an inconsistent request. |
| [`plan_for()`](safety_layer.md#safety_v3.plan_for) | `safety_v3.py` | (D, 2) controls: the candidate for the commit, the escape for its turn, then the escape's propulsion with the rudder centred. |
| [`_plan_new()`](rl_policy_training.md#train_asv._plan_new) | `train_asv.py` | Complete the plan of a new run: its budget and the matching options. |
| [`_plan_resume()`](rl_policy_training.md#train_asv._plan_resume) | `train_asv.py` | Complete the plan of a continued run: checkpoint, budget and replay buffer. |
| [`platform_record()`](rl_policy_training.md#training_support.platform_record) | `training_support.py` | Software versions, machine and source commit, for the run's `config.json`. |
| [`point_clearance()`](safety_layer.md#common.point_clearance) | `common.py` | Distance from the inflated own-hull rectangle to the nearest scan point. |
| [`point_in_polygon()`](rl_policy_vessel_sensors.md#boundary_raycast.point_in_polygon) | `boundary_raycast.py` | Scalar convenience wrapper over `points_in_polygon`. |
| [`_point_segment_distances()`](rl_policy_evaluation.md#metrics._point_segment_distances) | `metrics.py` | Distances from each point to each segment. points (n,2), segs (m,2). |
| [`points_boundary_distance()`](rl_policy_vessel_sensors.md#boundary_raycast.points_boundary_distance) | `boundary_raycast.py` | Shortest distance from each point to the polygon. |
| [`points_in_polygon()`](rl_policy_vessel_sensors.md#boundary_raycast.points_in_polygon) | `boundary_raycast.py` | Ray-crossing test for many points at once. |
| [`class Policy`](field_trials_bridge.md#p3_bridge.Policy) | `p3_bridge.py` | The deployed checkpoint, refused unless it is the one Paper 3 reports. |
| [`policy_kwargs()`](rl_policy_perception.md#features_extractor.policy_kwargs) | `features_extractor.py` | Ready-made `policy_kwargs` for SB3. |
| [`polish()`](vessel_model.md#fit_model.polish) | `fit_model.py` | Shrinking-bounds random search around the incumbent. |
| [`UdpLink.poll()`](field_trials_link.md#ros2_relay.UdpLink.poll) | `ros2_relay.py` | Handshakes and commands from the tools; the periodic "hey". |
| [`Corridor.polygon()`](rl_policy_world.md#corridor.Corridor.polygon) | `corridor.py` | The navigable polygon: left edge forward, right edge back. |
| [`polygon_distance()`](rl_policy_evaluation.md#metrics.polygon_distance) | `metrics.py` | Exact minimum distance between two convex polygons; 0.0 if they overlap. |
| [`_polygon_edges()`](rl_policy_vessel_sensors.md#asv_lidar._polygon_edges) | `asv_lidar.py` | Yield every (start, end) segment of the given polygons. |
| [`polygon_gap()`](rl_policy_env.md#polygon_geometry.polygon_gap) | `polygon_geometry.py` | Closest distance between two polygons, and the closest point on `polygon_b`. |
| [`polygons_overlap()`](rl_policy_env.md#polygon_geometry.polygons_overlap) | `polygon_geometry.py` | Do two convex polygons overlap? (separating-axis test) |
| [`polygons_overlap()`](rl_policy_world.md#polygon_geometry.polygons_overlap) | `polygon_geometry.py` | Do two convex polygons overlap? (separating-axis test) |
| [`Lidar._pool()`](rl_policy_vessel_sensors.md#asv_lidar.Lidar._pool) | `asv_lidar.py` | Pool the present ranges into sectors. |
| [`pool_to_sectors()`](rl_policy_vessel_sensors.md#lidar_pooling.pool_to_sectors) | `lidar_pooling.py` | Pool a full scan into (sector ranges, sector closeness); the aft 90 deg are left out. |
| [`pose_line()`](field_trials_link.md#ros2_relay.pose_line) | `ros2_relay.py` | A pose line from the map-frame position (m) and yaw (deg, counter-clockwise). |
| [`pose_window()`](field_bench_tools.md#ego_estimate_check.pose_window) | `ego_estimate_check.py` | Newest pose at or before T against the one whose age is nearest `window` (EgoWindow). |
| [`class PoseNoise`](rl_policy_vessel_sensors.md#boundary_raycast.PoseNoise) | `boundary_raycast.py` | Localisation error of the boundary scan: jitter per step and an optional slow drift. |
| [`class PoseSync`](field_trials_bridge.md#p3_link.PoseSync) | `p3_link.py` | Pair each LiDAR frame with its own pose line before the policy sees it. |
| [`class PoseTrack`](field_trials_manoeuvre.md#udp_manoeuvre.PoseTrack) | `udp_manoeuvre.py` | Heading change (unwrapped) and speed over a window, from the vessel's pose lines and stamps. |
| [`class PoseTransform`](field_trials_bridge.md#p3_bridge.PoseTransform) | `p3_bridge.py` | Localisation frame -> map frame: rotate clockwise by `rotation_deg` about the origin, then translate by (dx, dy). |
| [`Track.predict()`](rl_policy_perception.md#tracking.Track.predict) | `tracking.py` | Move the state forward by one time step. |
| [`_print_next_steps()`](rl_policy_training.md#train_asv._print_next_steps) | `train_asv.py` | Print the commands that evaluate the finished run. |
| [`prior_penalty()`](vessel_model.md#simulate.prior_penalty) | `simulate.py` | Penalty for unphysical steady-turn behaviour. |
| [`ReferencePath.project()`](rl_policy_world.md#path.ReferencePath.project) | `path.py` | Locate the vessel on the path and compute the tracking errors. |
| [`project()`](field_trial_analysis.md#trial_metrics.project) | `trial_metrics.py` | Arc length of the nearest path point for each position, and the path length. |
| [`ASVLidarEnv._propulsion_override()`](rl_policy_env.md#env.ASVLidarEnv._propulsion_override) | `env.py` | Propulsion set by the emergency stop or by the safety filter's brake, else None. |
| [`quantities()`](field_trial_analysis.md#coverage.quantities) | `coverage.py` | Manoeuvring quantities for each parameter vector (rows of `theta`). |
| [`queue_tests()`](field_bench_tools.md#p3_stop_tests.queue_tests) | `p3_stop_tests.py` | Test the message about the decisions the shadow layer has left at the end of a run. |
| [`r8_parts()`](rl_policy_reward.md#terms.r8_parts) | `terms.py` | `v_r8` with its intermediate values, for the panel. |
| [`r_bnd()`](rl_policy_reward.md#terms.r_bnd) | `terms.py` | Distance to the channel boundary, [-1, 0]: `-max(0, 1 - d_b / d_safe)^2`. |
| [`r_dom()`](rl_policy_reward.md#terms.r_dom) | `terms.py` | Intrusion of a true target into the ship domain, [-1, 0]. |
| [`r_exist()`](rl_policy_reward.md#terms.r_exist) | `terms.py` | Time cost, always -1; its weight is zero while holding astern in a narrow channel. |
| [`r_obs()`](rl_policy_reward.md#terms.r_obs) | `terms.py` | Distance to static obstacles, [-1, 0]; zero beyond `d_cut`. |
| [`r_pf()`](rl_policy_reward.md#terms.r_pf) | `terms.py` | Path-following term, from -1 (far from the path, off course or slow) to 0. |
| [`r_prog()`](rl_policy_reward.md#terms.r_prog) | `terms.py` | Progress along the path, [-1, 1]: `clip(N_ref (s_t - s_{t-1}) / L_path, -1, 1)`. |
| [`r_smooth()`](rl_policy_reward.md#terms.r_smooth) | `terms.py` | Smoothness term, from -1 (large change of the action) to 0. |
| [`class RateGate`](field_trials_link.md#ros2_relay.RateGate) | `ros2_relay.py` | Passes one message per 1/hz s on average, by the messages' own stamps (0: every message), never two closer than 0.85/hz: at 2 Hz from scans 0.098 s apart, intervals of 0.49 or 0.59 s (the bridge skips a LiDAR line less than 0.4 s after the last decision's). |
| [`BluefinStreamDecoder.raw_format()`](field_trials_link.md#log_parser.BluefinStreamDecoder.raw_format) | `log_parser.py` | A decoder for the vessel's raw log (and a stream in its format): November 2026 pose layout, speeds over 0.5 s. |
| [`_ray_to_rectangle()`](rl_policy_world.md#corridor._ray_to_rectangle) | `corridor.py` | Distance from each point along `direction` to the rectangle's boundary. |
| [`raycast_polygon()`](rl_policy_vessel_sensors.md#boundary_raycast.raycast_polygon) | `boundary_raycast.py` | Distance from `origin` along a compass bearing to the polygon, or `max_range`. |
| [`ASVLidarEnv._reached_goal()`](rl_policy_env.md#env.ASVLidarEnv._reached_goal) | `env.py` | Within `GOAL_RADIUS` of the goal, or at the end of the path and close to it. |
| [`reached_goal()`](field_trial_analysis.md#trial_metrics.reached_goal) | `trial_metrics.py` | `ASVLidarEnv._reached_goal` at each position. |
| [`Target._react()`](rl_policy_world.md#targets.Target._react) | `targets.py` | Behaviours other than constant velocity. |
| [`Target._react_vo()`](rl_policy_world.md#targets.Target._react_vo) | `targets.py` | T-RE: the COLREGs-VO rule, applied from the target's side. |
| [`read()`](field_bench_tools.md#position_check.read) | `position_check.py` | (config, time of SPACE, {topic: rows of t, x, y, heading}, [(t, ranges)]) of a run's telemetry.log. |
| [`read_config()`](field_trials_bridge.md#udp_live_p3.read_config) | `udp_live_p3.py` | Read CONFIG and check every value. |
| [`read_jsonl()`](field_bench_tools.md#p3_shadow_replay.read_jsonl) | `p3_shadow_replay.py` | Read a file with one JSON object per line. |
| [`read_log()`](field_trials_manoeuvre.md#calibration_report.read_log) | `calibration_report.py` | Read one manoeuvre log. |
| [`read_params()`](field_trial_analysis.md#coverage.read_params) | `coverage.py` | One parameter set (`{"params": {...}}` or a plain dict) or a list of them. |
| [`BluefinStreamDecoder._real_time()`](field_trials_link.md#log_parser.BluefinStreamDecoder._real_time) | `log_parser.py` | Convert timestamp to seconds since start of the run |
| [`Runner.receive()`](field_trials_manoeuvre.md#udp_manoeuvre.Runner.receive) | `udp_manoeuvre.py` | Wait for one message from the vessel and log it. |
| [`FormulationEvalCallback._record()`](rl_policy_training.md#validation.FormulationEvalCallback._record) | `validation.py` | Write the summary and the episodes to the run folder. |
| [`InfoMixin._record_obs_health()`](rl_policy_env.md#env_info.InfoMixin._record_obs_health) | `env_info.py` | Count, per branch and per value, the steps spent at the scaling limits. |
| [`recorded_args()`](field_bench_tools.md#p3_shadow_replay.recorded_args) | `p3_shadow_replay.py` | The options of the bridge run that wrote this telemetry.log. |
| [`recorded_trace()`](field_bench_tools.md#p3_parity_replay.recorded_trace) | `p3_parity_replay.py` | The recorded simulation of a case, or None. |
| [`_rect_point_clearance()`](safety_layer.md#safety_v21._rect_point_clearance) | `safety_v21.py` | Distance from a rectangle of any size to the nearest scan point. |
| [`rectangle()`](rl_policy_vessel_sensors.md#boundary_raycast.rectangle) | `boundary_raycast.py` | The Paper 2 basin outline, as a boundary polygon. |
| [`rectangle()`](rl_policy_world.md#corridor.rectangle) | `corridor.py` | A straight corridor of constant width. |
| [`reference()`](field_bench_tools.md#ego_estimate_check.reference) | `ego_estimate_check.py` | Centred differences of full-precision poses over +-half s (linear interpolation). |
| [`Corridor.reference_path_points()`](rl_policy_world.md#corridor.Corridor.reference_path_points) | `corridor.py` | The reference path: the centreline offset towards starboard (Rule 9(a)). |
| [`class RejectionLog`](rl_policy_world.md#scenario.RejectionLog) | `scenario.py` | Rejected draws by (class, width group, reason). |
| [`SafetyFilterV3._rejoin()`](safety_layer.md#safety_v3.SafetyFilterV3._rejoin) | `safety_v3.py` | The command that steers back to the path at cruise. |
| [`relative_bearing_deg()`](rl_policy_perception.md#cpa_cri.relative_bearing_deg) | `cpa_cri.py` | Bearing of the target relative to the own heading, in [0, 360); 90 is to starboard. |
| [`relay_link()`](field_trials_bridge.md#field_common.relay_link) | `field_common.py` | Point a tool at a relay on this computer, unless the command names a server. |
| [`renamed()`](field_trials_bridge.md#pool_walls.renamed) | `pool_walls.py` | The same walls, named from a direction that many quarter turns anticlockwise. |
| [`ASVLidarEnv.render()`](rl_policy_env.md#env.ASVLidarEnv.render) | `env.py` | Draw the present state in the window. |
| [`Runner.render()`](field_trials_manoeuvre.md#udp_manoeuvre.Runner.render) | `udp_manoeuvre.py` | Redraw the window when a frame is due. |
| [`class _Replacements`](rl_policy_evaluation.md#test_set_builder._Replacements) | `test_set_builder.py` | Draws candidates of the same kind as a replaced episode, each kind from its own seeds. |
| [`replay()`](field_bench_tools.md#p3_parity_replay.replay) | `p3_parity_replay.py` | The bridge on the simulator's sensor stream. |
| [`replay_buffer_path()`](rl_policy_training.md#training_support.replay_buffer_path) | `training_support.py` | File name of the buffer saved with a checkpoint. |
| [`ScenarioMixin._replay_handback()`](rl_policy_env.md#env_scenarios.ScenarioMixin._replay_handback) | `env_scenarios.py` | Replay the steps recorded before the hand-back, with the own ship on its recorded states, so the target and the tracker are where they were. |
| [`replay_inproc()`](field_bench_tools.md#p3_shadow_replay.replay_inproc) | `p3_shadow_replay.py` | Part A: play a July log through the bridge in this process. |
| [`replay_pop()`](vessel_model.md#feb_analysis.replay_pop) | `feb_analysis.py` | `simulate.simulate_pop`, except that every run starts from its measured state (position, heading, surge and yaw rate at t = 0; sway zero). |
| [`replay_udp()`](field_bench_tools.md#p3_shadow_replay.replay_udp) | `p3_shadow_replay.py` | Part B: play a July log through the live program over UDP. |
| [`replay_worker_path()`](field_bench_tools.md#p3_parity_replay.replay_worker_path) | `p3_parity_replay.py` | The shadow worker's code path, fed the bridge's own decision inputs. |
| [`class ReplayBufferCheckpoint`](rl_policy_training.md#training_support.ReplayBufferCheckpoint) | `training_support.py` | Saves the replay buffer with each model checkpoint, keeping only the latest. |
| [`Lidar.repool()`](rl_policy_vessel_sensors.md#asv_lidar.Lidar.repool) | `asv_lidar.py` | Take over the gated ranges and pool them again, so that walls do not reach the policy. |
| [`report()`](vessel_model.md#simulate.report) | `simulate.py` | Heading and position errors of one parameter set, per run and pooled. |
| [`report_v2()`](vessel_model.md#baseline_v2.report_v2) | `baseline_v2.py` | The errors of the previous model, as in `report()`. |
| [`ASVLidarEnv.request_emergency_stop()`](rl_policy_env.md#env.ASVLidarEnv.request_emergency_stop) | `env.py` | Ask for a stop at the next step. |
| [`Lidar.reset()`](rl_policy_vessel_sensors.md#asv_lidar.Lidar.reset) | `asv_lidar.py` | Clear the scan. |
| [`ShipModel.reset()`](rl_policy_vessel_sensors.md#ship.ShipModel.reset) | `ship.py` | Put the vessel back at rest at the origin. |
| [`residuals()`](vessel_model.md#simulate.residuals) | `simulate.py` | Heading and position errors against the measurement. |
| [`resolve()`](rl_policy_training.md#training_options.resolve) | `training_options.py` | Settle the options of a new or resumed run. |
| [`resolve_command()`](field_trials_bridge.md#p3_bridge.resolve_command) | `p3_bridge.py` | `ASVLidarEnv.step` from the (filtered) action to the issued command, without physics. |
| [`restart_track_ids()`](field_bench_tools.md#p3_parity_replay.restart_track_ids) | `p3_parity_replay.py` | Start the track numbers at 1 again, so that two runs can be compared. |
| [`FormulationEvalCallback._restore()`](rl_policy_training.md#validation.FormulationEvalCallback._restore) | `validation.py` | Keep the evaluations up to the checkpoint; the resumed run repeats the later ones. |
| [`resumed_model()`](rl_policy_training.md#train_formulation.resumed_model) | `train_formulation.py` | The checkpoint's model with its replay buffer, and what happened to the buffer. |
| [`_retry_locked()`](rl_policy_training.md#training_support._retry_locked) | `training_support.py` | Repeat a file operation while OneDrive holds the file. |
| [`class RetryingVecMonitor`](rl_policy_training.md#training_support.RetryingVecMonitor) | `training_support.py` | `VecMonitor` that keeps training when OneDrive briefly locks `monitor.csv`. |
| [`_reusable()`](rl_policy_evaluation.md#test_set._reusable) | `test_set.py` | Results of the same controller on the previous version, for the episodes that did not change. |
| [`ASVLidarEnv._reward()`](rl_policy_env.md#env.ASVLidarEnv._reward) | `env.py` | The reward with every term kept (`reward/`). |
| [`InfoMixin._reward_rows()`](rl_policy_env.md#env_info.InfoMixin._reward_rows) | `env_info.py` | Per reward term: this step's value, weighted value, episode sum and episode range. |
| [`ASVLidarEnv._reward_state()`](rl_policy_env.md#env.ASVLidarEnv._reward_state) | `env.py` | The reward's inputs: true values, except those named `perceived_`. |
| [`class RewardBreakdown`](rl_policy_reward.md#reward.RewardBreakdown) | `reward.py` | One step's reward, decomposed. |
| [`class RewardState`](rl_policy_reward.md#terms.RewardState) | `terms.py` | The own ship and the scene in one step, except what belongs to a single target. |
| [`rk4_step()`](vessel_model.md#dynamics.rk4_step) | `dynamics.py` | Advance the vessel by one time step. |
| [`rms()`](vessel_model.md#simulate.rms) | `simulate.py` | Root mean square over several arrays. |
| [`rollout()`](safety_layer.md#safety_v2.rollout) | `safety_v2.py` | `classical.common.rollout` with reverse braking: columns whose rpm is negative coast on the identified dynamics and lose surge to `ship.braking_thrust`. |
| [`rollout_states()`](safety_layer.md#safety_v20_contingency.rollout_states) | `safety_v20_contingency.py` | `safety_prediction.rollout_seq` returning the full state, with the current state as sample 0. |
| [`_rotate_lidar_by_degrees()`](field_trials_link.md#log_parser._rotate_lidar_by_degrees) | `log_parser.py` | Shift a scan so that another beam comes first. |
| [`route_length()`](rl_policy_world.md#feasibility.route_length) | `feasibility.py` | A* route length in metres (8-connected), or None if there is none. |
| [`EpisodeRecord.row()`](rl_policy_evaluation.md#episode_record.EpisodeRecord.row) | `episode_record.py` | The episode's result as one row of `episodes.csv`. |
| [`_rpm()`](safety_layer.md#safety_v2._rpm) | `safety_v2.py` | Throttle to rpm-units; NaN (the brake marker) to full astern. |
| [`rpm_to_s2()`](field_trials_bridge.md#emergency_stop.rpm_to_s2) | `emergency_stop.py` | The simulator's rpm-units as the vessel's S2 [%]. |
| [`rudder_cmd_from_s2()`](vessel_model.md#feb_logs.rudder_cmd_from_s2) | `feb_logs.py` | S2 to the transmitted `$CMD` rudder percent, assuming receiver end points = +/-100 %. |
| [`rudder_normal_force()`](vessel_model.md#dynamics.rudder_normal_force) | `dynamics.py` | Rudder normal force (N), positive for positive angle of attack. |
| [`class Run`](vessel_model.md#build_dataset.Run) | `build_dataset.py` | One continuous field run. |
| [`class Run`](field_trials_manoeuvre.md#calibration_report.Run) | `calibration_report.py` | One log on a 0.05 s grid: t, x, y (m), psi (rad, unwrapped), u, v (m/s), r (rad/s), rudder (sim %, positive to starboard) and rpm as commanded, ok (no telemetry gap here). |
| [`run()`](field_bench_tools.md#p3_closed_loop.run) | `p3_closed_loop.py` | Steer a simulated vessel through one case, in simulated time. |
| [`run()`](field_bench_tools.md#p3_disturbance_study.run) | `p3_disturbance_study.py` | The same run with one disturbance added. |
| [`run_bag()`](field_trials_link.md#ros2_relay.run_bag) | `ros2_relay.py` | Turn a recorded ROS bag into a text log. |
| [`run_config()`](rl_policy_evaluation.md#trained_runs.run_config) | `trained_runs.py` | The run's `config.json`; empty when there is none. |
| [`run_episode()`](rl_policy_evaluation.md#common.run_episode) | `common.py` | Run one scenario and return its row of `episodes.csv` (with "_traj" if `keep_traj`). |
| [`run_episode()`](rl_policy_evaluation.md#test_asv.run_episode) | `test_asv.py` | Play one episode in the window or to a video. |
| [`run_eval_episode()`](rl_policy_training.md#validation.run_eval_episode) | `validation.py` | One episode, as a row of `eval_episodes.csv`. |
| [`run_header()`](field_trials_bridge.md#p3_bridge.run_header) | `p3_bridge.py` | The first line of a run's log. |
| [`run_label()`](rl_policy_evaluation.md#trained_runs.run_label) | `trained_runs.py` | `sacs1_bl3` for runs/sac_formulation_seed1_bl3/best_model.zip; another checkpoint adds its own name. |
| [`run_live()`](field_bench_tools.md#p3_closed_loop.run_live) | `p3_closed_loop.py` | `udp_live_p3.py` as its own program, steering the simulated vessel in real time. |
| [`run_metrics()`](field_trial_analysis.md#trial_metrics.run_metrics) | `trial_metrics.py` | The measures of one run, as for a simulated episode. |
| [`run_name()`](rl_policy_training.md#training_process.run_name) | `training_process.py` | The run directory a training command line works on; None for another program. |
| [`run_pool()`](rl_policy_evaluation.md#common.run_pool) | `common.py` | Run jobs (scenario, seed, policy, obstacles, extra columns) and return their rows. |
| [`run_record()`](rl_policy_training.md#train_formulation.run_record) | `train_formulation.py` | `config.json`: everything needed to repeat the run. |
| [`run_twins()`](field_trial_analysis.md#twin.run_twins) | `twin.py` | Simulate every run again, with every model and seed. |
| [`class RunnerShadow`](field_bench_tools.md#p3_shadow_replay.RunnerShadow) | `p3_shadow_replay.py` | The worker's code path (`ShadowRunner`, its own environment) in this process. |
| [`running_trainings()`](rl_policy_training.md#training_process.running_trainings) | `training_process.py` | Run directories that other processes are training now. |
| [`runup()`](field_trials_manoeuvre.md#udp_manoeuvre.runup) | `udp_manoeuvre.py` | Run straight at the chosen speed before the measured part. |
| [`s2_to_rpm()`](field_trials_bridge.md#emergency_stop.s2_to_rpm) | `emergency_stop.py` | Propulsion command S2 [%] on the simulator's RPM scale: -100 is -24. |
| [`safety_record()`](field_trials_bridge.md#p3_bridge.safety_record) | `p3_bridge.py` | A decision of the safety layer as plain values. |
| [`class SafetyDecision`](field_trials_bridge.md#p3_bridge.SafetyDecision) | `p3_bridge.py` | One decision of the safety layer. |
| [`class SafetyFilterV16`](safety_layer.md#safety_v16.SafetyFilterV16) | `safety_v16.py` | The layer with obstacle points placed along the measured motion. |
| [`class SafetyFilterV21E`](safety_layer.md#safety_v21.SafetyFilterV21E) | `safety_v21.py` | V21 with the permanent emergency stop; a V21 fallback plan counts as checked (a plan that passes at any level also clears the detector's uninflated-hull contact test). |
| [`class SafetyFilterV21EC`](safety_layer.md#safety_v21.SafetyFilterV21EC) | `safety_v21.py` | V21E whose detector predicts the scored collision (E1). |
| [`class SafetyFilterV8`](safety_layer.md#safety_v8.SafetyFilterV8) | `safety_v8.py` | V7 with the hold-back fallback disabled. |
| [`class SafeView`](field_trials_link.md#telemetry_view.SafeView) | `telemetry_view.py` | Wraps a TelemetryView so that no drawing error can reach the tool: the first error closes the window with one message; feed/tick/note/close are then no-ops. |
| [`same_decisions()`](field_bench_tools.md#p3_shadow_replay.same_decisions) | `p3_shadow_replay.py` | Part A's and part B's decisions and shadow decisions, decision by decision. |
| [`sample()`](rl_policy_world.md#corridor.sample) | `corridor.py` | Sample one corridor. |
| [`sample()`](rl_policy_training.md#field_training.sample) | `field_training.py` | One field scenario. |
| [`ObstacleSampler.sample()`](rl_policy_world.md#obstacles.ObstacleSampler.sample) | `obstacles.py` | Draw a layout of panels from one of five families. |
| [`ScenarioGenerator.sample()`](rl_policy_world.md#scenario.ScenarioGenerator.sample) | `scenario.py` | One scenario, or None if no draw passed the checks. |
| [`sample_basin()`](rl_policy_world.md#corridor.sample_basin) | `corridor.py` | Basin layout: fixed start and goal lines, both x drawn independently. |
| [`ScenarioGenerator._sample_class()`](rl_policy_world.md#scenario.ScenarioGenerator._sample_class) | `scenario.py` | Draw the encounter type with the weights of the stage. |
| [`ScenarioGenerator._sample_corridor()`](rl_policy_world.md#scenario.ScenarioGenerator._sample_corridor) | `scenario.py` | Channel for this episode. |
| [`_sample_ct()`](rl_policy_world.md#scenario._sample_ct) | `scenario.py` | Draw the heading-crossing angle of an encounter type. |
| [`ASVLidarEnv._sample_ego()`](rl_policy_env.md#env.ASVLidarEnv._sample_ego) | `env.py` | A new motion estimate: the true motion with noise. |
| [`LiveEnv._sample_ego()`](field_trials_bridge.md#p3_bridge.LiveEnv._sample_ego) | `p3_bridge.py` | The measured own motion, without added noise. |
| [`sample_from()`](vessel_model.md#refit_v4.sample_from) | `refit_v4.py` | `ship_model_v3.sample_params`, over an arbitrary bootstrap. |
| [`ScenarioGenerator._sample_geometry()`](rl_policy_world.md#scenario.ScenarioGenerator._sample_geometry) | `scenario.py` | Basin or channel for this episode. |
| [`ScenarioMixin._sample_layout()`](rl_policy_env.md#env_scenarios.ScenarioMixin._sample_layout) | `env_scenarios.py` | A simple scene: random channel or basin, panels, and at most one head-on target. |
| [`sample_layout()`](rl_policy_training.md#field_training.sample_layout) | `field_training.py` | One field layout, or None if this draw failed a check. |
| [`sample_near_layout()`](rl_policy_training.md#field_training.sample_near_layout) | `field_training.py` | One layout close to a deployment layout (see the module docstring), or None if this draw failed a check. |
| [`ScenarioMixin.sample_obstacles()`](rl_policy_env.md#env_scenarios.ScenarioMixin.sample_obstacles) | `env_scenarios.py` | Draw a layout of panels around the path. |
| [`sample_params()`](vessel_model.md#ship_model_v3.sample_params) | `ship_model_v3.py` | Draw a parameter set for domain randomisation. |
| [`ScenarioMixin._sample_target()`](rl_policy_env.md#env_scenarios.ScenarioMixin._sample_target) | `env_scenarios.py` | At most one head-on target, starting beyond the LiDAR range. |
| [`_save()`](rl_policy_evaluation.md#test_set_builder._save) | `test_set_builder.py` | Store a built set beside its definition. |
| [`save()`](field_trial_analysis.md#twin.save) | `twin.py` | Write the results, one folder per run. |
| [`save_best()`](vessel_model.md#fit_final.save_best) | `fit_final.py` | Keep a vector as the best so far. |
| [`FormulationEvalCallback._save_best_model()`](rl_policy_training.md#validation.FormulationEvalCallback._save_best_model) | `validation.py` | Save the model with its normalisation and replay buffer. |
| [`save_replay_buffer()`](rl_policy_training.md#training_support.save_replay_buffer) | `training_support.py` | Write the buffer under a temporary name, then rename it. |
| [`TargetHull.say()`](field_trials_bridge.md#target_hull.TargetHull.say) | `target_hull.py` | For the operator's panel. |
| [`Runner.say()`](field_trials_manoeuvre.md#udp_manoeuvre.Runner.say) | `udp_manoeuvre.py` | Print a message, in the terminal and in the window. |
| [`say_settings()`](field_trials_bridge.md#udp_live_p3.say_settings) | `udp_live_p3.py` | Print all settings in use, those of the command line marked. |
| [`Lidar.scan()`](rl_policy_vessel_sensors.md#asv_lidar.Lidar.scan) | `asv_lidar.py` | Cast all beams from `pos` against `obstacles` (panels and target hulls), then pool. |
| [`scan_to_points()`](rl_policy_perception.md#tracking.scan_to_points) | `tracking.py` | World coordinates of the returns in a scan; empty beams are dropped. |
| [`scan_walls()`](field_trials_bridge.md#pool_walls.scan_walls) | `pool_walls.py` | (heading against the walls, deg in [-45, 45); distance to each wall found, m), from ranges clockwise with beam 0 dead ahead. |
| [`WallHeading.scatter()`](field_trials_bridge.md#pool_walls.WallHeading.scatter) | `pool_walls.py` | How far the measured rotations lie apart. |
| [`class Scenario`](rl_policy_world.md#scenario.Scenario) | `scenario.py` | One generated episode: channel, path, panels, target and the encounter they give. |
| [`scenario_from_args()`](field_trials_bridge.md#udp_live_p3.scenario_from_args) | `udp_live_p3.py` | The scenario the command line names. |
| [`scenario_solvable()`](rl_policy_world.md#feasibility_st.scenario_solvable) | `feasibility_st.py` | `solvable` for a generated scenario: its own-ship spawn and leg goal. |
| [`class ScenarioStageCallback`](rl_policy_training.md#training_support.ScenarioStageCallback) | `training_support.py` | Moves every worker to the next curriculum stage when its share of `budget` is reached, and records the changes in `log_path`. |
| [`scored_window()`](field_trial_analysis.md#trial_metrics.scored_window) | `trial_metrics.py` | States the simulator scores (after the start, to the goal capture or the last decision under the policy) and the decisions whose actions led there. |
| [`scripted_target()`](field_trial_analysis.md#twin.scripted_target) | `twin.py` | Make a simulated target that repeats a measured track. |
| [`class ScriptedTarget`](field_trial_analysis.md#twin.ScriptedTarget) | `twin.py` | A target that follows a measured track instead of a behaviour model. |
| [`seconds_since()`](field_trials_bridge.md#udp_live_p3.seconds_since) | `udp_live_p3.py` | Seconds from a line's time stamp (HH:MM:SS.ffffff, this computer's clock) to now. |
| [`sector_assignment()`](rl_policy_vessel_sensors.md#lidar_pooling.sector_assignment) | `lidar_pooling.py` | Sector of every beam; -1 outside the pooled arc. |
| [`sector_centres()`](rl_policy_vessel_sensors.md#lidar_pooling.sector_centres) | `lidar_pooling.py` | Centre bearing of each sector, degrees. |
| [`sector_spans()`](rl_policy_vessel_sensors.md#lidar_pooling.sector_spans) | `lidar_pooling.py` | Angular span Phi of each sector, degrees. |
| [`seed_for()`](rl_policy_world.md#scenario.seed_for) | `scenario.py` | The seed with this index in a namespace. |
| [`ASVLidarEnv._seed_streams()`](rl_policy_env.md#env.ASVLidarEnv._seed_streams) | `env.py` | Seed the random streams of the episode. |
| [`segment_scan()`](rl_policy_perception.md#tracking.segment_scan) | `tracking.py` | Split the scan into clusters of neighbouring returns. |
| [`_segments()`](rl_policy_vessel_sensors.md#boundary_raycast._segments) | `boundary_raycast.py` | Yield the edges of a polygon. |
| [`select_cases()`](field_bench_tools.md#p3_timing.select_cases) | `p3_timing.py` | Choose episodes evenly over the test set. |
| [`UdpLink._send()`](field_trials_link.md#ros2_relay.UdpLink._send) | `ros2_relay.py` | Send one line and count it. |
| [`Runner.send()`](field_trials_manoeuvre.md#udp_manoeuvre.Runner.send) | `udp_manoeuvre.py` | Send one command and log it. |
| [`send_zero_on_exit()`](field_trials_bridge.md#udp_live_p3.send_zero_on_exit) | `udp_live_p3.py` | Rudder centred and zero propulsion, three times; returns how many went out. |
| [`FrameHandler._sensor()`](field_trials_bridge.md#udp_live_p3.FrameHandler._sensor) | `udp_live_p3.py` | The frame on the map. |
| [`sensor_from_env()`](field_bench_tools.md#p3_parity_replay.sensor_from_env) | `p3_parity_replay.py` | The sensor stream as the environment perceived it: what the bridge receives. |
| [`sensor_origin()`](rl_policy_perception.md#tracking.sensor_origin) | `tracking.py` | Position of the LiDAR for a given vessel position and heading. |
| [`class SensorFrame`](field_trials_bridge.md#p3_bridge.SensorFrame) | `p3_bridge.py` | One decision's sensor input, in the simulator's frame and units. |
| [`sequences()`](safety_layer.md#safety_estop.sequences) | `safety_estop.py` | Combine every first command with every way to go on. |
| [`ScenarioMixin._set_channel_path()`](rl_policy_env.md#env_scenarios.ScenarioMixin._set_channel_path) | `env_scenarios.py` | Path, start and goal from the channel, beginning `start_s` metres along it. |
| [`ASVLidarEnv._set_commands()`](rl_policy_env.md#env.ASVLidarEnv._set_commands) | `env.py` | Rudder and propulsion commands for this decision, from the action in [-1, 1]. |
| [`ScenarioMixin.set_constants()`](rl_policy_env.md#env_scenarios.ScenarioMixin.set_constants) | `env_scenarios.py` | Set run-time switches of `constants` in this process. |
| [`ScenarioMixin.set_field_mix()`](rl_policy_env.md#env_scenarios.ScenarioMixin.set_field_mix) | `env_scenarios.py` | Draw `share` of the generated episodes from the field-layout family. |
| [`ScenarioMixin._set_generated_start_state()`](rl_policy_env.md#env_scenarios.ScenarioMixin._set_generated_start_state) | `env_scenarios.py` | Generated encounters assume the own ship already at cruise speed on the path heading. |
| [`ScenarioMixin._set_own_state()`](rl_policy_env.md#env_scenarios.ScenarioMixin._set_own_state) | `env_scenarios.py` | Place the own ship on a state from `own_state`. |
| [`ShipModel.set_params()`](rl_policy_vessel_sensors.md#ship.ShipModel.set_params) | `ship.py` | Take over a parameter set and clear the rudder delay line, whose length depends on it. |
| [`ScenarioMixin.set_scenario_stage()`](rl_policy_env.md#env_scenarios.ScenarioMixin.set_scenario_stage) | `env_scenarios.py` | Switch the curriculum stage from the next reset on. |
| [`ScenarioMixin.set_start_pool()`](rl_policy_env.md#env_scenarios.ScenarioMixin.set_start_pool) | `env_scenarios.py` | From stage `min_stage`, start `share` of the episodes from the states recorded in `path` (`tools/diagnostics/harvest_handback_starts.py`). |
| [`Track.set_velocity_noise()`](rl_policy_perception.md#tracking.Track.set_velocity_noise) | `tracking.py` | Add an error to the velocity estimate for this step (degradation study). |
| [`settings_lines()`](field_trials_bridge.md#udp_live_p3.settings_lines) | `udp_live_p3.py` | The settings that decide a run, for the panel until the start. |
| [`settings_table()`](field_trials_bridge.md#udp_live_p3.settings_table) | `udp_live_p3.py` | The settings in use: (what, value, options it depends on). |
| [`setup()`](field_trials_bridge.md#udp_live_p3.setup) | `udp_live_p3.py` | Everything but the socket and the window. |
| [`sha256_file()`](field_trials_bridge.md#p3_bridge.sha256_file) | `p3_bridge.py` | The SHA-256 hash of a file. |
| [`shadow_inline()`](field_trials_bridge.md#p3_bridge.shadow_inline) | `p3_bridge.py` | The shadow layer's decision on the environment's current perception, then the issued command it is told about (the order of `env.step`). |
| [`shadow_item()`](field_trials_bridge.md#p3_bridge.shadow_item) | `p3_bridge.py` | What the shadow worker needs from one bridge decision (and the observation to check). |
| [`shadow_metrics()`](field_trial_analysis.md#trial_metrics.shadow_metrics) | `trial_metrics.py` | The layer's interventions, would-be ones in shadow (C-20), reported apart from the policy. |
| [`shadow_worker()`](field_trials_bridge.md#p3_bridge.shadow_worker) | `p3_bridge.py` | Worker process: the shadow layer off the control path, one record per decision. |
| [`class ShadowRunner`](field_trials_bridge.md#p3_bridge.ShadowRunner) | `p3_bridge.py` | E1 in shadow from decision inputs: its own `LiveEnv`, fed the bridge's frames. |
| [`shapes()`](field_trials_bridge.md#target_hull.shapes) | `target_hull.py` | [("hull" or "square", its corners on the map)] as drawn into one scan; `report` as in the log (`target_hull`). |
| [`sheet_fields()`](field_trial_analysis.md#synthetic.sheet_fields) | `synthetic.py` | The run-sheet entries of a test episode. |
| [`class ShipModel`](vessel_model.md#ship_model_v3.ShipModel) | `ship_model_v3.py` | 3-DOF manoeuvring model with an explicit actuator path. |
| [`sigma_bow()`](rl_policy_perception.md#geometry.sigma_bow) | `geometry.py` | Severity of crossing ahead: 1 dead ahead of the target, falling to 0 at the bow arc. |
| [`sim_cell()`](field_trial_analysis.md#trial_io.sim_cell) | `trial_io.py` | The test set v4 cell of a family C run (`L1-HO`, ...); None for the other families. |
| [`simulate()`](field_trials_manoeuvre.md#calibration_report.simulate) | `calibration_report.py` | The model under commands held on the DT_FIT grid. |
| [`simulate()`](rl_policy_evaluation.md#field_test_cases.simulate) | `field_test_cases.py` | One episode of a case with the deployed policy (deterministic actions), as the suite was verified: the identified plant unless `randomised`, the emergency stop of the environment off, the start at cruise. |
| [`simulate()`](field_bench_tools.md#p3_parity_replay.simulate) | `p3_parity_replay.py` | Run one episode in the simulator and keep what the bridge would receive. |
| [`simulate()`](vessel_model.md#simulate.simulate) | `simulate.py` | Single-candidate convenience wrapper, sampled at pose times. |
| [`simulate()`](field_trial_analysis.md#synthetic.simulate) | `synthetic.py` | The episode, as `p3_parity_replay.simulate` runs it in shadow mode, with the true tracks. |
| [`simulate_from_state()`](field_trial_analysis.md#open_loop.simulate_from_state) | `open_loop.py` | `simulate.simulate_pop` for one parameter set, the first window from the measured state. |
| [`ASVLidarEnv._simulate_interval()`](rl_policy_env.md#env.ASVLidarEnv._simulate_interval) | `env.py` | Move the vessel and the target over one decision interval with the commands held. |
| [`simulate_pop()`](vessel_model.md#simulate.simulate_pop) | `simulate.py` | Simulate P candidate parameter vectors over all runs. |
| [`simulate_v2()`](vessel_model.md#baseline_v2.simulate_v2) | `baseline_v2.py` | Replay the runs through the previous model. |
| [`slot_features()`](rl_policy_perception.md#observation.slot_features) | `observation.py` | The 16 values of one occupied slot, read from its `EncounterContext`. |
| [`class SlotManager`](rl_policy_perception.md#observation.SlotManager) | `observation.py` | Assigns tracks to observation slots and keeps the assignment while the track lives. |
| [`_slowing_clears()`](rl_policy_reward.md#terms._slowing_clears) | `terms.py` | Would slowing down let the target pass clear? (`R2_SLOWDOWN_TEST` chooses the test.) |
| [`_smooth_derivative()`](vessel_model.md#simulate._smooth_derivative) | `simulate.py` | Derivative of z(t) from a local quadratic fit over +/- `half` samples. |
| [`smoothness_scale()`](rl_policy_reward.md#terms.smoothness_scale) | `terms.py` | `sigma_t`: `sigma_enc` inside the free window after engagement, else 1. |
| [`snapshot()`](rl_policy_training.md#formulation_v3.snapshot) | `formulation_v3.py` | What the frozen config records for the overlay (digest-bearing). |
| [`solvable()`](rl_policy_world.md#feasibility_st.solvable) | `feasibility_st.py` | Is there a trajectory from `start` to `goal` clear of the panels and of the target? |
| [`source_hashes()`](field_trials_bridge.md#p3_bridge.source_hashes) | `p3_bridge.py` | The SHA-256 hash of every source file the bridge uses. |
| [`speed_profile()`](rl_policy_evaluation.md#paper2_set.speed_profile) | `paper2_set.py` | The `T-VS` twin's single speed change: at a random fraction of the drawn TCPA, to a slower or a faster speed (even odds), ramped at the model vessel's acceleration, the final speed kept inside `FIELD_TARGET_SPEED_RANGE` (the other direction if one does not fit; None if neither does). |
| [`split_target()`](rl_policy_perception.md#observation.split_target) | `observation.py` | Split the `target` branch into (slot features, presence bits). |
| [`class Square`](field_trials_bridge.md#target_hull.Square) | `target_hull.py` | One static obstacle: a pillar near its layout mark, from its first finding to the end of the run. |
| [`stage_at()`](rl_policy_training.md#training_support.stage_at) | `training_support.py` | The curriculum stage at a fraction of the step budget. |
| [`ScenarioMixin._stage_param()`](rl_policy_env.md#env_scenarios.ScenarioMixin._stage_param) | `env_scenarios.py` | One setting of the present curriculum stage. |
| [`stage_params()`](rl_policy_constants.md#curriculum.stage_params) | `curriculum.py` | (RPM_DELTA, RPM_FLOOR, RPM_CEIL) of a propulsion stage. |
| [`ScenarioMixin._stage_settings()`](rl_policy_env.md#env_scenarios.ScenarioMixin._stage_settings) | `env_scenarios.py` | The settings of the present curriculum stage; empty without one. |
| [`stages()`](rl_policy_training.md#formulation_v3.stages) | `formulation_v3.py` | v2's stages with the v3 changes: stage 5 edited, stages 6 and 7 new (built on v2's stage 5). |
| [`stamp_text()`](field_trials_link.md#ros2_relay.stamp_text) | `ros2_relay.py` | [HH:MM:SS.ffffff] in this computer's local time, as the vessel stamps its lines. |
| [`_start_clear()`](rl_policy_evaluation.md#test_set_builder._start_clear) | `test_set_builder.py` | Does the own ship start without contact, and at least `gap` from every panel? |
| [`ScenarioMixin._start_is_clear()`](rl_policy_env.md#env_scenarios.ScenarioMixin._start_is_clear) | `env_scenarios.py` | No contact at the start, and `START_CLEARANCE_M` to every panel. |
| [`TelemetryView.start_video()`](field_trials_link.md#telemetry_view.TelemetryView.start_video) | `telemetry_view.py` | Record the window to `path` from now until it closes; None, or the reason it cannot. |
| [`class StartKey`](field_trials_bridge.md#udp_live_p3.StartKey) | `udp_live_p3.py` | SPACE in the window: start, pause, continue (FR-14, B-7; 2026-12-27). |
| [`ShipModel.state_dict()`](rl_policy_vessel_sensors.md#ship.ShipModel.state_dict) | `ship.py` | The present motion as a dictionary. |
| [`ASVLidarEnv._static_returns()`](rl_policy_env.md#env.ASVLidarEnv._static_returns) | `env.py` | World positions of the gated returns, without those within 1.8 m of a track. |
| [`stats()`](field_bench_tools.md#ego_estimate_check.stats) | `ego_estimate_check.py` | Mean, spread and percentiles of an error. |
| [`status_lines()`](field_trials_bridge.md#udp_live_p3.status_lines) | `udp_live_p3.py` | The text of the operator's panel. |
| [`steady_speed()`](rl_policy_vessel_sensors.md#ship.steady_speed) | `ship.py` | Steady speed on a straight course at a command [m/s], from thrust = drag. |
| [`steady_turn()`](vessel_model.md#simulate.steady_turn) | `simulate.py` | Steady-state surge speed and yaw rate for each candidate at each helm. |
| [`ASVLidarEnv.step()`](rl_policy_env.md#env.ASVLidarEnv.step) | `env.py` | Carry out one action and advance the simulation by one decision interval. |
| [`Target.step()`](rl_policy_world.md#targets.Target.step) | `targets.py` | Move the target ship by one time step, and let it react if its behaviour says so. |
| [`class Still`](field_trials_bridge.md#target_hull.Still) | `target_hull.py` | The places that hold something static: the layout's panels, and all that has given returns for `STILL_S`. |
| [`FrameHandler.stop()`](field_trials_bridge.md#udp_live_p3.FrameHandler.stop) | `udp_live_p3.py` | Zero rudder and propulsion for the rest of the run. |
| [`stop_box()`](rl_policy_evaluation.md#paper2_set.stop_box) | `paper2_set.py` | The box the target's hull must stay inside: the basin less the wall margin. |
| [`stop_on_signals()`](field_trials_bridge.md#field_common.stop_on_signals) | `field_common.py` | End on a closed terminal (SIGHUP) or `kill` (SIGTERM) as on Ctrl+C. |
| [`stop_required()`](field_trials_bridge.md#emergency_stop.stop_required) | `emergency_stop.py` | The reason why the vessel must stop now, or None. |
| [`class StopEvent`](field_trials_bridge.md#emergency_stop.StopEvent) | `emergency_stop.py` | One completed or in-progress stop, for metrics and the panel. |
| [`_straight_clearance()`](rl_policy_training.md#field_training._straight_clearance) | `field_training.py` | Panel clearance of a target that keeps its heading and stops at the wall box. |
| [`straight_points()`](rl_policy_world.md#path.straight_points) | `path.py` | Points of a straight path. |
| [`stratified_bootstrap_ci()`](rl_policy_evaluation.md#metrics.stratified_bootstrap_ci) | `metrics.py` | Percentile bootstrap interval, resampled within the groups of equal obstacle count. |
| [`strip_seconds()`](field_bench_tools.md#p3_shadow_replay.strip_seconds) | `p3_shadow_replay.py` | A copy without the run times, which differ every time. |
| [`structural()`](vessel_model.md#refit_feb.structural) | `refit_feb.py` | Penalty for a turn that reverses or weakens as the rudder increases. |
| [`suite()`](rl_policy_evaluation.md#setups.suite) | `setups.py` | Every set-up of a set, in its own order. |
| [`FormulationEvalCallback._summarise()`](rl_policy_training.md#validation.FormulationEvalCallback._summarise) | `validation.py` | Reduce the episodes to rates and means. |
| [`LiveEnv._supplied_scan()`](field_trials_bridge.md#p3_bridge.LiveEnv._supplied_scan) | `p3_bridge.py` | The raycast's place: the measured scan through the simulator's sensor model (the 1 m dead zone and the aft mask; dropout is off), then pooled. |
| [`class _TabledProfile`](field_trials_bridge.md#p3_bridge._TabledProfile) | `p3_bridge.py` | `stopping._profile` with precomputed results; keys outside the table go to the function. |
| [`tails()`](safety_layer.md#safety_v20_contingency.tails) | `safety_v20_contingency.py` | The 43 contingency tails, shape (43, decisions - 1, 2), from decision 1 on. |
| [`FrameHandler.take()`](field_trials_bridge.md#udp_live_p3.FrameHandler.take) | `udp_live_p3.py` | One received line (socket or log): logged, then decoded if it can be. |
| [`ReferencePath.tangent()`](rl_policy_world.md#path.ReferencePath.tangent) | `path.py` | Unit tangent at a path index, by central difference where possible. |
| [`target_gap()`](safety_layer.md#common.target_gap) | `common.py` | SAT gap between the own hull and the track's hull at constant velocity, (K, n). |
| [`target_hull_problem()`](field_trials_bridge.md#udp_live_p3.target_hull_problem) | `udp_live_p3.py` | Why --target-hull cannot be used with these arguments; empty when it can. |
| [`target_metrics()`](field_trial_analysis.md#trial_metrics.target_metrics) | `trial_metrics.py` | Closest distance to the target, contact with it, and how much of the run its track covers. |
| [`ObstacleSampler.target_side()`](rl_policy_world.md#obstacles.ObstacleSampler.target_side) | `obstacles.py` | Leave the side towards the path passable and block the wide side. |
| [`target_track()`](rl_policy_world.md#feasibility_st.target_track) | `feasibility_st.py` | (n, 2) target positions every `dt`, as the scenario moves it (no reaction). |
| [`class TargetHull`](field_trials_bridge.md#target_hull.TargetHull) | `target_hull.py` | The hull of one field case's target, and the squares of its static obstacles. |
| [`class _Tee`](rl_policy_training.md#training_process._Tee) | `training_process.py` | A stream that writes to the console and to a file. |
| [`telemetry_check()`](field_bench_tools.md#p3_parity_replay.telemetry_check) | `p3_parity_replay.py` | Measure the error the text format adds. |
| [`telemetry_lines()`](field_bench_tools.md#p3_parity_replay.telemetry_lines) | `p3_parity_replay.py` | One cycle as the vessel sends it: the pose line, then the LiDAR line. |
| [`class TermAudit`](rl_policy_reward.md#audit.TermAudit) | `audit.py` | Totals of every term over an episode, and the check on their order. |
| [`RewardFunction._terminal()`](rl_policy_reward.md#reward.RewardFunction._terminal) | `reward.py` | Reward at the end of an episode, equal for all kinds of collision. |
| [`class TermStats`](rl_policy_reward.md#audit.TermStats) | `audit.py` | Running statistics for one term across an episode. |
| [`test_case_scenario()`](field_trials_bridge.md#udp_live_p3.test_case_scenario) | `udp_live_p3.py` | The July bridge's start, goal and panels (`field_deployment/STATIC/test_run.py`). |
| [`test_config()`](field_trials_link.md#field_script_tests.test_config) | `field_script_tests.py` | Check the CONFIG of the relay, the logger and the manoeuvre sender. |
| [`test_logger()`](field_trials_link.md#field_script_tests.test_logger) | `field_script_tests.py` | udp_raw_logger.py: line formats, line kinds, and every datagram logged byte for byte. |
| [`test_manoeuvre()`](field_trials_manoeuvre.md#field_script_tests.test_manoeuvre) | `field_script_tests.py` | udp_manoeuvre.py: each manoeuvre and each automatic stop, against `ToyVessel`. |
| [`_test_set()`](rl_policy_evaluation.md#setups._test_set) | `setups.py` | Test set v4 as built (`tools/tiers/test_set.py build_v4`), checked against its manifest. |
| [`test_switch()`](field_trials_link.md#field_script_tests.test_switch) | `field_script_tests.py` | Two relays and one local port: each run reads its own relay only, and a relay forgets a tool that has gone. |
| [`class TestCase`](rl_policy_evaluation.md#field_test_cases.TestCase) | `field_test_cases.py` | The field test cases, loadable by name (the interface of the July bridge's `test_run.TestCase`). |
| [`thin_to_feasible()`](rl_policy_world.md#feasibility.thin_to_feasible) | `feasibility.py` | Drop panels, nearest the reference path first, until a route exists. |
| [`SafetyFilterV2._threat_in_reach()`](safety_layer.md#safety_v2.SafetyFilterV2._threat_in_reach) | `safety_v2.py` | Is anything close enough for the check to be needed? |
| [`thresholds()`](field_trials_manoeuvre.md#calibration_report.thresholds) | `calibration_report.py` | (id, quantity, status, evidence): the identification thresholds these logs can answer. |
| [`class ThrottleMap`](vessel_model.md#feb_logs.ThrottleMap) | `feb_logs.py` | S1 to an equivalent rpm-unit, through the measured straight-line speed. |
| [`thrust()`](vessel_model.md#dynamics.thrust) | `dynamics.py` | Propeller thrust (N). |
| [`TelemetryView.tick()`](field_trials_link.md#telemetry_view.TelemetryView.tick) | `telemetry_view.py` | Draw if a frame is due. |
| [`tie()`](vessel_model.md#refit_feb.tie) | `refit_feb.py` | Set the yaw damping `N_rr` as a fixed multiple of the sway damping `Y_vv`. |
| [`_tile_params()`](vessel_model.md#simulate._tile_params) | `simulate.py` | theta: (P, n_params) -> dict of (P*R,) arrays, run index fastest. |
| [`timed_pass()`](field_bench_tools.md#p3_timing.timed_pass) | `p3_timing.py` | Run the bridge on recorded sensor data and time every part. |
| [`timing()`](field_bench_tools.md#p3_shadow_replay.timing) | `p3_shadow_replay.py` | Run time of every part of a decision. |
| [`class ToyVessel`](field_trials_manoeuvre.md#field_script_tests.ToyVessel) | `field_script_tests.py` | Answers START, streams pose (10 Hz) and LiDAR (2 Hz) lines in the vessel's format, obeys $CMD. |
| [`class Track`](field_trials_bridge.md#target_hull.Track) | `target_hull.py` | The sightings of one pillar-sized object. |
| [`class Track`](field_trial_analysis.md#trial_io.Track) | `trial_io.py` | A track on the run's time base (s from the first decision), interpolated linearly. |
| [`ScenarioGenerator._track_inside()`](rl_policy_world.md#scenario.ScenarioGenerator._track_inside) | `scenario.py` | True when the whole hull stays inside the area along the target's track. |
| [`track_record()`](field_trials_bridge.md#p3_bridge.track_record) | `p3_bridge.py` | One track as plain values. |
| [`training_draws()`](field_trial_analysis.md#coverage.training_draws) | `coverage.py` | Random vessels, drawn as in training. |
| [`EpisodeRecord.trajectories()`](rl_policy_evaluation.md#episode_record.EpisodeRecord.trajectories) | `episode_record.py` | Tracks with the reference path, for the offline COLREGs checks. |
| [`class TrialInputs`](field_trial_analysis.md#trial_io.TrialInputs) | `trial_io.py` | Everything known about one run. |
| [`trim()`](vessel_model.md#refit_v4.trim) | `refit_v4.py` | Cut a run where the vessel starts to move against its heading. |
| [`_trim()`](rl_policy_evaluation.md#test_set_builder._trim) | `test_set_builder.py` | Remove the scenario closest to another of its cell, repeatedly, until `target` remain. |
| [`InfoMixin._true_domain_margin()`](rl_policy_env.md#env_info.InfoMixin._true_domain_margin) | `env_info.py` | Distance from the own ship to the nearest target's position less the domain radius in that direction; negative inside the domain, None without a target. |
| [`true_point_clearance()`](safety_layer.md#safety_estop.true_point_clearance) | `safety_estop.py` | Distance from the true (uninflated) hull rectangle to the nearest point, (K, n). |
| [`_ts_to_seconds()`](vessel_model.md#build_dataset._ts_to_seconds) | `build_dataset.py` | Time stamp to seconds of the day. |
| [`_ts_to_seconds()`](field_trials_link.md#log_parser._ts_to_seconds) | `log_parser.py` | Convert HH:MM:SS.microsec to seconds (float) |
| [`TargetHull._turn()`](field_trials_bridge.md#target_hull.TargetHull._turn) | `target_hull.py` | The hull's heading: the course while the target clearly moves, the case's heading otherwise, without a jump. |
| [`turn_rate_stats()`](vessel_model.md#simulate.turn_rate_stats) | `simulate.py` | Pooled p90 of |yaw rate| (deg/s) per candidate, sampled as the log is. |
| [`PoseTransform.turned()`](field_trials_bridge.md#p3_bridge.PoseTransform.turned) | `p3_bridge.py` | With another rotation, about the vessel: `telemetry_xy` stays where it is on the map. |
| [`turning_circle()`](vessel_model.md#vessel_sim.turning_circle) | `vessel_sim.py` | Hold helm and report the settled turn. |
| [`twin_spec()`](field_trial_analysis.md#twin.twin_spec) | `twin.py` | What is needed to simulate a run again. |
| [`class TwinEnv`](field_trial_analysis.md#twin.TwinEnv) | `twin.py` | `ASVLidarEnv` with a scripted target, a supplied start and fixed plant parameters. |
| [`uniform_grid()`](field_trial_analysis.md#trial_io.uniform_grid) | `trial_io.py` | The decision interval as a uniform grid from the first decision (0.5 s). |
| [`uninterrupted()`](field_trials_bridge.md#field_common.uninterrupted) | `field_common.py` | Ctrl+C, a closed terminal and `kill` are ignored inside: for the zero commands of an exit. |
| [`MapPosition.unsteady()`](field_trials_bridge.md#udp_live_p3.MapPosition.unsteady) | `udp_live_p3.py` | Why the angle between the topics cannot be taken yet, in words; empty when it can, and after the start. |
| [`unwrap_deg()`](field_bench_tools.md#ego_estimate_check.unwrap_deg) | `ego_estimate_check.py` | Remove the jumps of 360° from a series of angles. |
| [`ContextManager.update()`](rl_policy_perception.md#context.ContextManager.update) | `context.py` | Build the encounter context of every dynamic track for this step. |
| [`ShipModel.update()`](rl_policy_vessel_sensors.md#ship.ShipModel.update) | `ship.py` | Advance `dt` seconds; return (dx, dy, heading_deg, yaw_rate_degps). |
| [`Track.update()`](rl_policy_perception.md#tracking.Track.update) | `tracking.py` | Correct the state with a measured position. |
| [`Tracker.update()`](rl_policy_perception.md#tracking.Tracker.update) | `tracking.py` | Advance one step with the detections of a scan, given in the world frame. |
| [`Track.update_motion_class()`](rl_policy_perception.md#tracking.Track.update_motion_class) | `tracking.py` | The "speed" classifier: two thresholds, held for `DYNAMIC_HOLD_STEPS`. |
| [`ASVLidarEnv._update_path_errors()`](rl_policy_env.md#env.ASVLidarEnv._update_path_errors) | `env.py` | Path errors of the true position, for the reward and the logs. |
| [`InfoMixin._update_perception_metrics()`](rl_policy_env.md#env_info.InfoMixin._update_perception_metrics) | `env_info.py` | Track acquisition range, and how long the target is visible and tracked. |
| [`usable_room()`](rl_policy_perception.md#geometry.usable_room) | `geometry.py` | Room usable for an alteration: the beam-on distance less hull and margin. |
| [`use_stopping_table()`](field_trials_bridge.md#p3_bridge.use_stopping_table) | `p3_bridge.py` | Serve `stopping._profile` from the table; spot-check some entries against the function. |
| [`v1_horizon_table()`](vessel_model.md#validate.v1_horizon_table) | `validate.py` | V1: errors against the length of the prediction. |
| [`v3_paired()`](vessel_model.md#validate.v3_paired) | `validate.py` | Per-run paired comparison and a signed-rank test. |
| [`v4_turn_rates()`](vessel_model.md#validate.v4_turn_rates) | `validate.py` | V4: distribution of the yaw rate, measured and simulated. |
| [`v5_path()`](vessel_model.md#validate.v5_path) | `validate.py` | V5: length of the path travelled, measured and simulated. |
| [`v6_drift()`](vessel_model.md#validate.v6_drift) | `validate.py` | Drift angle = course over ground minus heading, where speed is adequate. |
| [`v_bow()`](rl_policy_reward.md#terms.v_bow) | `terms.py` | Crossing ahead of the target, [0, 1]: `rho sigma_bow(beta_CPA) clip(1 - DCPA / d_req, 0, 1)`. |
| [`v_hold()`](rl_policy_reward.md#terms.v_hold) | `terms.py` | Not holding course and speed while being overtaken (Rule 17(a)(i)). |
| [`v_port()`](rl_policy_reward.md#terms.v_port) | `terms.py` | Turning the wrong way while giving way, [0, 1]. |
| [`v_r8()`](rl_policy_reward.md#terms.v_r8) | `terms.py` | Late or insufficient action (Rule 8), [0, 1]. |
| [`v_side()`](rl_policy_reward.md#terms.v_side) | `terms.py` | Passing on the wrong side, [0, 1]. |
| [`RewardConfig.validate()`](rl_policy_reward.md#config.RewardConfig.validate) | `config.py` | Raise if the coefficients break the design of the reward. |
| [`validation_set()`](rl_policy_training.md#field_training.validation_set) | `field_training.py` | The fixed field validation set: `VALIDATION_NO_TARGET` no-target layouts and `VALIDATION_PER_ENCOUNTER` constant-velocity scenarios of each encounter, each on its own layout, from seeds `VALIDATION_SEED_BASE`+ (disjoint from training, development, the frozen suite and the Paper 2 set). |
| [`validation_set()`](rl_policy_evaluation.md#test_asv.validation_set) | `test_asv.py` | The validation episodes with their training-evaluation seeds, from `results/validation_set/` once built. |
| [`Target._vary_speed()`](rl_policy_world.md#targets.Target._vary_speed) | `targets.py` | T-VS: keep the speed until the time of the change, then approach the final speed. |
| [`varying_twin()`](rl_policy_evaluation.md#paper2_set.varying_twin) | `paper2_set.py` | The same scenario with a target that changes speed once. |
| [`_verdict()`](rl_policy_evaluation.md#test_set_builder._verdict) | `test_set_builder.py` | The oracle's verdict on an episode of version 3: "ok" or the reason to replace it. |
| [`verify_run()`](rl_policy_constants.md#baseline_config.verify_run) | `baseline_config.py` | A finished run's own record against the baseline: switches, schema, hyperparameters and run arguments. |
| [`class Vessel`](field_bench_tools.md#p3_closed_loop.Vessel) | `p3_closed_loop.py` | The simulated own ship and target of one case, from rest, on the simulator's 0.1 s step. |
| [`vessel_model()`](rl_policy_evaluation.md#test_asv.vessel_model) | `test_asv.py` | `ASVLidarEnv` arguments for the vessel model asked for, or the set's own. |
| [`vessel_seconds()`](field_trials_link.md#udp_raw_logger.vessel_seconds) | `udp_raw_logger.py` | Seconds of day from the vessel's [HH:MM:SS.ffffff] stamp, or None. |
| [`class VesselSim`](vessel_model.md#vessel_sim.VesselSim) | `vessel_sim.py` | Vessel plant at the deployment control rate. |
| [`class VesselState`](vessel_model.md#vessel_sim.VesselState) | `vessel_sim.py` | The vessel's state after a control step. |
| [`class VideoRecorder`](field_trials_link.md#telemetry_view.VideoRecorder) | `telemetry_view.py` | The window to MP4 (OpenCV, mp4v) on the wall clock, so the video plays in real time. |
| [`class VideoRecorder`](field_trials_bridge.md#udp_live_p3.VideoRecorder) | `udp_live_p3.py` | The operator panel to MP4 (OpenCV, mp4v), as the July bridge's --record-video. |
| [`TelemetryView._view()`](field_trials_link.md#telemetry_view.TelemetryView._view) | `telemetry_view.py` | Choose the area shown and the scale. |
| [`Runner.view_banner()`](field_trials_manoeuvre.md#udp_manoeuvre.Runner.view_banner) | `udp_manoeuvre.py` | The banner of the window. |
| [`Runner.view_status()`](field_trials_manoeuvre.md#udp_manoeuvre.Runner.view_status) | `udp_manoeuvre.py` | The text of the window's left panel. |
| [`class WallCorrection`](field_trials_bridge.md#pool_walls.WallCorrection) | `pool_walls.py` | The rotation from the pose's frame to the pool during the run: the median over the scans of the last decisions. |
| [`class WallHeading`](field_trials_bridge.md#pool_walls.WallHeading) | `pool_walls.py` | The rotation from the pose's frame to the pool, from the scans of the last `SPAN_S`. |
| [`warm_up()`](field_trials_bridge.md#udp_live_p3.warm_up) | `udp_live_p3.py` | Three decisions of a bridge of its own on an empty scan, so that the first real one is not slow. |
| [`class Watchdog`](field_trials_bridge.md#udp_live_p3.Watchdog) | `udp_live_p3.py` | The live loop's check between frames, when the frame handler is not running. |
| [`which()`](rl_policy_evaluation.md#setups.which) | `setups.py` | The set a name belongs to ("field" or "test"), or None if it names neither. |
| [`_width_bucket()`](rl_policy_world.md#scenario._width_bucket) | `scenario.py` | Width group, cut at the predicted thresholds; "basin" is a group of its own. |
| [`_width_profile()`](rl_policy_world.md#corridor._width_profile) | `corridor.py` | Piecewise-linear width over 2-4 control points, honouring `W_max/W_min`. |
| [`width_thresholds()`](rl_policy_world.md#scenario.width_thresholds) | `scenario.py` | Channel width [m] below which the usual manoeuvre of each class has no room. |
| [`class Windows`](field_trials_manoeuvre.md#calibration_report.Windows) | `calibration_report.py` | The logs cut into windows of 10 s, with the measured state at the start of each. |
| [`without_keys()`](field_trials_bridge.md#p3_bridge.without_keys) | `p3_bridge.py` | A copy of a nested dictionary without some keys. |
| [`worker_lag()`](field_bench_tools.md#p3_timing.worker_lag) | `p3_timing.py` | Frame-to-decision time of a worker serving one decision per `interval` (Lindley). |
| [`class WorkerShadow`](field_trials_bridge.md#udp_live_p3.WorkerShadow) | `udp_live_p3.py` | The shadow layer in a worker process (`p3_bridge.shadow_worker`). |
| [`_world_velocity()`](rl_policy_env.md#env._world_velocity) | `env.py` | Body-frame speed (sway positive to starboard) to world x, y. |
| [`wrap()`](field_trials_bridge.md#pool_walls.wrap) | `pool_walls.py` | The angle nearest zero, deg. |
| [`wrap180()`](rl_policy_env.md#polygon_geometry.wrap180) | `polygon_geometry.py` | Angle in [-180, 180) degrees. |
| [`wrap180()`](field_trial_analysis.md#trial_io.wrap180) | `trial_io.py` | Bring an angle difference to the range -180 to 180. |
| [`_wrap_180()`](field_trials_link.md#log_parser._wrap_180) | `log_parser.py` | Bring an angle difference to the range -180 to 180. |
| [`_wrap_360()`](field_trials_link.md#log_parser._wrap_360) | `log_parser.py` | Bring an angle to the range 0 to 360. |
| [`write()`](rl_policy_constants.md#baseline_config.write) | `baseline_config.py` | Write the frozen configuration file from the present code. |
| [`write_definition()`](rl_policy_evaluation.md#test_set.write_definition) | `test_set.py` | `definition.csv` (one row per episode) and `definition.json` (the report of the build). |
| [`write_jsonl()`](field_trial_analysis.md#synthetic.write_jsonl) | `synthetic.py` | Write one JSON object per line. |
| [`write_track()`](field_trial_analysis.md#synthetic.write_track) | `synthetic.py` | Write a track as a `.csv` file. |
| [`yaw_deg()`](field_trials_link.md#ros2_relay.yaw_deg) | `ros2_relay.py` | Heading angle of an orientation quaternion [deg]. |
| [`ReferencePath.yaw_rate_for_tracking()`](rl_policy_world.md#path.ReferencePath.yaw_rate_for_tracking) | `path.py` | Yaw rate that follows the path at `speed` [rad/s]: `u * kappa`. |
| [`Runner.zero()`](field_trials_manoeuvre.md#udp_manoeuvre.Runner.zero) | `udp_manoeuvre.py` | Centre the rudder and stop the propulsion. |
| [`zero_command()`](field_trials_bridge.md#udp_live_p3.zero_command) | `udp_live_p3.py` | Rudder centred, propulsion off, as a command the next observation carries. |
| [`zoh()`](vessel_model.md#feb_logs.zoh) | `feb_logs.py` | Zero-order hold of a sampled channel; NaN before its first sample. |
