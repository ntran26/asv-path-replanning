"""Trains one policy: PPO, RecurrentPPO, SAC, TQC or TD3 on the simulated encounters.

    python src/train_asv.py --algo sac --seed 0                                    # the paper's runs
    python src/train_formulation.py --config configs/baseline_v3.json --algo sac --seed 0
    python src/train_formulation.py --timesteps 20000 --eval-freq 10000 --smoke   # launch check

The paper's runs are started through `src/train_asv.py`, which calls this program with the
frozen settings.  All learners share the discount, the feature extractor and the two hidden
layers of 256 units, so they differ in the learning algorithm only.

Where to change things:

    learner settings              this file
    command-line options          training_options.py
    reward, observation, scenes   see env.py
    curriculum stages             constants.CURRICULUM_STAGES (baseline-v3: formulation_v3.py)
    validation set and best model validation.py

With `--config configs/baseline_v3.json` the program refuses to start when any of these no
longer matches the frozen file.

Output, in `runs/<algo>_formulation_seed<N>[_<tag>]/`: `config.json`, checkpoints,
`best_model.zip`, `final_model.zip`, `eval_summary.json`, `eval_episodes.csv`, `monitor.csv`.
"""
from __future__ import annotations

import multiprocessing
import sys
import time
from pathlib import Path
from typing import Dict

import numpy as np
import torch
import torch.nn as nn
from sb3_contrib import TQC, RecurrentPPO
from stable_baselines3 import PPO, SAC, TD3
from stable_baselines3.common.callbacks import CallbackList, CheckpointCallback
from stable_baselines3.common.noise import NormalActionNoise
from stable_baselines3.common.vec_env import SubprocVecEnv, VecNormalize

sys.path.insert(0, str(Path(__file__).resolve().parent))

import baseline_config  # noqa: E402
import constants as cfg  # noqa: E402
import curriculum  # noqa: E402
import training_options  # noqa: E402
from curriculum import PROPULSION_STAGE  # noqa: E402
from features_extractor import ASVFeaturesExtractor  # noqa: E402
from observation import observation_space  # noqa: E402
from training_support import (EpisodeActor, ReplayBufferCheckpoint, RetryingVecMonitor,  # noqa: E402,F401
                              ScenarioStageCallback, clean_replay_buffers, disable_efficiency_mode,
                              find_replay_buffer, make_env, platform_record, stage_at, write_json)
from validation import (EVAL_CLASSES, FieldEvalCallback, FormulationEvalCallback,  # noqa: E402,F401
                        development_set, run_eval_episode)

# ---------------------------------------------------------------------------
# Learner settings
# ---------------------------------------------------------------------------
ALGORITHMS = {"ppo": PPO, "recurrent_ppo": RecurrentPPO, "td3": TD3, "sac": SAC, "tqc": TQC}
OFF_POLICY = ("td3", "sac", "tqc")
HIDDEN_LAYERS = [256, 256]                 # of the actor and of the critic

PPO_HYPERPARAMS = {                        # also RecurrentPPO's
    "learning_rate": 3e-4,
    "n_steps": 512,                        # per worker; 10 workers give 5,120 per update
    "batch_size": 512,
    "n_epochs": 10,
    "gamma": cfg.discount(0.99),
    "gae_lambda": 0.95,
    "clip_range": 0.2,
    "ent_coef": 0.0,
    "vf_coef": 0.5,
    "max_grad_norm": 0.5,
    "target_kl": 0.03,                     # ends the epochs early when the policy moves too far
}
RECURRENT_PPO_POLICY = {"lstm_hidden_size": 256, "n_lstm_layers": 1,
                        "enable_critic_lstm": True, "shared_lstm": False}
SAC_HYPERPARAMS = {                        # also TQC's; one gradient step per transition
    "learning_rate": 3e-4,
    "buffer_size": 1_000_000,
    "batch_size": 256,
    "tau": 0.005,
    "gamma": PPO_HYPERPARAMS["gamma"],
    "learning_starts": 10_000,
    "train_freq": 1,
    "ent_coef": "auto",
}
TQC_HYPERPARAMS = {"top_quantiles_to_drop_per_net": 2}      # Kuznetsov et al. (2020)
TQC_POLICY = {"n_quantiles": 25, "n_critics": 2}
TD3_HYPERPARAMS = {                        # Fujimoto et al. (2018); not in the paper's comparison
    "learning_rate": 3e-4,
    "buffer_size": 1_000_000,
    "batch_size": 256,
    "tau": 0.005,
    "gamma": PPO_HYPERPARAMS["gamma"],
    "learning_starts": 10_000,
    "train_freq": 1,
    "policy_delay": 2,
    "target_policy_noise": 0.2,
    "target_noise_clip": 0.5,
}
TD3_ACTION_NOISE_SIGMA = 0.1
SMOKE_REPLAY = {"learning_starts": 256, "buffer_size": 20_000}      # --smoke, off-policy

# (fraction of the step budget, curriculum stage); baseline-v3 installs its own
STAGE_SCHEDULE = cfg.CURRICULUM_STAGE_FRACTIONS

# Replay buffers left after an off-policy run: the final one continues training past the
# budget; the best model's allows fine-tuning from it.
KEEP_FINAL_BUFFER = True
KEEP_BEST_BUFFER = False


def main() -> None:
    args = training_options.parse_args(__doc__, ALGORITHMS)
    disable_efficiency_mode()
    if args.torch_threads:
        torch.set_num_threads(int(args.torch_threads))
    run = training_options.resolve(sys.modules[__name__], args)
    run.run_dir.mkdir(parents=True, exist_ok=True)

    hyperparameters = learner_hyperparameters(args)
    config = run_record(run, hyperparameters)
    write_json(run.run_dir / "config.json", config)
    vec_env = make_training_env(run, hyperparameters["gamma"])
    if run.checkpoint is None:
        model = new_model(args, vec_env, hyperparameters)
    else:
        model, buffer_status = resumed_model(run, vec_env, hyperparameters)
        config["resumes"][-1]["replay_buffer"] = buffer_status
        write_json(run.run_dir / "config.json", config)

    started = time.time()
    steps_done = run.checkpoint.steps if run.checkpoint else 0
    model.learn(total_timesteps=args.timesteps - steps_done, reset_num_timesteps=run.checkpoint is None,
                callback=make_callbacks(run), tb_log_name=run.run_dir.name, progress_bar=False)
    model.save(run.run_dir / "final_model.zip")
    vec_env.save(str(run.run_dir / "final_vecnormalize.pkl"))
    vec_env.close()
    if args.algo in OFF_POLICY:
        clean_replay_buffers(run.run_dir, args.algo, KEEP_FINAL_BUFFER, KEEP_BEST_BUFFER)
    config["wall_clock_s"] = time.time() - started
    write_json(run.run_dir / "config.json", config)
    print(f"done in {config['wall_clock_s'] / 3600:.2f} h -> {run.run_dir}")


# ---------------------------------------------------------------------------
# Learner
# ---------------------------------------------------------------------------
def learner_hyperparameters(args) -> Dict:
    if args.algo not in OFF_POLICY:
        return dict(PPO_HYPERPARAMS)
    settings = dict(TD3_HYPERPARAMS if args.algo == "td3" else SAC_HYPERPARAMS,
                    gradient_steps=int(args.gradient_steps or args.num_envs))
    if args.smoke:
        settings.update(SMOKE_REPLAY)
    if args.algo == "tqc":
        settings.update(TQC_HYPERPARAMS)
    return settings


def new_model(args, vec_env, hyperparameters: Dict):
    tensorboard = str(args.runs_dir / "tensorboard")
    if args.init_model:
        if args.algo != "ppo":
            raise SystemExit("--init-model is PPO-only")
        current = {name: value for name, value in PPO_HYPERPARAMS.items()
                   if name not in ("n_steps", "clip_range")}
        return PPO.load(str(args.init_model), env=vec_env, device="cpu", seed=args.seed,
                        tensorboard_log=tensorboard, custom_objects=current)

    critic = "qf" if args.algo in OFF_POLICY else "vf"
    policy_kwargs = {"features_extractor_class": ASVFeaturesExtractor, "activation_fn": nn.ReLU,
                     "net_arch": {"pi": HIDDEN_LAYERS, critic: HIDDEN_LAYERS},
                     **{"tqc": TQC_POLICY, "recurrent_ppo": RECURRENT_PPO_POLICY}.get(args.algo, {})}
    if args.algo == "td3":
        hyperparameters = dict(hyperparameters, action_noise=NormalActionNoise(
            mean=np.zeros(2), sigma=TD3_ACTION_NOISE_SIGMA * np.ones(2)))
    policy = "MultiInputLstmPolicy" if args.algo == "recurrent_ppo" else "MultiInputPolicy"
    return ALGORITHMS[args.algo](policy, vec_env, verbose=1, seed=args.seed, device="cpu",
                                 tensorboard_log=tensorboard, policy_kwargs=policy_kwargs,
                                 **hyperparameters)


def resumed_model(run, vec_env, hyperparameters: Dict):
    """The checkpoint's model with its replay buffer, and what happened to the buffer."""
    args, checkpoint = run.args, run.checkpoint
    model = ALGORITHMS[args.algo].load(str(checkpoint.model), env=vec_env, device="cpu",
                                       tensorboard_log=str(args.runs_dir / "tensorboard"))
    if args.algo not in OFF_POLICY:
        return model, "n/a"

    buffer = None
    if args.replay_buffer == "auto":
        buffer = find_replay_buffer(run.run_dir, args.algo, checkpoint.steps)
    elif args.replay_buffer != "none":
        buffer = Path(args.replay_buffer)
        if not buffer.exists():
            raise SystemExit(f"replay buffer not found: {buffer}")
    if buffer is not None:
        model.load_replay_buffer(str(buffer))
        status = f"restored ({buffer})"
    else:                                      # collect new transitions before updating again
        refill = int(hyperparameters["learning_starts"])
        model.learning_starts = model.num_timesteps + refill
        reason = "not loaded (--replay-buffer none)" if args.replay_buffer == "none" else "missing"
        status = f"{reason} -- refilled {refill:,} steps before updating"
    print(f"[RESUME] replay buffer {status}", flush=True)
    return model, status


# ---------------------------------------------------------------------------
# Environments and callbacks
# ---------------------------------------------------------------------------
def make_training_env(run, gamma: float) -> VecNormalize:
    """The parallel environments, monitored and with the reward normalised."""
    args, checkpoint = run.args, run.checkpoint
    base_seed = 100_000 * (args.seed + 1)
    overlay = baseline_config.overlay_module(run.baseline) if run.baseline else False
    vec_env = SubprocVecEnv([
        make_env(rank, base_seed, stage_at(STAGE_SCHEDULE, 0.0), cfg.VESSEL_RANDOMISATION_SCALE,
                 torch_threads=1 if args.torch_threads else 0,
                 supervisor=args.train_supervisor == "on",
                 low_speed_start_frac=args.low_speed_start_frac,
                 r2_slowdown_test=args.r2_slowdown_test, overlay=overlay)
        for rank in range(args.num_envs)])
    if args.start_pool is not None:
        for rank in range(args.num_envs):
            vec_env.env_method("set_start_pool", str(args.start_pool), args.start_share, args.start_min_stage,
                               args.start_jitter == "on", seed=base_seed + 7_000 + rank, indices=[rank])
        print(f"[HANDBACK] {args.start_share:.0%} of episodes from stage {args.start_min_stage} start "
              f"from {args.start_pool}", flush=True)
    monitor = "monitor.csv" if checkpoint is None else f"resume_{checkpoint.steps}.monitor.csv"
    vec_env = RetryingVecMonitor(vec_env, filename=str(run.run_dir / monitor),
                                 info_keywords=("reached_goal", "collided", "scenario_class"))

    statistics = checkpoint.vecnormalize if checkpoint else args.init_vecnormalize
    if statistics:
        vec_env = VecNormalize.load(str(statistics), vec_env)
        vec_env.training = vec_env.norm_reward = True
        return vec_env
    return VecNormalize(vec_env, norm_obs=False, norm_reward=True, clip_reward=10.0, gamma=gamma)


def make_callbacks(run) -> CallbackList:
    """Curriculum, checkpoints, replay buffer and evaluation."""
    args, resume_steps = run.args, run.checkpoint.steps if run.checkpoint else None
    save_freq = max(args.checkpoint_every // args.num_envs, 1)
    callbacks = [
        ScenarioStageCallback(STAGE_SCHEDULE, args.curriculum_budget or args.timesteps,
                              run.run_dir / "curriculum.json", resume=resume_steps is not None),
        CheckpointCallback(save_freq=save_freq, save_path=str(run.run_dir), name_prefix=args.algo,
                           save_vecnormalize=True)]
    if args.algo in OFF_POLICY:
        callbacks.append(ReplayBufferCheckpoint(run.run_dir, args.algo, save_freq))

    modes = ("off", "on") if args.eval_supervisor == "both" else (args.eval_supervisor,)
    if run.baseline and "overlay" in run.baseline["formulation"]:
        import formulation_v3
        evaluation = FieldEvalCallback(run.run_dir, args.eval_freq, args.eval_freq, modes, args.algo,
                                       args.eval_per_class, coupled_set=formulation_v3.field_development_set,
                                       resume_from=resume_steps)
    else:
        evaluation = FormulationEvalCallback(run.run_dir, args.eval_freq, args.eval_per_class,
                                             supervisor_modes=modes, resume_from=resume_steps, algo=args.algo)
    evaluation.extra_evals = [step for step in args.extra_evals if step > (resume_steps or -1)]
    return CallbackList([*callbacks, evaluation])


# ---------------------------------------------------------------------------
# The run's record
# ---------------------------------------------------------------------------
def formulation_switches() -> Dict:
    """The settings of the reward and scenario draw that a resumed run must share."""
    return {"R2_SLOWDOWN_TEST": cfg.R2_SLOWDOWN_TEST,
            "CROSSING_PORT_SHARE_TRAINING": cfg.CROSSING_PORT_SHARE_TRAINING,
            "V_HOLD_GROWS": cfg.V_HOLD_GROWS,
            "V_PORT_HEADING_DEAD_DEG": cfg.V_PORT_HEADING_DEAD_DEG,
            "V_PORT_LATCHED_RHO": cfg.V_PORT_LATCHED_RHO,
            "V_PORT_HEADING_NEEDS_ADMISSIBLE": cfg.V_PORT_HEADING_NEEDS_ADMISSIBLE,
            "STAGE3_WEIGHTS": cfg.CURRICULUM_STAGES[3].get("weights"),
            "DEFAULT_GEOMETRY_MODE": cfg.DEFAULT_GEOMETRY_MODE,
            "OBSERVATION_SCHEMA_VERSION": cfg.OBSERVATION_SCHEMA_VERSION}


RECORDED_CONSTANTS = (
    "UPDATE_RATE", "CRUISE_RPM", "U_NOM", "MAX_EPISODE_STEPS", "VESSEL_RANDOMISATION_SCALE",
    "BOUNDARY_POSE_NOISE_XY", "BOUNDARY_POSE_NOISE_HEADING_DEG", "EGO_SPEED_NOISE", "ESTOP_TRIGGER",
    "R_ESTOP", "RUDDER_COMMAND_LIMIT", "MOTION_CLASSIFIER", "PF_OVERSPEED_TOL", "PF_OVERSPEED_SPAN")


def run_record(run, hyperparameters: Dict) -> Dict:
    """`config.json`: everything needed to repeat the run.  A resume keeps the first record
    and adds an entry to `resumes`."""
    args, baseline = run.args, run.baseline
    if run.checkpoint is not None:
        config = dict(run.checkpoint.config)
        entry = {"from_steps": run.checkpoint.steps, "at": time.strftime("%Y-%m-%d %H:%M:%S"),
                 "replay_buffer": "pending"}
        config.setdefault("resumes", []).append(entry)
        if args.extend_to:
            entry["extended_from"] = config.get("timesteps")
            config.update(timesteps=args.timesteps, curriculum_budget=args.curriculum_budget)
        return config
    return {
        "algorithm": ALGORITHMS[args.algo].__name__, "seed": args.seed, "timesteps": args.timesteps,
        "algo": args.algo, "num_envs": args.num_envs, "hyperparameters": hyperparameters,
        "torch_threads": args.torch_threads, "fixed_stage": args.fixed_stage,
        "train_supervisor": args.train_supervisor, "eval_supervisor": args.eval_supervisor,
        "eval_supervisor_override": args.eval_safety_override,
        "low_speed_start_frac": args.low_speed_start_frac,
        "eval_freq": args.eval_freq, "eval_per_class": args.eval_per_class,
        "curriculum_budget": args.curriculum_budget, "extra_evals": args.extra_evals,
        "r2_slowdown_test": cfg.R2_SLOWDOWN_TEST,
        "switches": formulation_switches(),
        "platform": platform_record(),
        "baseline_config": (None if baseline is None else
                            {"id": baseline["id"], "path": str(args.config),
                             "formulation_digest": baseline["formulation_digest"]}),
        "observation_schema": cfg.OBSERVATION_SCHEMA_VERSION,
        "observation_dim": sum(int(np.prod(box.shape)) for box in observation_space().spaces.values()),
        "init_model": str(args.init_model) if args.init_model else None,
        "handback_starts": (None if args.start_pool is None else
                            {"pool": str(args.start_pool), "share": args.start_share,
                             "min_stage": args.start_min_stage, "jitter": args.start_jitter == "on"}),
        "policy": {"features_extractor": "ASVFeaturesExtractor",
                   "net_arch": {"pi": HIDDEN_LAYERS, "vf": HIDDEN_LAYERS}, "activation": "ReLU"},
        "reward_normalisation": "VecNormalize(norm_obs=False, norm_reward=True, clip_reward=10)",
        "scenario_schedule": STAGE_SCHEDULE, "propulsion_stage": PROPULSION_STAGE,
        "rpm_stage_params": curriculum.stage_params(PROPULSION_STAGE),
        "constants": {name: getattr(cfg, name) for name in RECORDED_CONSTANTS},
    }


if __name__ == "__main__":
    multiprocessing.freeze_support()
    main()
