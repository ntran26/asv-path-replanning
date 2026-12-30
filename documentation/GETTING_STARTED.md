# Getting started

From a fresh copy of the repository to a policy steering the simulated vessel, then the bench run of the
field bridge. The commands were checked on Windows with Python 3.12, on 24 December 2026.

## 1. Install

From the repository folder:

```bash
pip install -r asv-lidar/static_dynamic_obstacles/requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
```

No virtual environment is needed. A graphics card is not used.

## 2. Check the installation

```bash
cd asv-lidar/static_dynamic_obstacles
```

```bash
python src/baseline_config.py --check
```

Expected: `code matches baseline-v2`, the values the code holds before a run adds the baseline-v3 overlay.

```bash
python -m pytest -q tests/test_cpa_cri.py tests/test_tracking.py
```

Expected: `58 passed`.

## 3. Watch the trained policy

```bash
python src/test_asv.py easy_1
```

A window shows one head-on encounter. With `--headless` only the result is printed:

```text
easy_1                 head_on          goal                   49 steps (24.5 s), return     13.8
```

Loading the policy prints the warning `Could not deserialize object lr_schedule`. It concerns training
only and can be ignored.

The learner, seed and other choices are set in the CONFIG section at the top of the script; an option in the
command (`--algo ppo`) replaces one for that run. Other scenarios: `medium_1` … `hard_5`, or any episode of the test set, such as `BAS-CR-CV-003`.

## 4. Drive the vessel by hand

```bash
python src/play.py
```

The panel beside the map shows the observation, the encounter and every reward term, which makes this the
quickest way to see what the policy sees.

## 5. Use the environment in a script

```python
import sys
sys.path.insert(0, "src")

from env import ASVLidarEnv

env = ASVLidarEnv(render_mode=None)
obs, info = env.reset(seed=1)
print({branch: values.shape for branch, values in obs.items()})

done = False
while not done:
    obs, reward, terminated, truncated, info = env.step([0.0, 0.0])     # rudder amidships, cruise speed
    done = terminated or truncated
env.close()
```

It prints the six branches of the observation, 70 values in total:

```text
{'lidar': (27,), 'boundary': (7,), 'ego': (3,), 'path': (3,), 'target': (16,), 'context': (14,)}
```

## 6. Run the field bridge on the bench

No vessel is needed: one program plays a saved log, the other decides on it and sends nothing. From
`asv-lidar/field_deployment/DYNAMIC`, in one terminal:

```bash
python fake_vessel_replay.py --log 2026-07-03/1.log --port 15050 --bind-ip 127.0.0.1
```

In a second terminal:

```bash
python udp_live_p3.py --server-ip 127.0.0.1 --server-port 15050 --local-port 15000 --layout L1 --pose-map july --no-send --run-id demo
```

The operator panel opens, and the logs go to `p3_runs/demo/`. Ports 15000 and 15050 are for the bench;
5000 and 5050 belong to the vessel. `--pose-map july` is needed for logs recorded before November 2026.

## 7. Where to go next

| Aim | Read |
| --- | --- |
| Understand the policy | the [reading order](README.md#reading-order) |
| Find a function | the [index](INDEX.md) |
| Change a constant | [rl_policy_constants.md](rl_policy_constants.md) |
| Change the reward | [rl_policy_reward.md](rl_policy_reward.md) |
| Train a policy | [rl_policy_training.md](rl_policy_training.md) and `asv-lidar/static_dynamic_obstacles/TRAINING_GUIDE.md` |
| Go on the water | [field_trials_bridge.md](field_trials_bridge.md) and `asv-lidar/field_deployment/DYNAMIC/README_P3_BRIDGE.md` |
