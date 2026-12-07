# Robotic World Model

[![Isaac Lab](https://img.shields.io/badge/IsaacLab-3.1.0-silver)](https://isaac-sim.github.io/IsaacLab)
[![IsaacSim](https://img.shields.io/badge/IsaacSim-6.2.0%20(optional)-silver.svg)](https://docs.isaacsim.omniverse.nvidia.com/latest/index.html)
[![Python](https://img.shields.io/badge/python-3.12-blue.svg)](https://docs.python.org/3/whatsnew/3.12.html)
[![Linux platform](https://img.shields.io/badge/platform-linux--64-orange.svg)](https://releases.ubuntu.com/22.04/)
[![pre-commit](https://img.shields.io/badge/pre--commit-enabled-brightgreen?logo=pre-commit&logoColor=white)](https://pre-commit.com/)
[![License](https://img.shields.io/badge/license-BSD--3-yellow.svg)](https://opensource.org/licenses/BSD-3-Clause)

Model-based reinforcement learning for legged locomotion with [Isaac Lab](https://github.com/isaac-sim/IsaacLab) and
[RSL-RL](https://github.com/leggedrobotics/rsl_rl). A recurrent world model learns the dynamics of the robot, and the
policy is optimized with PPO on rollouts imagined by that model.

<table>
  <tr>
    <th width="48%">Robotic World Model (RWM)</th>
    <th width="52%">Uncertainty-Aware Robotic World Model (RWM-U)</th>
  </tr>
  <tr>
    <td align="center" valign="top">
      <img src="docs/rwm.jpg" alt="Imagined rollouts of RWM, the simulated ground truth and the hardware deployment over time">
      <br>
      <sub>From the paper: imagination, ground truth and hardware deployment.</sub>
    </td>
    <td align="center" valign="top">
      <img src="docs/rwm_u.jpg" alt="Hardware deployment of policies learned offline with RWM-U for different uncertainty penalties">
      <br>
      <sub>From the paper: hardware deployment of policies learned offline.</sub>
    </td>
  </tr>
  <tr>
    <td valign="top">
      <b>Online.</b> The world model is learned from the interaction of the robot, and the policy is optimized on
      its rollouts together with imagined ones (MBPO-PPO).
    </td>
    <td valign="top">
      <b>Offline.</b> The imagined rewards are penalized with the epistemic uncertainty of a world model ensemble, and
      the policy is optimized from a fixed dataset without any interaction (MOPO-PPO).
    </td>
  </tr>
  <tr>
    <td align="center">
      <a href="https://arxiv.org/abs/2501.10100">Paper</a> ·
      <a href="https://sites.google.com/view/roboticworldmodel">Project page</a>
    </td>
    <td align="center">
      <a href="https://arxiv.org/abs/2504.16680">Paper</a> ·
      <a href="https://sites.google.com/view/uncertainty-aware-rwm">Project page</a>
    </td>
  </tr>
</table>

## News

- **2026-12-07:** Released v2.0 for Isaac Lab 3.1 and RSL-RL 6. The version for Isaac Lab 2.2 is tagged v1.0 and kept
  on the `legacy` branch.
- **2025-11-24:** Initial release.

## Overview

The two methods differ in where the world model gets its data. The grey tags name the code that implements each
step:

![Method cards of RWM and RWM-U with the classes, functions and settings that implement each step](docs/method_cards.svg)

The learning algorithm (`MBPOPPO` and `RecurrentDynamics`) lives in `rsl_rl_rwm`, a fork of RSL-RL. This project holds
the Isaac Lab tasks, the imagined task and the configurations for ANYmal D and Unitree G1. It registers three tasks
per robot, where `<Robot>` is `AnymalD` or `G1`:

| Task | Purpose |
|---|---|
| `RoboticWorldModel-Velocity-Flat-<Robot>-WorldModel` | Phase 1: PPO on flat terrain with 4096 simulated robots; the world model is fitted to their experience. |
| `RoboticWorldModel-Velocity-Flat-<Robot>-Imagination` | Phase 2: MBPO-PPO mostly on imagined rollouts; the world model keeps being updated on simulator experience. |
| `RoboticWorldModel-Velocity-Flat-<Robot>-Visualize` | Simulated robots next to the autoregressive predictions of the world model. |

The commands outside the robot subsections use ANYmal D. For Unitree G1, replace `AnymalD` with `G1` and `anymal_d`
with `g1`.

## Installation

Clone this project and `rsl_rl_rwm` next to a source checkout of the `main` branch of Isaac Lab:

```
<workspace>/IsaacLab
<workspace>/rsl_rl_rwm
<workspace>/robotic_world_model
```

This version was tested with commit `b394817` of Isaac Lab.

Install [uv](https://docs.astral.sh/uv/getting-started/installation/), then create the project environment. The default
environment uses the Newton backend and does not install Isaac Sim:

```bash
uv sync
```

`pyproject.toml` refers to the Isaac Lab and RSL-RL checkouts with editable relative paths; update
`[tool.uv.sources]` if a directory moves. It also repeats the dependency overrides of Isaac Lab, e.g. the Newton
revision, which have to follow `[tool.uv]` of Isaac Lab's `pyproject.toml` when another commit of Isaac Lab changes
them. The project forwards every optional extra of Isaac Lab, e.g. `uv run --extra isaacsim ...` for PhysX.

The dataset and the provided checkpoints are stored with [Git LFS](https://git-lfs.com); fetch them with
`git lfs pull`.

## Online learning

Online learning has two phases:

- **Phase 1, world model:** 4096 simulated robots. The policy is trained with plain PPO on simulator rollouts, and
  the world model is fitted to their experience. Nothing is imagined.
- **Phase 2, imagination:** the policy is trained on rollouts imagined by the world model, which keeps being
  updated on the experience of **only a single or a few** simulated robots.

Phase 2 takes the world model of a phase 1 checkpoint, e.g. the provided `world_model.pt` of the robot. The policy
is trained from scratch, and the replay buffer keeps all simulator experience of the run.

### ANYmal D

The tasks take the robot, rewards, commands and events of Isaac Lab's `Isaac-Velocity-Flat-AnymalD` unchanged.

Phase 2 runs only 10 simulated robots (`scene.num_envs = 10` of `AnymalDFlatImaginationEnvCfg`).

Run phase 1 and phase 2:

```bash
uv run isaaclab train --rl_library rsl_rl --task RoboticWorldModel-Velocity-Flat-AnymalD-WorldModel
uv run isaaclab train --rl_library rsl_rl --task RoboticWorldModel-Velocity-Flat-AnymalD-Imagination \
    --checkpoint src/robotic_world_model/assets/data/anymal_d/world_model.pt
```

### Unitree G1

The tasks take the robot, rewards, commands and events of Isaac Lab's `Isaac-Velocity-Flat-G1` unchanged.

Phase 2 runs only a single simulated robot (`scene.num_envs = 1` of `G1FlatImaginationEnvCfg`), with a smaller entropy
bonus than phase 1 (`entropy_coef = 0.002`).

Run phase 1 and phase 2:

```bash
uv run isaaclab train --rl_library rsl_rl --task RoboticWorldModel-Velocity-Flat-G1-WorldModel
uv run isaaclab train --rl_library rsl_rl --task RoboticWorldModel-Velocity-Flat-G1-Imagination \
    --checkpoint src/robotic_world_model/assets/data/g1/world_model.pt
```

Phase 1 needs `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` on a GPU with 24 GB of memory, which keeps the
memory reserved by PyTorch close to what it uses. The Docker and cluster setups export it; export it as well when
running with `uv run` directly.

### Policy and world model sources

The policy and the world model of phase 2 can also start from other sources. Phase 2 loads the policy and its
training state from a checkpoint only with `agent.algorithm.load_policy=true`, which is also how a phase 2 run is
resumed:

| Policy | World model | Arguments |
|---|---|---|
| From scratch | Checkpoint | `--checkpoint <checkpoint>` |
| Checkpoint | Same checkpoint | `--checkpoint <checkpoint> agent.algorithm.load_policy=true` |
| Checkpoint | Another checkpoint | `--checkpoint <checkpoint> agent.algorithm.load_policy=true agent.algorithm.world_model_cfg.load_path=<checkpoint>` |
| Checkpoint | From scratch | `--checkpoint <checkpoint> agent.algorithm.load_policy=true agent.algorithm.load_world_model=false` |

### Play and visualization

Play a policy in simulation, or score it with `--evaluate`. The `rsl_rl_ppo_cfg_entry_point` agent loads only the
policy of a checkpoint:

```bash
uv run isaaclab play --rl_library rsl_rl --task RoboticWorldModel-Velocity-Flat-AnymalD-WorldModel \
    --agent rsl_rl_ppo_cfg_entry_point --checkpoint <checkpoint> [--evaluate]
```

Compare the simulation with the autoregressive predictions of the world model. The environments form pairs of a
simulated robot and a robot that shows the predictions. The predicted robot follows the simulated one for
`history_length` steps after every reset and then continues on its own predictions:

```bash
uv run isaaclab play --rl_library rsl_rl --task RoboticWorldModel-Velocity-Flat-AnymalD-Visualize \
    --checkpoint logs/rsl_rl/anymal_d_flat/<run>_world_model/model_<iteration>.pt --viz newton
```

The tasks default to the Newton backend. Append `physics=physx` to simulate with PhysX instead. Add `--video` to
record a clip without a viewer, which needs the `video` extra of Isaac Lab.

## Offline learning

Offline learning optimizes a policy without a simulator, from a recorded dataset and a frozen world model ensemble of
five members. The policy is trained from scratch with the settings of phase 2, on imagined rollouts only. The
rollouts start from the states of the dataset, and the reward of every imagined step is penalized with the
disagreement of the ensemble members, weighted by `uncertainty_penalty_weight`. Score the policy in simulation with
the play command above.

The ensemble itself comes from phase 1, i.e. from simulation; only the policy optimization is offline. To fit an
ensemble yourself, run phase 1 with five members. A batch of 2000 forecast windows per member fits a GPU with 24 GB
of memory.

The provided dataset of each robot, `state_action_data_0.csv`, holds 10000 steps of one robot under a phase 1
policy, recorded with Newton. Each row holds the physical state, the action that led to it, and the contact and
termination labels observed with it. Override the dataset with `agent.dataset_path=<csv or directory>`.

Offline learning can also continue a policy: `--checkpoint <checkpoint> agent.algorithm.load_policy=true` of
`scripts/train_offline.py` loads the policy of a checkpoint as in phase 2, while the world model still comes from
`load_path`.

### ANYmal D

Optimize the policy with the provided ensemble, or fit an ensemble:

```bash
uv run isaaclab -p scripts/train_offline.py \
    agent.algorithm.world_model_cfg.load_path=src/robotic_world_model/assets/data/anymal_d/world_model_ensemble.pt
uv run isaaclab train --rl_library rsl_rl --task RoboticWorldModel-Velocity-Flat-AnymalD-WorldModel \
    agent.algorithm.world_model_cfg.model.ensemble_size=5 agent.algorithm.world_model_cfg.batch_size=2000
```

The settings that differ from phase 2:

- **Iterations:** 8000.
- **Penalty:** `uncertainty_penalty_weight = -0.02`.
- **Limit on the imagined states:** they may leave the range of the dataset states by five times that range
  (`state_bound_margin = 5.0`), as the dataset covers a narrower range of states than the experience of a run with
  a simulator.
- **Imagined episodes:** they last up to 256 steps (`max_imagined_episode_length = 256`).

### Unitree G1

Optimize the policy with the provided ensemble, or fit an ensemble:

```bash
uv run isaaclab -p scripts/train_offline.py --task RoboticWorldModel-Velocity-Flat-G1-Imagination \
    agent.algorithm.world_model_cfg.load_path=src/robotic_world_model/assets/data/g1/world_model_ensemble.pt
uv run isaaclab train --rl_library rsl_rl --task RoboticWorldModel-Velocity-Flat-G1-WorldModel \
    agent.algorithm.world_model_cfg.model.ensemble_size=5 agent.algorithm.world_model_cfg.batch_size=2000
```

The settings that differ from phase 2:

- **Iterations:** 5000.
- **Penalty:** `uncertainty_penalty_weight = -0.001`.
- **Limit on the imagined states:** they may leave the range of the dataset states by half that range
  (`state_bound_margin = 0.5`, the default).
- **Action noise and entropy bonus:** those of phase 1 (`init_std = 1.0`, `entropy_coef = 0.008`).
- **Imagined commands:** they change every 5 to 6 s (`command_resampling_time_range = (5.0, 6.0)`), i.e. once at the
  start of an imagined episode.

## Configuration

The paths are relative to `src/robotic_world_model`:

- `tasks/velocity/config/<robot>/flat_env_cfg.py` defines the observation groups of the world model: `state` (input
  and output of the model), `goal` (velocity command) and `labels` (contact events and termination).
- `tasks/velocity/rwm.py` computes the observations, rewards and terminations of imagined states from the
  configuration of the environment.
- `tasks/velocity/config/<robot>/agents/rsl_rl_rwm_cfg.py` holds the world model, replay and imagination settings,
  e.g. `ensemble_size`, `history_length`, `window_length`, `num_imagined_envs` and `uncertainty_penalty_weight`.
  `label_lookahead` is the number of following steps within which a base contact makes a step terminal for the world
  model.

## Provided checkpoints

`src/robotic_world_model/assets/data/anymal_d` and `src/robotic_world_model/assets/data/g1` each hold two phase 1
checkpoints trained with the Newton backend, so phase 2 and offline learning can run without phase 1. Each
checkpoint also contains the PPO policy of its run.

| Checkpoint | World model | Use |
|---|---|---|
| `world_model.pt` | Single model | Phase 2 of online learning |
| `world_model_ensemble.pt` | Ensemble of five members | Offline learning |

## Docker

`docker/` extends the Isaac Lab image with this project and the RSL-RL checkout. Build the Isaac Lab image and the
project image:

```bash
python3 ../IsaacLab/docker/container.py build base
docker compose --file docker/docker-compose.yaml --env-file docker/.env.base build
```

Start the container and open a shell in it. The project and `rsl_rl_rwm` are mounted from the host, so the container
runs the code of the two checkouts and writes its logs to `logs/` in the project directory:

```bash
docker compose --file docker/docker-compose.yaml --env-file docker/.env.base up --detach
docker exec --interactive --tty isaac-lab-rwm bash
```

Inside the container, the commands of this document use the environment of the image. Replace `uv run isaaclab`
with `uv run --project $ISAACLAB_PATH --no-sync isaaclab`:

```bash
uv run --project $ISAACLAB_PATH --no-sync isaaclab train --rl_library rsl_rl \
    --task RoboticWorldModel-Velocity-Flat-AnymalD-WorldModel
```

Stop the container with `docker compose --file docker/docker-compose.yaml --env-file docker/.env.base down`.

## Cluster

`docker/cluster` runs the project image on a SLURM cluster with Apptainer, following the
[Isaac Lab cluster guide](https://isaac-sim.github.io/IsaacLab/main/source/features/hpc_clusters.html).
Set the cluster paths in `docker/cluster/.env.cluster` and the job resources in `docker/cluster/submit_job_slurm.sh`,
build the project image as described under [Docker](#docker), then:

```bash
# export the image to the cluster
./docker/cluster/cluster_interface.sh push
# submit a job with the arguments of the isaaclab command
./docker/cluster/cluster_interface.sh job train --rl_library rsl_rl --task RoboticWorldModel-Velocity-Flat-AnymalD-WorldModel
```

Jobs run the synced code of this project and of `rsl_rl_rwm`, so the image only has to be rebuilt when Isaac Lab or
its dependencies change. Logs are written to `logs/` in the project directory on the cluster, and checkpoints are
addressed inside the container as `/workspace/robotic_world_model/logs/...`.

## Citation

```bibtex
@article{li2025robotic,
  title={Robotic World Model: A Neural Network Simulator for Robust Policy Optimization in Robotics},
  author={Li, Chenhao and Krause, Andreas and Hutter, Marco},
  journal={arXiv preprint arXiv:2501.10100},
  year={2025}
}
@article{li2025uncertainty,
  title={Uncertainty-Aware Robotic World Model Makes Offline Model-Based Reinforcement Learning Work on Real Robots},
  author={Li, Chenhao and Krause, Andreas and Hutter, Marco},
  journal={arXiv preprint arXiv:2504.16680},
  year={2025}
}
```
