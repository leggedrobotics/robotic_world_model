# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Typed configuration for model-based learning with a robotic world model."""

from dataclasses import MISSING

from isaaclab.utils import configclass

from isaaclab_rl.rsl_rl import RslRlOnPolicyRunnerCfg, RslRlPpoAlgorithmCfg


@configclass
class RslRlRwmTaskCfg:
    """Task-owned imagined observations, rewards and terminations."""

    class_name: str = MISSING
    """The task class resolved by RSL-RL."""


@configclass
class RslRlRecurrentWorldModelCfg:
    """Recurrent ensemble predictions of the next state and optional event labels."""

    class_name: str = "RecurrentWorldModel"
    """The world-model class resolved by RSL-RL."""

    ensemble_size: int = 1
    """Number of prediction heads whose disagreement measures the epistemic uncertainty."""

    rnn_type: str = "gru"
    """Type of the recurrent networks, ``"gru"`` or ``"lstm"``."""

    rnn_hidden_dim: int = 256
    """Hidden width of the recurrent networks."""

    rnn_num_layers: int = 2
    """Number of layers of the recurrent networks."""

    hidden_dims: tuple[int, ...] = (128,)
    """Hidden widths of the state mean and standard deviation heads."""

    label_hidden_dims: tuple[int, ...] = (128,)
    """Hidden widths of the event-label heads."""

    activation: str = "relu"
    """Activation of the heads."""

    state_mean: list[float] | None = None
    """Mean of each state dimension used to normalize the states. None uses zero."""

    state_std: list[float] | None = None
    """Standard deviation of each state dimension used to normalize the states. None uses one."""

    action_mean: list[float] | None = None
    """Mean of each action dimension used to normalize the actions. None uses zero."""

    action_std: list[float] | None = None
    """Standard deviation of each action dimension used to normalize the actions. None uses one."""


@configclass
class RslRlRecurrentDynamicsCfg:
    """Replay and training settings for the learned recurrent dynamics."""

    model: RslRlRecurrentWorldModelCfg = RslRlRecurrentWorldModelCfg()
    """Predictor trained on physical transitions."""

    history_length: int = 32
    """Number of steps that condition a prediction."""

    window_length: int = 8
    """Autoregressive dynamics fitting horizon."""

    label_lookahead: int = 1
    """Number of steps, starting at the predicted one, whose labels the task turns into the label targets of a step.
    Above one, the task implements ``label_targets``."""

    num_warmup_iterations: int = 0
    """Learner iterations of a run fitting only dynamics."""

    num_updates: int = 20
    """Dynamics optimizer steps per learner iteration. Zero keeps the dynamics fixed."""

    batch_size: int = 5000
    """Replay windows per ensemble member and dynamics optimizer step."""

    loss_weights: dict[str, float] = {"state": 1.0, "bound": 1.0, "label": 1.0}
    """Weights of the state, standard-deviation bound and event-label losses."""

    state_bound_margin: float | None = 0.5
    """Fraction of the range of the replayed states by which an imagined state may leave that range before its
    rollout terminates. None never terminates a rollout for leaving the range."""

    replay_buffer_capacity: int = 1_000_000
    """Replay capacity in transitions across all environments."""

    max_replay_memory_fraction: float | None = None
    """Optional fraction of free CUDA memory available to replay at first insertion."""

    num_eval_trajectories: int = 100
    """Replayed action sequences along which autoregressive forecasts are evaluated."""

    eval_trajectory_length: int = 400
    """Number of steps of the evaluated forecasts."""

    eval_interval: int = 50
    """Learner iterations between forecast evaluations."""

    load_path: str | None = None
    """Checkpoint from which the world model is initialized. A checkpoint given to the run then does not provide the
    world model."""


@configclass
class RslRlMbpoPpoAlgorithmCfg(RslRlPpoAlgorithmCfg):
    """PPO updates on simulated rollouts and on rollouts imagined with learned dynamics."""

    class_name: str = "MBPOPPO"
    """The algorithm class resolved by RSL-RL."""

    task_cfg: RslRlRwmTaskCfg = MISSING
    """Imagined task configured by the environment owner."""

    world_model_cfg: RslRlRecurrentDynamicsCfg = RslRlRecurrentDynamicsCfg()
    """Learned dynamics configuration."""

    num_imagined_envs: int = 0
    """Number of imagined environments. Zero disables imagination."""

    horizon: int = 24
    """Number of imagined policy steps per learner iteration."""

    max_imagined_episode_length: int = 256
    """Number of steps after which an imagined episode restarts from replay."""

    uncertainty_penalty_weight: float = 0.0
    """Weight of the epistemic uncertainty added to the reward of each imagined step."""

    use_real_rollouts: bool = True
    """Whether the policy is also updated on the simulated rollouts."""

    world_model_learning_rate: float = 1.0e-3
    """Learning rate of the world model."""

    world_model_weight_decay: float = 0.0
    """Weight decay of the world model."""

    load_policy: bool = True
    """Whether a checkpoint given to the run also provides the policy and its training state. False trains the policy
    from scratch."""

    load_world_model: bool = True
    """Whether a checkpoint given to the run also provides the world model. A world model with its own ``load_path``
    is never taken from that checkpoint, and False fits the world model from scratch."""


@configclass
class RslRlMbpoPpoRunnerCfg(RslRlOnPolicyRunnerCfg):
    """On-policy runner with the physical successors of finished episodes."""

    compute_final_obs: bool = True
    """Record the observations before resets as the successors of finished episodes."""

    algorithm: RslRlMbpoPpoAlgorithmCfg = MISSING
    """MBPO-PPO learning, task and replay configuration."""
