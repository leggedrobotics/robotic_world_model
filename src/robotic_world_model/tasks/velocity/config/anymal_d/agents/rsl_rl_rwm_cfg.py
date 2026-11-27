# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""RSL-RL robotic world model configurations for ANYmal-D velocity tracking."""

from isaaclab.utils import configclass

from isaaclab_rl.rsl_rl import RslRlMLPModelCfg

from robotic_world_model.assets import ROBOTIC_WORLD_MODEL_ASSETS_DIR
from robotic_world_model.rsl_rl import (
    RslRlMbpoPpoAlgorithmCfg,
    RslRlMbpoPpoRunnerCfg,
    RslRlRecurrentDynamicsCfg,
    RslRlRecurrentWorldModelCfg,
)
from robotic_world_model.tasks.velocity.rwm_cfg import VelocityTrackingTaskCfg

# Normalization statistics of the base linear velocity [m/s], base angular velocity [rad/s], projected gravity,
# joint positions [rad], joint velocities [rad/s] and joint efforts [N*m], with the joints ordered as
# LF, LH, RF, RH for each of HAA, HFE and KFE.
STATE_MEAN = (
    [0.0, 0.0, 0.0]
    + [0.0, 0.0, 0.0]
    + [0.0, 0.0, -1.0]
    + [0.0] * 12
    + [0.0] * 12
    + [-2.0, -2.0, 2.0, 2.0, -6.0, 8.0, -6.0, 8.0, 12.0, -12.0, 12.0, -12.0]
)
STATE_STD = (
    [0.5, 0.5, 0.1]
    + [0.3, 0.3, 0.5]
    + [0.02, 0.02, 0.04]
    + [0.15] * 12
    + [1.0, 1.0, 1.0, 1.0, 1.5, 1.5, 1.5, 1.5, 2.5, 2.5, 2.5, 2.5]
    + [15.0] * 12
)


@configclass
class AnymalDFlatWorldModelRunnerCfg(RslRlMbpoPpoRunnerCfg):
    """Phase 1: PPO on simulator rollouts, with the world model fitted to their experience. Nothing is imagined."""

    num_steps_per_env = 24
    max_iterations = 2000
    save_interval = 50
    experiment_name = "anymal_d_flat"
    run_name = "world_model"
    obs_groups = {
        "actor": ["policy"],
        "critic": ["policy"],
        "state": ["state"],
        "goal": ["goal"],
        "labels": ["labels"],
    }
    actor = RslRlMLPModelCfg(
        hidden_dims=[128, 128, 128],
        activation="elu",
        obs_normalization=False,
        distribution_cfg=RslRlMLPModelCfg.GaussianDistributionCfg(init_std=1.0),
    )
    critic = RslRlMLPModelCfg(
        hidden_dims=[128, 128, 128],
        activation="elu",
        obs_normalization=False,
    )
    algorithm = RslRlMbpoPpoAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.005,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=1.0e-3,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
        task_cfg=VelocityTrackingTaskCfg(),
        world_model_cfg=RslRlRecurrentDynamicsCfg(
            model=RslRlRecurrentWorldModelCfg(state_mean=STATE_MEAN, state_std=STATE_STD),
            history_length=32,
            window_length=8,
            label_lookahead=64,
            num_updates=20,
            batch_size=5000,
            replay_buffer_capacity=1000 * 4096,
        ),
    )


@configclass
class AnymalDFlatImaginationRunnerCfg(AnymalDFlatWorldModelRunnerCfg):
    """Phase 2: MBPO-PPO mostly on imagined rollouts, with the world model updated on the simulator experience.

    A checkpoint given to the run provides the world model. The policy is trained from scratch unless ``load_policy``
    is enabled.
    """

    run_name = "imagination"

    def __post_init__(self):
        super().__post_init__()

        self.algorithm.num_imagined_envs = 8192
        self.algorithm.horizon = 24
        self.algorithm.max_imagined_episode_length = 64
        self.algorithm.load_policy = False


@configclass
class AnymalDFlatVisualizeRunnerCfg(AnymalDFlatWorldModelRunnerCfg):
    """Policy and world model of a checkpoint for the visualization of the predictions next to the simulation."""

    class_name = "robotic_world_model.rsl_rl:VisualizeRunner"
    run_name = "visualize"


@configclass
class AnymalDFlatOfflineRunnerCfg(AnymalDFlatImaginationRunnerCfg):
    """Policy optimization on a recorded dataset with a fixed world model ensemble, without a simulator.

    The policy is trained as in phase 2, on imagined rollouts only. They start from the states of the dataset, and
    their rewards are penalized with the epistemic uncertainty of the ensemble.
    """

    max_iterations = 8000
    run_name = "offline"

    dataset_path: str = str(ROBOTIC_WORLD_MODEL_ASSETS_DIR / "anymal_d" / "state_action_data_0.csv")
    """CSV file or directory of CSV files with one recorded step per row."""

    num_dataset_envs: int = 100
    """Number of dataset segments replayed in parallel."""

    def __post_init__(self):
        super().__post_init__()

        self.obs_groups["prev_action"] = ["prev_action"]
        self.algorithm.uncertainty_penalty_weight = -0.02
        self.algorithm.use_real_rollouts = False
        self.algorithm.world_model_cfg.model.ensemble_size = 5
        self.algorithm.world_model_cfg.num_updates = 0
        self.algorithm.world_model_cfg.replay_buffer_capacity = 10000
        # The dataset covers a narrower range of states than the experience of a run with a simulator
        self.algorithm.world_model_cfg.state_bound_margin = 5.0
        # With the short imagined episodes of phase 2, the resulting policy falls more often
        self.algorithm.max_imagined_episode_length = 256
