# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""RSL-RL robotic world model configurations for Unitree G1 velocity tracking."""

from isaaclab.utils import configclass
from isaaclab.utils.string import resolve_matching_names_values

from isaaclab_rl.rsl_rl import RslRlMLPModelCfg

from robotic_world_model.assets import ROBOTIC_WORLD_MODEL_ASSETS_DIR
from robotic_world_model.rsl_rl import (
    RslRlMbpoPpoAlgorithmCfg,
    RslRlMbpoPpoRunnerCfg,
    RslRlRecurrentDynamicsCfg,
    RslRlRecurrentWorldModelCfg,
)
from robotic_world_model.tasks.velocity.rwm_cfg import VelocityTrackingTaskCfg

# Joints in the order of the state.
JOINT_NAMES = [
    "left_hip_pitch_joint",
    "right_hip_pitch_joint",
    "torso_joint",
    "left_hip_roll_joint",
    "right_hip_roll_joint",
    "left_shoulder_pitch_joint",
    "right_shoulder_pitch_joint",
    "left_hip_yaw_joint",
    "right_hip_yaw_joint",
    "left_shoulder_roll_joint",
    "right_shoulder_roll_joint",
    "left_knee_joint",
    "right_knee_joint",
    "left_shoulder_yaw_joint",
    "right_shoulder_yaw_joint",
    "left_ankle_pitch_joint",
    "right_ankle_pitch_joint",
    "left_elbow_pitch_joint",
    "right_elbow_pitch_joint",
    "left_ankle_roll_joint",
    "right_ankle_roll_joint",
    "left_elbow_roll_joint",
    "right_elbow_roll_joint",
    "left_five_joint",
    "left_three_joint",
    "left_zero_joint",
    "right_five_joint",
    "right_three_joint",
    "right_zero_joint",
    "left_six_joint",
    "left_four_joint",
    "left_one_joint",
    "right_six_joint",
    "right_four_joint",
    "right_one_joint",
    "left_two_joint",
    "right_two_joint",
]

# Soft position limits [rad] of the joints with a limit reward, relative to their default positions.
SOFT_JOINT_POS_LIMITS = {".*_ankle_pitch_joint": (-0.38, 0.89), ".*_ankle_roll_joint": (-0.24, 0.24)}


def _joint_values(default: float, values: dict[str, float]) -> list[float]:
    """Return one value per joint: the value of the joint name expression that matches it, or the default."""
    result = [default] * len(JOINT_NAMES)
    for index, _, value in zip(*resolve_matching_names_values(values, JOINT_NAMES), strict=True):
        result[index] = value
    return result


# Normalization statistics of the base linear velocity [m/s], base angular velocity [rad/s], projected gravity,
# joint positions [rad], joint velocities [rad/s], joint efforts [N*m] and feet speeds [m/s], rounded from a rollout
# of a trained policy.
STATE_MEAN = (
    [0.5, 0.0, 0.0]
    + [0.0, 0.0, 0.0]
    + [0.0, 0.0, -1.0]
    + _joint_values(0.0, {".*_hip_pitch_joint": -0.25, ".*_knee_joint": 0.5, ".*_ankle_pitch_joint": -0.15})
    + [0.0] * 37
    + _joint_values(
        0.0,
        {
            "left_hip_roll_joint": 8.0,
            "right_hip_roll_joint": -8.0,
            "left_hip_yaw_joint": -8.0,
            "right_hip_yaw_joint": 8.0,
            ".*_knee_joint": -20.0,
            "left_six_joint": 25.0,
            "right_six_joint": -25.0,
            "left_four_joint": 40.0,
            "right_four_joint": -40.0,
        },
    )
    + [0.6, 0.6]
)
STATE_STD = (
    [0.3, 0.3, 0.1]
    + [0.3, 0.15, 0.2]
    + [0.03, 0.06, 0.04]
    + _joint_values(
        0.05,
        {
            ".*_hip_(pitch|roll)_joint": 0.1,
            ".*_knee_joint": 0.15,
        },
    )
    + _joint_values(
        1.0,
        {
            ".*_hip_pitch_joint": 1.5,
            ".*_hip_(roll|yaw)_joint": 0.5,
            ".*_knee_joint": 3.5,
            ".*_ankle_pitch_joint": 2.5,
            ".*_ankle_roll_joint": 1.5,
            ".*_(shoulder_yaw|elbow_pitch|elbow_roll)_joint": 0.5,
        },
    )
    + _joint_values(
        1.0,
        {
            ".*_hip_pitch_joint": 15.0,
            ".*_hip_(roll|yaw)_joint": 12.0,
            ".*_knee_joint": 25.0,
            ".*_ankle_pitch_joint": 7.0,
            ".*_ankle_roll_joint": 5.0,
            "torso_joint": 12.0,
            ".*_shoulder_pitch_joint": 7.0,
            ".*_shoulder_roll_joint": 4.0,
            ".*_shoulder_yaw_joint": 1.5,
            ".*_elbow_pitch_joint": 3.0,
            ".*_six_joint": 15.0,
            ".*_four_joint": 25.0,
        },
    )
    + [0.8, 0.8]
)


@configclass
class G1FlatWorldModelRunnerCfg(RslRlMbpoPpoRunnerCfg):
    """Phase 1: PPO on simulator rollouts, with the world model fitted to their experience. Nothing is imagined."""

    num_steps_per_env = 24
    max_iterations = 2000
    save_interval = 50
    experiment_name = "g1_flat"
    run_name = "world_model"
    obs_groups = {
        "actor": ["policy"],
        "critic": ["policy"],
        "state": ["state"],
        "goal": ["goal"],
        "labels": ["labels"],
    }
    actor = RslRlMLPModelCfg(
        hidden_dims=[256, 128, 128],
        activation="elu",
        obs_normalization=False,
        distribution_cfg=RslRlMLPModelCfg.GaussianDistributionCfg(init_std=1.0),
    )
    critic = RslRlMLPModelCfg(
        hidden_dims=[256, 128, 128],
        activation="elu",
        obs_normalization=False,
    )
    algorithm = RslRlMbpoPpoAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.008,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=1.0e-3,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
        task_cfg=VelocityTrackingTaskCfg(
            num_feet=2,
            num_undesired_contacts=0,
            joint_names=JOINT_NAMES,
            soft_joint_pos_limits=SOFT_JOINT_POS_LIMITS,
        ),
        world_model_cfg=RslRlRecurrentDynamicsCfg(
            model=RslRlRecurrentWorldModelCfg(state_mean=STATE_MEAN, state_std=STATE_STD),
            history_length=32,
            window_length=8,
            label_lookahead=1,
            num_updates=20,
            batch_size=5000,
            loss_weights={"state": 1.0, "bound": 1.0, "label": 10.0},
            state_bound_margin=5.0,
            replay_buffer_capacity=1000 * 4096,
        ),
    )


@configclass
class G1FlatImaginationRunnerCfg(G1FlatWorldModelRunnerCfg):
    """Phase 2: MBPO-PPO mostly on imagined rollouts, with the world model updated on the simulator experience.

    A checkpoint given to the run provides the world model. The policy is trained from scratch unless ``load_policy``
    is enabled.
    """

    run_name = "imagination"

    def __post_init__(self):
        super().__post_init__()

        self.algorithm.num_imagined_envs = 8192
        self.algorithm.horizon = 24
        self.algorithm.max_imagined_episode_length = 256
        self.algorithm.load_policy = False
        # With the initial action noise and the entropy bonus of phase 1, the action noise of a humanoid that cannot
        # walk yet grows until the simulation diverges
        self.actor.distribution_cfg.init_std = 0.2
        self.algorithm.entropy_coef = 0.002


@configclass
class G1FlatVisualizeRunnerCfg(G1FlatWorldModelRunnerCfg):
    """Policy and world model of a checkpoint for the visualization of the predictions next to the simulation."""

    class_name = "robotic_world_model.rsl_rl:VisualizeRunner"
    run_name = "visualize"


@configclass
class G1FlatOfflineRunnerCfg(G1FlatImaginationRunnerCfg):
    """Policy optimization on a recorded dataset with a fixed world model ensemble, without a simulator.

    The policy is trained as in phase 2, on imagined rollouts only. They start from the states of the dataset, and
    their rewards are penalized with the epistemic uncertainty of the ensemble.
    """

    max_iterations = 5000
    run_name = "offline"

    dataset_path: str = str(ROBOTIC_WORLD_MODEL_ASSETS_DIR / "g1" / "state_action_data_0.csv")
    """CSV file or directory of CSV files with one recorded step per row."""

    num_dataset_envs: int = 100
    """Number of dataset segments replayed in parallel."""

    def __post_init__(self):
        super().__post_init__()

        self.obs_groups["prev_action"] = ["prev_action"]
        self.algorithm.uncertainty_penalty_weight = -0.001
        self.algorithm.use_real_rollouts = False
        self.algorithm.world_model_cfg.model.ensemble_size = 5
        self.algorithm.world_model_cfg.num_updates = 0
        self.algorithm.world_model_cfg.replay_buffer_capacity = 10000
        # The action noise and the entropy bonus of phase 1 and the default limit on the imagined states
        self.actor.distribution_cfg.init_std = 1.0
        self.algorithm.entropy_coef = 0.008
        self.algorithm.world_model_cfg.state_bound_margin = 0.5
        # One command per imagined episode, which reduces the falls of the resulting policy
        self.algorithm.task_cfg.command_resampling_time_range = (5.0, 6.0)
