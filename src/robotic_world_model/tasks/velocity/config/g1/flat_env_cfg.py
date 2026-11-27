# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Configuration for the Unitree G1 velocity-tracking environments used to learn a robotic world model."""

from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import configclass

from isaaclab_tasks.core.velocity import velocity_env_cfg
from isaaclab_tasks.core.velocity.config.g1 import flat_env_cfg

from ... import mdp


@configclass
class ObservationsCfg(velocity_env_cfg.ObservationsCfg):
    """Observation specifications for the MDP."""

    @configclass
    class StateCfg(ObsGroup):
        """Physical robot state for model-based learning, followed by the feet speed of the feet slide reward."""

        base_lin_vel = ObsTerm(func=mdp.base_lin_vel)
        base_ang_vel = ObsTerm(func=mdp.base_ang_vel)
        projected_gravity = ObsTerm(func=mdp.projected_gravity)
        joint_pos = ObsTerm(func=mdp.joint_pos_rel)
        joint_vel = ObsTerm(func=mdp.joint_vel_rel)
        joint_effort = ObsTerm(func=mdp.joint_effort)
        feet_speed = ObsTerm(
            func=mdp.body_planar_speed, params={"asset_cfg": SceneEntityCfg("robot", body_names=".*_ankle_roll_link")}
        )

    @configclass
    class GoalCfg(ObsGroup):
        """Current velocity command."""

        velocity_commands = ObsTerm(func=mdp.generated_commands, params={"command_name": "base_velocity"})

    @configclass
    class LabelsCfg(ObsGroup):
        """Contact events counted by the contact rewards, followed by the base contact that terminates the episode."""

        feet_contacts = ObsTerm(
            func=mdp.body_contact,
            params={"sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*_ankle_roll_link"), "threshold": 1.0},
        )
        base_contact = ObsTerm(
            func=mdp.body_contact,
            params={"sensor_cfg": SceneEntityCfg("contact_forces", body_names="torso_link"), "threshold": 1.0},
        )

    # observation groups
    state: StateCfg = StateCfg()
    goal: GoalCfg = GoalCfg()
    labels: LabelsCfg = LabelsCfg()


@configclass
class G1FlatEnvCfg(flat_env_cfg.G1FlatEnvCfg):
    """Configuration for the Unitree G1 velocity-tracking environment on flat terrain with physical observations."""

    observations: ObservationsCfg = ObservationsCfg()
    observations.policy.height_scan = None

    def __post_init__(self):
        super().__post_init__()

        # scene: one joint and body order for the state layout under every physics backend
        self.scene.robot.joint_ordering = "physx"
        self.scene.robot.body_ordering = "physx"


@configclass
class G1FlatImaginationEnvCfg(G1FlatEnvCfg):
    """Configuration for the single Unitree G1 environment that grounds policy optimization in imagination."""

    def __post_init__(self):
        super().__post_init__()

        # scene
        self.scene.num_envs = 1


@configclass
class G1FlatVisualizeEnvCfg(G1FlatEnvCfg):
    """Configuration for pairs of simulated and imagined Unitree G1 robots that follow the same commands."""

    def __post_init__(self):
        super().__post_init__()

        # scene
        self.scene.num_envs = 20
        # commands
        self.commands.base_velocity.heading_command = False
        self.commands.base_velocity.rel_standing_envs = 0.0
        self.commands.base_velocity.resampling_time_range = (2.0, 2.0)
        # observations
        self.observations.policy.enable_corruption = False
        # events
        self.events.base_external_force_torque = None
        self.events.push_robot = None
        self.events.reset_base.params = {
            "pose_range": {"x": (0.0, 0.0), "y": (0.0, 0.0), "yaw": (1.57, 1.57)},
            "velocity_range": {},
        }
