# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Configuration of the imagined velocity-tracking task."""

from isaaclab.utils import configclass

from robotic_world_model.rsl_rl import RslRlRwmTaskCfg


@configclass
class VelocityTrackingTaskCfg(RslRlRwmTaskCfg):
    """Imagined velocity-tracking task of a legged robot."""

    class_name = "robotic_world_model.tasks.velocity.rwm:VelocityTrackingTask"

    num_feet: int = 4
    """Number of feet with a contact label."""

    num_undesired_contacts: int = 4
    """Number of undesired-contact bodies with a contact label."""

    joint_names: list[str] | None = None
    """Names of the joints in the order of the state. Rewards on a selection of joints need them."""

    soft_joint_pos_limits: dict[str, tuple[float, float]] | None = None
    """Soft position limits [rad] relative to the default positions, by joint name expression. The joint limit reward
    needs them."""

    command_resampling_time_range: tuple[float, float] | None = (2.0, 2.4)
    """Range of the time [s] between imagined command resamples. None uses the range of the environment's command."""

    push_interval_time_range: tuple[float, float] | None = None
    """Range of the time [s] between imagined pushes. None uses the interval of the environment's push event."""
