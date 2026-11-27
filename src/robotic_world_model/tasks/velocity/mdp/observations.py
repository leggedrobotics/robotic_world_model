# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Observation terms for the state and the labels of the world model."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from isaaclab.managers import SceneEntityCfg

if TYPE_CHECKING:
    from isaaclab.assets import Articulation
    from isaaclab.envs import ManagerBasedEnv
    from isaaclab.sensors import ContactSensor


def body_contact(env: ManagerBasedEnv, threshold: float, sensor_cfg: SceneEntityCfg) -> torch.Tensor:
    """Contact events of the selected bodies.

    Args:
        env: The environment.
        threshold: Contact force [N] above which a body is in contact.
        sensor_cfg: The contact sensor and its selected bodies.

    Returns:
        One contact flag per body, shape is [num_envs, num_bodies].
    """
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    net_contact_forces = contact_sensor.data.net_normal_forces_w_history.torch
    is_contact = (
        torch.max(torch.linalg.norm(net_contact_forces[:, :, sensor_cfg.body_ids], dim=-1), dim=1)[0] > threshold
    )
    return is_contact.float()


def body_planar_speed(
    env: ManagerBasedEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),  # noqa: B008
) -> torch.Tensor:
    """Horizontal speed of the selected bodies in the world frame.

    Args:
        env: The environment.
        asset_cfg: The asset and its selected bodies.

    Returns:
        One speed [m/s] per body, shape is [num_envs, num_bodies].
    """
    asset: Articulation = env.scene[asset_cfg.name]
    return torch.linalg.norm(asset.data.body_lin_vel_w.torch[:, asset_cfg.body_ids, :2], dim=-1)
