# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Tests for the project's task registrations."""

import gymnasium as gym

from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry

import robotic_world_model.tasks  # noqa: F401


def test_task_registrations():
    """The project tasks must expose valid environment and agent entry points."""
    config = "robotic_world_model.tasks.velocity.config"
    expected = {
        "AnymalD-WorldModel": "anymal_d.flat_env_cfg:AnymalDFlatEnvCfg",
        "AnymalD-Imagination": "anymal_d.flat_env_cfg:AnymalDFlatImaginationEnvCfg",
        "AnymalD-Visualize": "anymal_d.flat_env_cfg:AnymalDFlatVisualizeEnvCfg",
        "G1-WorldModel": "g1.flat_env_cfg:G1FlatEnvCfg",
        "G1-Imagination": "g1.flat_env_cfg:G1FlatImaginationEnvCfg",
        "G1-Visualize": "g1.flat_env_cfg:G1FlatVisualizeEnvCfg",
    }

    for name, env_cfg_entry_point in expected.items():
        task_id = f"RoboticWorldModel-Velocity-Flat-{name}"
        spec = gym.spec(task_id)
        assert spec.kwargs["env_cfg_entry_point"] == f"{config}.{env_cfg_entry_point}"
        assert spec.kwargs["default_agent"] == "rsl_rl"
        for key in spec.kwargs:
            if key.endswith("_cfg_entry_point"):
                load_cfg_from_registry(task_id, key)
