# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Unitree G1 velocity-tracking locomotion environments for learning a robotic world model."""

import gymnasium as gym

from . import agents

##
# Register Gym environments.
##

gym.register(
    id="RoboticWorldModel-Velocity-Flat-G1-WorldModel",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.flat_env_cfg:G1FlatEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_rwm_cfg:G1FlatWorldModelRunnerCfg",
        "rsl_rl_ppo_cfg_entry_point": "isaaclab_tasks.core.velocity.config.g1.agents.rsl_rl_ppo_cfg:G1FlatPPORunnerCfg",
        "default_agent": "rsl_rl",
    },
)

gym.register(
    id="RoboticWorldModel-Velocity-Flat-G1-Imagination",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.flat_env_cfg:G1FlatImaginationEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_rwm_cfg:G1FlatImaginationRunnerCfg",
        "rsl_rl_offline_cfg_entry_point": f"{agents.__name__}.rsl_rl_rwm_cfg:G1FlatOfflineRunnerCfg",
        "default_agent": "rsl_rl",
    },
)

gym.register(
    id="RoboticWorldModel-Velocity-Flat-G1-Visualize",
    entry_point="robotic_world_model.envs:ManagerBasedVisualizeEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.flat_env_cfg:G1FlatVisualizeEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_rwm_cfg:G1FlatVisualizeRunnerCfg",
        "default_agent": "rsl_rl",
    },
)
