# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""ANYmal-D velocity-tracking locomotion environments for learning a robotic world model."""

import gymnasium as gym

from . import agents

##
# Register Gym environments.
##

gym.register(
    id="RoboticWorldModel-Velocity-Flat-AnymalD-WorldModel",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.flat_env_cfg:AnymalDFlatEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_rwm_cfg:AnymalDFlatWorldModelRunnerCfg",
        "rsl_rl_ppo_cfg_entry_point": (
            "isaaclab_tasks.core.velocity.config.anymal_d.agents.rsl_rl_ppo_cfg:AnymalDFlatPPORunnerCfg"
        ),
        "default_agent": "rsl_rl",
    },
)

gym.register(
    id="RoboticWorldModel-Velocity-Flat-AnymalD-Imagination",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.flat_env_cfg:AnymalDFlatImaginationEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_rwm_cfg:AnymalDFlatImaginationRunnerCfg",
        "rsl_rl_offline_cfg_entry_point": f"{agents.__name__}.rsl_rl_rwm_cfg:AnymalDFlatOfflineRunnerCfg",
        "default_agent": "rsl_rl",
    },
)

gym.register(
    id="RoboticWorldModel-Velocity-Flat-AnymalD-Visualize",
    entry_point="robotic_world_model.envs:ManagerBasedVisualizeEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.flat_env_cfg:AnymalDFlatVisualizeEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_rwm_cfg:AnymalDFlatVisualizeRunnerCfg",
        "default_agent": "rsl_rl",
    },
)
