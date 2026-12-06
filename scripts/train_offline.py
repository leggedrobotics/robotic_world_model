# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Train a policy in imagination on a recorded dataset with a learned world model, without a simulator."""

import argparse
import os
from datetime import datetime

from isaaclab.utils.seed import configure_seed

from isaaclab_rl.entrypoints.backends.runner_rsl_rl import create_rsl_rl_runner, rsl_rl_load_cfg
from isaaclab_rl.entrypoints.common import dump_train_configs

from isaaclab_tasks.utils import resolve_task_config

import robotic_world_model.tasks  # noqa: F401
from robotic_world_model.envs import DatasetEnv


def main():
    """Train a policy on the dataset with the world model given by the agent configuration."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", type=str, default="RoboticWorldModel-Velocity-Flat-AnymalD-Imagination")
    parser.add_argument("--agent", type=str, default="rsl_rl_offline_cfg_entry_point")
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--max_iterations", type=int, default=None)
    parser.add_argument("--run_name", type=str, default=None)
    parser.add_argument("--checkpoint", type=str, default=None, help="Checkpoint to load as in phase 2.")
    args_cli, overrides = parser.parse_known_args()

    env_cfg, agent_cfg = resolve_task_config(args_cli.task, args_cli.agent, overrides=overrides)
    agent_cfg.device = args_cli.device
    for name in ("seed", "max_iterations", "run_name"):
        if getattr(args_cli, name) is not None:
            setattr(agent_cfg, name, getattr(args_cli, name))
    configure_seed(agent_cfg.seed)

    run_name = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    if agent_cfg.run_name:
        run_name += f"_{agent_cfg.run_name}"
    log_dir = os.path.abspath(os.path.join("logs", "rsl_rl", agent_cfg.experiment_name, run_name))

    env = DatasetEnv(env_cfg, agent_cfg, agent_cfg.dataset_path, agent_cfg.num_dataset_envs, agent_cfg.device)
    runner = create_rsl_rl_runner(env, agent_cfg, log_dir=log_dir)
    runner.add_git_repo_to_log(__file__)
    if args_cli.checkpoint is not None:
        runner.load(args_cli.checkpoint, load_cfg=rsl_rl_load_cfg(runner, False), map_location=agent_cfg.device)
    dump_train_configs(log_dir, env_cfg, agent_cfg)
    runner.learn(num_learning_iterations=agent_cfg.max_iterations, init_at_random_ep_len=True)


if __name__ == "__main__":
    main()
