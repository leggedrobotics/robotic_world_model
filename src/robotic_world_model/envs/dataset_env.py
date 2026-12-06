# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Replay of recorded transitions as a vectorized environment for learning without a simulator."""

from __future__ import annotations

import glob
import os

import numpy as np
import torch
from rsl_rl.env import VecEnv
from rsl_rl.utils import resolve_class
from tensordict import TensorDict

from isaaclab.utils import to_dict


class DatasetEnv(VecEnv):
    """Vectorized environment that replays recorded transitions of a velocity-tracking task.

    The dataset is a sequence of steps recorded at the control rate. Each row holds the physical state, the action
    that led to it, and the contact and termination events observed with it. The sequence is split into one
    equally long segment per environment. Stepping ignores its actions and advances every environment along its
    segment, so the observations reproduce the physical state, the labels and the applied action of the recorded
    transitions. Velocity commands are sampled uniformly for each step, as they are not recorded.
    """

    def __init__(self, env_cfg: object, agent_cfg: object, dataset_path: str, num_envs: int, device: str = "cpu"):
        """Load the dataset and split it into segments.

        Args:
            env_cfg: The configuration of the environment the dataset was recorded in.
            agent_cfg: The runner configuration whose imagined task interprets the dataset.
            dataset_path: A CSV file or a directory of CSV files with one recorded step per row.
            num_envs: The number of segments replayed in parallel.
            device: The device of the observations.
        """
        self.cfg = env_cfg
        self.device = device
        self.num_envs = num_envs
        files = (
            sorted(glob.glob(os.path.join(dataset_path, "*.csv"))) if os.path.isdir(dataset_path) else [dataset_path]
        )
        data = np.concatenate([np.loadtxt(file, delimiter=",", dtype=np.float32, ndmin=2) for file in files])
        num_steps = len(data) // num_envs
        data = torch.from_numpy(data[: num_steps * num_envs]).to(device).unflatten(0, (num_envs, num_steps))
        self.max_episode_length = num_steps - 1
        self.episode_length_buf = torch.zeros(num_envs, dtype=torch.long, device=device)

        task_class, task_cfg = resolve_class(to_dict(agent_cfg.algorithm.task_cfg))
        num_labels = task_cfg["num_undesired_contacts"] + task_cfg["num_feet"] + 1
        num_feet_speeds = task_cfg["num_feet"] * (getattr(env_cfg.observations.state, "feet_speed", None) is not None)
        self.num_actions = (data.shape[-1] - 9 - num_feet_speeds - num_labels) // 4
        self._task = task_class(env=self, device=device, **task_cfg)
        state_dim = self._task.representation.increment_dim
        self._state, self._action, self._labels = data.split(
            (state_dim, self.num_actions, self._task.num_labels), dim=-1
        )
        self._env_ids = torch.arange(num_envs, device=device)

    @property
    def unwrapped(self) -> DatasetEnv:
        """The environment that owns the task configuration."""
        return self

    def get_observations(self) -> TensorDict:
        """Return the recorded observations of the current steps."""
        return self._get_observations(self.episode_length_buf)

    def step(self, actions: torch.Tensor) -> tuple[TensorDict, torch.Tensor, torch.Tensor, dict]:
        """Advance every environment along its segment and restart it at the end of the segment."""
        steps = self.episode_length_buf + 1
        final_obs = self._get_observations(steps)
        time_outs = steps >= self.max_episode_length
        dones = time_outs | (final_obs["labels"][:, -1] > 0.5)
        self.episode_length_buf = torch.where(time_outs, 0, steps)
        extras = {"final_obs": final_obs, "final_obs_every_step": True, "time_outs": time_outs}
        return self.get_observations(), torch.zeros(self.num_envs, device=self.device), dones, extras

    def _get_observations(self, steps: torch.Tensor) -> TensorDict:
        """Return the observation groups of the selected step of every environment."""
        state = self._state[self._env_ids, steps]
        prev_action = self._action[self._env_ids, steps]
        goal = self._task.command_low + (self._task.command_high - self._task.command_low) * torch.rand(
            self.num_envs, 3, device=self.device
        )
        policy = self._task.actor_obs(
            self._task.representation.unflatten(state), goal, state.new_empty(self.num_envs, 0), prev_action[:, None]
        )["policy"]
        return TensorDict(
            {
                "policy": policy,
                "state": state,
                "goal": goal,
                "labels": self._labels[self._env_ids, steps],
                "prev_action": prev_action,
            },
            batch_size=[self.num_envs],
            device=self.device,
        )
