# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Runner for the visualization of world model predictions."""

from __future__ import annotations

from rsl_rl.env import VecEnv
from rsl_rl.runners import OnPolicyRunner


class VisualizeRunner(OnPolicyRunner):
    """On-policy runner that shares its learned dynamics with the visualization environment."""

    def __init__(self, env: VecEnv, train_cfg: dict, log_dir: str | None = None, device: str = "cpu") -> None:
        """Construct the runner and hand its learned dynamics to the environment."""
        super().__init__(env, train_cfg, log_dir, device)
        env.unwrapped.dynamics = self.alg.dynamics
