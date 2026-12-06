# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Side-by-side visualization of simulated robots and robots imagined by a world model."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

import isaaclab.sim as sim_utils
from isaaclab.envs import ManagerBasedRLEnv
from isaaclab.markers import VisualizationMarkers, VisualizationMarkersCfg
from isaaclab.utils.math import quat_apply

if TYPE_CHECKING:
    from rsl_rl.extensions import RecurrentDynamics

    from isaaclab.envs import ManagerBasedRLEnvCfg
    from isaaclab.envs.common import VecEnvStepReturn

ROBOT_MARKER_CFG = VisualizationMarkersCfg(
    prim_path="/Visuals/Robots",
    markers={
        name: sim_utils.CuboidCfg(
            size=(0.15, 0.15, 0.15), visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=color)
        )
        for name, color in (
            ("simulated", (0.0, 1.0, 0.0)),
            ("imagined", (1.0, 0.0, 0.0)),
            ("following", (1.0, 1.0, 0.0)),
        )
    },
)
"""Configuration for the cuboid markers above the simulated, imagined and following robots."""


class ManagerBasedVisualizeEnv(ManagerBasedRLEnv):
    """Environment that shows the autoregressive predictions of a world model next to the simulation.

    The environments form pairs. The first robot of a pair is simulated. The second robot shows the state that the
    world model predicts from its own previous prediction and the action of the policy on that prediction: its joint
    state and base velocity are overwritten after every step, while the simulation integrates its base pose. Both
    robots follow the same command. Whenever the episode of either robot ends, the second robot follows the
    simulated one for as many steps as the world model needs to fill its memory, and then continues with the
    predictions. A green marker floats above the simulated robots, a red one above the robots that show predictions
    and a yellow one above the robots that follow the simulation.

    The ``state`` observation group must hold the terms ``base_lin_vel``, ``base_ang_vel``, ``joint_pos`` and
    ``joint_vel`` of the asset ``robot``. Without learned dynamics, all robots are simulated.
    """

    def __init__(self, cfg: ManagerBasedRLEnvCfg, render_mode: str | None = None, **kwargs):
        """Pair the environments and create the markers. The runner attaches the learned dynamics afterwards."""
        super().__init__(cfg, render_mode, **kwargs)
        self._real_ids = torch.arange(0, self.num_envs, 2, device=self.device)
        self._imagined_ids = self._real_ids + 1
        self.dynamics: RecurrentDynamics | None = None
        """The learned dynamics whose world model predicts the imagined robots."""
        self._state: torch.Tensor | None = None
        self._hidden_state = None
        self._warmup_steps = torch.zeros_like(self._real_ids)
        self._markers = VisualizationMarkers(ROBOT_MARKER_CFG)

    @torch.no_grad()
    def step(self, action: torch.Tensor) -> VecEnvStepReturn:
        """Step the simulation and overwrite the imagined robots with the predictions of the world model."""
        if self.dynamics is None:
            return super().step(action)
        action = action.to(self.device)
        # pairs whose episode ended, and pairs whose second robot follows the simulated one in this step
        ended = follows = torch.ones_like(self._real_ids, dtype=torch.bool)
        if self._state is not None:
            follows = self._warmup_steps > 0
            self._predict(torch.where(follows[:, None], action[self._real_ids], action[self._imagined_ids]))
        _, reward, terminated, time_outs, extras = super().step(action)
        if self._state is not None:
            dones = terminated | time_outs
            ended = dones[self._real_ids] | dones[self._imagined_ids]
            follows = follows | ended
            self._write_prediction(~follows)
        self._synchronize(follows)
        for name in self.command_manager.active_terms:
            command = self.command_manager.get_command(name)
            command[self._imagined_ids] = command[self._real_ids]
        self.obs_buf = self.observation_manager.compute()
        state = self.obs_buf["state"][self._real_ids]
        if self._state is None:
            self._state = state.clone()
            empty_history = state[:, None][:, :0]
            self._hidden_state = self.dynamics.world_model.encode_history(empty_history, empty_history)
        self._state[follows] = state[follows]
        self._hidden_state[:, ended] = 0.0
        self._warmup_steps = torch.where(ended, self.dynamics.history_length - 1, (self._warmup_steps - 1).clamp(min=0))
        self._update_markers()
        return self.obs_buf, reward, terminated, time_outs, extras

    def _update_markers(self) -> None:
        """Mark the simulated robots green, the imagined robots red and the robots that follow the simulation yellow."""
        translations = self.scene["robot"].data.root_pos_w.torch.clone()
        translations[:, 2] += 0.75
        marker_indices = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        marker_indices[self._imagined_ids] = torch.where(self._warmup_steps > 0, 2, 1)
        self._markers.visualize(translations=translations, marker_indices=marker_indices)

    def _predict(self, action: torch.Tensor) -> None:
        """Advance the imagined states by one step of the world model."""
        model = self.dynamics.world_model
        means, _, _, self._hidden_state = model(
            model.normalize_state(self._state).unsqueeze(1),
            model.normalize_actions(action).unsqueeze(1),
            self._hidden_state,
        )
        self._state = model.denormalize_state(means.mean(dim=0))

    def _write_prediction(self, pairs: torch.Tensor) -> None:
        """Write the imagined joint state and base velocity of the selected pairs into the simulation."""
        if not pairs.any():
            return
        manager = self.observation_manager
        widths = [dim[0] for dim in manager.group_obs_term_dim["state"]]
        terms = dict(zip(manager.active_terms["state"], self._state[pairs].split(widths, dim=-1), strict=True))
        robot, env_ids = self.scene["robot"], self._imagined_ids[pairs]
        quat = robot.data.root_quat_w.torch[env_ids]
        velocity = torch.cat((quat_apply(quat, terms["base_lin_vel"]), quat_apply(quat, terms["base_ang_vel"])), dim=-1)
        joint_pos = terms["joint_pos"] + robot.data.default_joint_pos.torch[env_ids]
        joint_vel = terms["joint_vel"] + robot.data.default_joint_vel.torch[env_ids]
        robot.write_root_velocity_to_sim_index(root_velocity=velocity, env_ids=env_ids)
        robot.write_joint_position_to_sim_index(position=joint_pos, env_ids=env_ids)
        robot.write_joint_velocity_to_sim_index(velocity=joint_vel, env_ids=env_ids)

    def _synchronize(self, pairs: torch.Tensor) -> None:
        """Place the imagined robots of the selected pairs in the state of their simulated robots."""
        if not pairs.any():
            return
        robot, data = self.scene["robot"], self.scene["robot"].data
        real_ids, imagined_ids = self._real_ids[pairs], self._imagined_ids[pairs]
        pose = data.root_pose_w.torch[real_ids].clone()
        pose[:, :3] += self.scene.env_origins[imagined_ids] - self.scene.env_origins[real_ids]
        robot.write_root_pose_to_sim_index(root_pose=pose, env_ids=imagined_ids)
        robot.write_root_velocity_to_sim_index(root_velocity=data.root_com_vel_w.torch[real_ids], env_ids=imagined_ids)
        robot.write_joint_position_to_sim_index(position=data.joint_pos.torch[real_ids], env_ids=imagined_ids)
        robot.write_joint_velocity_to_sim_index(velocity=data.joint_vel.torch[real_ids], env_ids=imagined_ids)
        self.episode_length_buf[imagined_ids] = self.episode_length_buf[real_ids]
