# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Imagined heads for the velocity-tracking MDP.

The world model predicts the base velocities, the projected gravity, the joint state and the joint efforts, as well
as contact events of the undesired-contact bodies, the feet and the base. It also predicts the horizontal speed of
the feet if the state of the environment holds it. Feet air times follow from the predicted contacts, so rewards and
terminations are functions of the predicted state and events.

Reward weights, kernel widths, observation noise, command ranges and the control period come from the environment
configuration.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from rsl_rl.env.differentiable_task import DifferentiableTask, EuclideanStateRepresentation, State
from tensordict import TensorDict
from torch import nn

from isaaclab.utils.string import resolve_matching_names, resolve_matching_names_values

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


class VelocityStateRepresentation(EuclideanStateRepresentation):
    """Flat physical state followed by the task-owned feet timers, command timer and push.

    The structured state holds the physical state, the last air time, the current air time and the current contact
    time of each foot [s], the number of steps until the command is resampled, the number of steps until the base is
    pushed, and the base velocity [m/s] added by the push of the last step.
    """

    def __init__(self, dimension: int, num_feet: int, max_push_interval_steps: int = 1) -> None:
        """Initialize the representation.

        Args:
            dimension: Number of dimensions of the flat physical state.
            num_feet: Number of feet with timers.
            max_push_interval_steps: Largest number of steps until the first push of a rollout.
        """
        super().__init__(dimension)
        self.num_feet = num_feet
        self.max_push_interval_steps = max_push_interval_steps

    def unflatten(self, flat: torch.Tensor) -> State:
        """Start the feet timers at zero, resample the command after the first step and push the base at any time."""
        feet_timers = flat.new_zeros(3, *flat.shape[:-1], self.num_feet)
        command_steps_left = flat.new_ones(*flat.shape[:-1], 1)
        push_steps_left = torch.randint_like(command_steps_left, 1, self.max_push_interval_steps + 1)
        return (flat, *feet_timers, command_steps_left, push_steps_left, flat.new_zeros(*flat.shape[:-1], 2))


class VelocityTrackingTask(DifferentiableTask):
    """Imagined task for the velocity-tracking MDP of a legged robot with joint-position actions on all joints.

    The goal is the base velocity command, which is resampled uniformly at random intervals during imagination. The
    labels are the contact events of the undesired-contact bodies and the feet, followed by the base contact that
    terminates the episode.
    """

    action_history_length = 1

    def __init__(
        self,
        env: ManagerBasedRLEnv,
        device: str = "cpu",
        num_feet: int = 4,
        num_undesired_contacts: int = 4,
        joint_names: list[str] | None = None,
        soft_joint_pos_limits: dict[str, tuple[float, float]] | None = None,
        command_resampling_time_range: tuple[float, float] | None = None,
        push_interval_time_range: tuple[float, float] | None = None,
    ) -> None:
        """Read the imagined terms from the environment configuration.

        Args:
            env: The environment.
            device: The device of the imagined rollouts.
            num_feet: Number of feet with a contact label.
            num_undesired_contacts: Number of undesired-contact bodies with a contact label.
            joint_names: Names of the joints in the order of the state. Rewards on a selection of joints need them.
            soft_joint_pos_limits: Soft position limits [rad] relative to the default positions, by joint name
                expression. The joint limit reward needs them.
            command_resampling_time_range: Range of the time [s] between imagined command resamples. None uses the
                range of the environment's command.
            push_interval_time_range: Range of the time [s] between imagined pushes with the velocity range of the
                environment's push event. None uses the interval of that event. Rollouts are not pushed if the
                environment has no push event.
        """
        cfg = env.unwrapped.cfg
        self.device = device
        self.dt = cfg.sim.dt * cfg.decimation
        self.num_joints = env.num_actions
        self.num_feet = num_feet
        self.num_undesired_contacts = num_undesired_contacts
        self.num_labels = num_undesired_contacts + num_feet + 1
        self.num_feet_speeds = num_feet if getattr(cfg.observations.state, "feet_speed", None) is not None else 0

        self.rewards = {name: term for name, term in vars(cfg.rewards).items() if term is not None}
        supported_rewards = {
            "track_lin_vel_xy_exp",
            "track_ang_vel_z_exp",
            "lin_vel_z_l2",
            "ang_vel_xy_l2",
            "joint_torques_l2",
            "joint_acc_l2",
            "action_rate_l2",
            "feet_air_time",
            "undesired_contacts",
            "flat_orientation_l2",
            "track_lin_vel_xy_yaw_frame_exp",
            "track_ang_vel_z_world_exp",
            "feet_air_time_positive_biped",
            "feet_slide",
            "joint_deviation_l1",
            "joint_pos_limits",
            "is_terminated",
        }
        self.joint_ids = {}
        for name, term in self.rewards.items():
            if term.weight and term.func.__name__ not in supported_rewards:
                raise ValueError(f"Unsupported imagined velocity-tracking reward: {name} ({term.func.__name__}).")
            if term.func.__name__ == "feet_slide" and not self.num_feet_speeds:
                raise ValueError(f"The imagined reward {name} needs the feet speed in the state.")
            asset_cfg = term.params.get("asset_cfg")
            self.joint_ids[name] = slice(None)
            if asset_cfg is not None and asset_cfg.joint_names is not None:
                if joint_names is None:
                    raise ValueError(f"The imagined reward {name} needs the joint names of the task.")
                ids = resolve_matching_names(asset_cfg.joint_names, joint_names)[0]
                self.joint_ids[name] = torch.tensor(ids, device=device)
        self.joint_pos_low = torch.full((self.num_joints,), -torch.inf, device=device)
        self.joint_pos_high = -self.joint_pos_low
        if soft_joint_pos_limits is not None:
            ids, _, limits = resolve_matching_names_values(soft_joint_pos_limits, joint_names)
            self.joint_pos_low[ids], self.joint_pos_high[ids] = torch.tensor(limits, device=device).T
        names = {term.params.get("command_name") for term in self.rewards.values()} - {None}
        if len(names) != 1:
            raise ValueError("Velocity-tracking rewards must share one velocity command.")
        command = getattr(cfg.commands, names.pop())
        ranges = (command.ranges.lin_vel_x, command.ranges.lin_vel_y, command.ranges.ang_vel_z)
        self.command_low, self.command_high = torch.tensor(ranges, dtype=torch.float, device=device).T
        time_range = command_resampling_time_range or command.resampling_time_range
        self.command_resampling_steps = tuple(round(time / self.dt) for time in time_range)
        self.push_interval_steps = None
        push = getattr(cfg.events, "push_robot", None)
        if push is not None:
            ranges = (push.params["velocity_range"]["x"], push.params["velocity_range"]["y"])
            self.push_low, self.push_high = torch.tensor(ranges, dtype=torch.float, device=device).T
            time_range = push_interval_time_range or push.interval_range_s
            self.push_interval_steps = tuple(round(time / self.dt) for time in time_range)
        self.representation = VelocityStateRepresentation(
            9 + 3 * self.num_joints + self.num_feet_speeds,
            num_feet,
            max_push_interval_steps=(self.push_interval_steps or (1, 1))[1],
        )

        policy_cfg = cfg.observations.policy
        terms = (
            ("base_lin_vel", 3),
            ("base_ang_vel", 3),
            ("projected_gravity", 3),
            ("velocity_commands", 3),
            ("joint_pos", self.num_joints),
            ("joint_vel", self.num_joints),
            ("actions", self.num_joints),
        )
        self.actor_terms = [
            (index, width, getattr(policy_cfg, name))
            for index, (name, width) in enumerate(terms)
            if getattr(policy_cfg, name, None) is not None
        ]
        self.enable_corruption = policy_cfg.enable_corruption
        for _, _, term in self.actor_terms:
            if term.clip is not None or term.scale is not None:
                raise ValueError("VelocityTrackingTask requires unscaled, unclipped policy observation terms.")

    def _physical(self, state: State) -> tuple[torch.Tensor, ...]:
        """Split the physical state into base velocities, projected gravity, joint state, efforts and feet speed."""
        widths = (3, 3, 3, self.num_joints, self.num_joints, self.num_joints, self.num_feet_speeds)
        return state[0].split(widths, dim=-1)

    def actor_obs(
        self, state: State, goal: torch.Tensor, context: torch.Tensor, prev_actions: torch.Tensor
    ) -> TensorDict:
        """Return the policy terms of the environment for this state."""
        lin_vel, ang_vel, gravity, joint_pos, joint_vel, _, _ = self._physical(state)
        parts = (lin_vel, ang_vel, gravity, goal, joint_pos, joint_vel, prev_actions[..., -1, :])
        frame = torch.cat(tuple(parts[index] for index, _, _ in self.actor_terms), dim=-1)
        return TensorDict({"policy": frame}, batch_size=frame.shape[:-1])

    def add_noise(self, observation: torch.Tensor) -> torch.Tensor:
        """Match the independent observation corruption of the policy terms."""
        if not self.enable_corruption:
            return observation
        parts = observation.split(tuple(width for _, width, _ in self.actor_terms), dim=-1)
        return torch.cat(
            tuple(
                term.noise.func(part, term.noise) if term.noise is not None else part
                for part, (_, _, term) in zip(parts, self.actor_terms, strict=True)
            ),
            dim=-1,
        )

    def post_dynamics(
        self, state: State, next_state: State, labels: torch.Tensor | None, actions: torch.Tensor, context: torch.Tensor
    ) -> State:
        """Advance the feet timers from the predicted contacts, count down to the next command and push the base."""
        _, last_air_time, air_time, contact_time, command_steps_left, push_steps_left, _ = state
        physical, push = next_state[0], next_state[6]
        if labels is not None:
            in_contact = self._contacts(labels)[1]
            last_air_time = torch.where((air_time > 0) & in_contact, air_time + self.dt, last_air_time)
            air_time = torch.where(in_contact, 0.0, air_time + self.dt)
            contact_time = torch.where(in_contact, contact_time + self.dt, 0.0)
        command_steps_left = self._count_down(command_steps_left, self.command_resampling_steps)
        if self.push_interval_steps is not None:
            push_steps_left = self._count_down(push_steps_left, self.push_interval_steps)
            velocity = self.push_low + (self.push_high - self.push_low) * torch.rand_like(push)
            push = torch.where(push_steps_left <= 0, velocity, push)
            physical = torch.cat((physical[..., :2] + push, physical[..., 2:]), dim=-1)
        return (physical, last_air_time, air_time, contact_time, command_steps_left, push_steps_left, push)

    @staticmethod
    def _count_down(steps_left: torch.Tensor, interval_steps: tuple[int, int]) -> torch.Tensor:
        """Count down to an event at zero and draw the number of steps to the following event after it."""
        interval = torch.randint_like(steps_left, interval_steps[0], interval_steps[1] + 1)
        return torch.where(steps_left <= 0, interval, steps_left) - 1

    def advance(
        self, next_state: State, goal: torch.Tensor, context: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Resample the velocity command uniformly when its timer expires."""
        command = self.command_low + (self.command_high - self.command_low) * torch.rand_like(goal)
        return torch.where(next_state[4] <= 0, command, goal), context

    def reward_terms(
        self,
        state: State,
        actions: torch.Tensor,
        next_state: State,
        goal: torch.Tensor,
        prev_actions: torch.Tensor,
        labels: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Compute weighted, dt-scaled terms from the reward configuration of the environment.

        The successor before its push is compared with the pre-transition command, as in the environment step.
        """
        lin_vel, ang_vel, gravity, joint_pos, joint_vel, joint_effort, feet_speed = self._physical(next_state)
        lin_vel = torch.cat((lin_vel[..., :2] - next_state[6], lin_vel[..., 2:]), dim=-1)
        down = nn.functional.normalize(gravity, dim=-1)
        results = {}
        for name, term in self.rewards.items():
            kind, params, ids = term.func.__name__, term.params, self.joint_ids[name]
            value = torch.zeros_like(lin_vel[..., 0])
            if term.weight == 0:
                results[name] = value
                continue
            if kind == "track_lin_vel_xy_exp":
                value = torch.exp(-(goal[..., :2] - lin_vel[..., :2]).square().sum(-1) / params["std"] ** 2)
            elif kind == "track_ang_vel_z_exp":
                value = torch.exp(-(goal[..., 2] - ang_vel[..., 2]).square() / params["std"] ** 2)
            elif kind == "lin_vel_z_l2":
                value = lin_vel[..., 2].square()
            elif kind == "ang_vel_xy_l2":
                value = ang_vel[..., :2].square().sum(-1)
            elif kind == "track_lin_vel_xy_yaw_frame_exp":
                # velocity in the frame that only yaws with the base, whose roll and pitch follow from the gravity
                cos_pitch = torch.linalg.vector_norm(down[..., 1:], dim=-1).clamp(min=1.0e-6)
                lateral = (down[..., 1:] * lin_vel[..., 1:]).sum(-1)
                forward = cos_pitch * lin_vel[..., 0] - down[..., 0] * lateral / cos_pitch
                sideways = (down[..., 1] * lin_vel[..., 2] - down[..., 2] * lin_vel[..., 1]) / cos_pitch
                error = (goal[..., 0] - forward).square() + (goal[..., 1] - sideways).square()
                value = torch.exp(-error / params["std"] ** 2)
            elif kind == "track_ang_vel_z_world_exp":
                value = torch.exp(-(goal[..., 2] + (down * ang_vel).sum(-1)).square() / params["std"] ** 2)
            elif kind == "joint_torques_l2":
                value = joint_effort[..., ids].square().sum(-1)
            elif kind == "joint_acc_l2":
                value = ((joint_vel - self._physical(state)[4])[..., ids] / self.dt).square().sum(-1)
            elif kind == "joint_deviation_l1":
                value = joint_pos[..., ids].abs().sum(-1)
            elif kind == "joint_pos_limits":
                below = (self.joint_pos_low - joint_pos).clip(min=0.0)
                above = (joint_pos - self.joint_pos_high).clip(min=0.0)
                value = (below + above)[..., ids].sum(-1)
            elif kind == "action_rate_l2":
                value = (actions - prev_actions[..., -1, :]).square().sum(-1)
            elif kind == "flat_orientation_l2":
                value = gravity[..., :2].square().sum(-1)
            elif labels is None:
                raise ValueError(f"The imagined reward {name} needs predicted or observed labels.")
            elif kind == "is_terminated":
                value = labels[..., -1]
            elif kind == "undesired_contacts":
                value = self._contacts(labels)[0].sum(-1)
            elif kind == "feet_slide":
                value = (feet_speed * self._contacts(labels)[1]).sum(-1)
            elif kind == "feet_air_time_positive_biped":
                air_time, contact_time = next_state[2], next_state[3]
                in_contact = contact_time > 0
                single_stance = in_contact.sum(-1, keepdim=True) == 1
                mode_time = torch.where(in_contact, contact_time, air_time)
                value = torch.where(single_stance, mode_time, 0.0).amin(-1).clamp(max=params["threshold"])
                value = value * (torch.linalg.vector_norm(goal[..., :2], dim=-1) > 0.1)
            elif kind == "feet_air_time":
                last_air_time, contact_time = next_state[1], next_state[3]
                first_contact = (contact_time > 0) & (contact_time < self.dt + 1.0e-8)
                value = ((last_air_time - params["threshold"]) * first_contact).sum(-1)
                value = value * (torch.linalg.vector_norm(goal[..., :2], dim=-1) > 0.1)
            results[name] = value * term.weight * self.dt
        return results

    def reward(
        self,
        state: State,
        actions: torch.Tensor,
        next_state: State,
        goal: torch.Tensor,
        prev_actions: torch.Tensor,
        labels: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Sum the weighted reward terms of the velocity-tracking MDP."""
        return torch.stack(
            tuple(self.reward_terms(state, actions, next_state, goal, prev_actions, labels).values()), -1
        ).sum(-1)

    def termination_prob(
        self, next_state: State, goal: torch.Tensor, labels: torch.Tensor | None = None
    ) -> torch.Tensor:
        """Return the probability of the base contact that terminates the episode."""
        return torch.zeros_like(next_state[0][..., 0]) if labels is None else labels[..., -1]

    def label_targets(self, labels: torch.Tensor) -> torch.Tensor:
        """Return the contacts of a step and the base contact within the look-ahead, spread evenly over its steps.

        The termination output then rates how close a state is to a fall, which imagined rollouts reach more often
        than the fall itself, while the expected number of imagined terminations stays that of the real falls.

        Args:
            labels: Labels of a step and of the steps that follow it, zero after an episode end. Shape is
                (batch_size, lookahead, num_labels).
        """
        termination = labels[..., -1].amax(dim=-1, keepdim=True) / labels.shape[-2]
        return torch.cat((labels[..., 0, :-1], termination), dim=-1)

    def label_loss(self, logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        """Weight the body contacts and the termination equally."""
        errors = nn.functional.binary_cross_entropy_with_logits(logits, labels, reduction="none")
        return errors[..., :-1].mean(dim=-1) + errors[..., -1]

    def _contacts(self, labels: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return the contact events of the undesired-contact bodies and of the feet."""
        contacts = labels[..., :-1] > 0.5
        return contacts[..., : self.num_undesired_contacts], contacts[..., self.num_undesired_contacts :]
