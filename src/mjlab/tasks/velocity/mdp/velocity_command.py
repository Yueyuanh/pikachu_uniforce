from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np
import torch

from mjlab.entity import Entity
from mjlab.managers.command_manager import CommandTerm, CommandTermCfg
from mjlab.utils.lab_api.math import (
  matrix_from_quat,
  wrap_to_pi,
)

if TYPE_CHECKING:
  import viser

  from mjlab.envs.manager_based_rl_env import ManagerBasedRlEnv
  from mjlab.viewer.debug_visualizer import DebugVisualizer


class UniformVelocityCommand(CommandTerm):
  cfg: UniformVelocityCommandCfg

  def __init__(self, cfg: UniformVelocityCommandCfg, env: ManagerBasedRlEnv):
    super().__init__(cfg, env)

    if self.cfg.heading_command and self.cfg.ranges.heading is None:
      raise ValueError("heading_command=True but ranges.heading is set to None.")
    if self.cfg.ranges.heading and not self.cfg.heading_command:
      raise ValueError("ranges.heading is set but heading_command=False.")

    self.robot: Entity = env.scene[cfg.entity_name]

    self.vel_command_b = torch.zeros(self.num_envs, 3, device=self.device)
    self.vel_command_w = torch.zeros(self.num_envs, 3, device=self.device)
    self.heading_target = torch.zeros(self.num_envs, device=self.device)
    self.heading_error = torch.zeros(self.num_envs, device=self.device)
    self.is_heading_env = torch.zeros(
      self.num_envs, dtype=torch.bool, device=self.device
    )
    self.is_standing_env = torch.zeros_like(self.is_heading_env)
    self.is_world_env = torch.zeros_like(self.is_heading_env)
    self.is_forward_env = torch.zeros_like(self.is_heading_env)
    self.is_backward_env = torch.zeros_like(self.is_heading_env)
    self.is_lateral_env = torch.zeros_like(self.is_heading_env)
    self.is_low_speed_env = torch.zeros_like(self.is_heading_env)

    self.metrics["error_vel_xy"] = torch.zeros(self.num_envs, device=self.device)
    self.metrics["error_vel_x"] = torch.zeros(self.num_envs, device=self.device)
    self.metrics["error_vel_y"] = torch.zeros(self.num_envs, device=self.device)
    self.metrics["error_vel_yaw"] = torch.zeros(self.num_envs, device=self.device)

    # Set by create_gui() when the viewer is active.
    self._joystick_enabled: viser.GuiCheckboxHandle | None = None
    self._joystick_sliders: list[viser.GuiSliderHandle] = []
    self._joystick_get_env_idx: Callable[[], int] | None = None
    self.recording_velocity_override: tuple[int, torch.Tensor] | None = None

  @property
  def command(self) -> torch.Tensor:
    return self.vel_command_b

  def _update_metrics(self) -> None:
    max_command_time = self.cfg.resampling_time_range[1]
    max_command_step = max_command_time / self._env.step_dt
    velocity_error = (
      self.vel_command_b[:, :2] - self.robot.data.root_link_lin_vel_b[:, :2]
    )
    self.metrics["error_vel_xy"] += (
      torch.norm(velocity_error, dim=-1) / max_command_step
    )
    self.metrics["error_vel_x"] += torch.abs(velocity_error[:, 0]) / max_command_step
    self.metrics["error_vel_y"] += torch.abs(velocity_error[:, 1]) / max_command_step
    self.metrics["error_vel_yaw"] += (
      torch.abs(self.vel_command_b[:, 2] - self.robot.data.root_link_ang_vel_b[:, 2])
      / max_command_step
    )

  def _resample_command(self, env_ids: torch.Tensor) -> None:
    r = torch.empty(len(env_ids), device=self.device)
    self.vel_command_b[env_ids, 0] = r.uniform_(*self.cfg.ranges.lin_vel_x)
    self.vel_command_b[env_ids, 1] = r.uniform_(*self.cfg.ranges.lin_vel_y)
    self.vel_command_b[env_ids, 2] = r.uniform_(*self.cfg.ranges.ang_vel_z)
    if self.cfg.heading_command:
      assert self.cfg.ranges.heading is not None
      self.heading_target[env_ids] = r.uniform_(*self.cfg.ranges.heading)
      self.is_heading_env[env_ids] = r.uniform_(0.0, 1.0) <= self.cfg.rel_heading_envs
    self.is_standing_env[env_ids] = r.uniform_(0.0, 1.0) <= self.cfg.rel_standing_envs

    # Randomly assign world-frame envs.
    self.is_world_env[env_ids] = r.uniform_(0.0, 1.0) <= self.cfg.rel_world_envs
    # Copy sampled velocities as world-frame reference for world envs.
    self.vel_command_w[env_ids] = self.vel_command_b[env_ids]

    # Mutually exclusive directional buckets provide explicit coverage for
    # straight forward, backward, and lateral locomotion.
    directional_sample = r.uniform_(0.0, 1.0)
    forward_end = self.cfg.rel_forward_envs
    backward_end = forward_end + self.cfg.rel_backward_envs
    lateral_end = backward_end + self.cfg.rel_lateral_envs
    low_speed_end = lateral_end + self.cfg.rel_low_speed_envs
    self.is_forward_env[env_ids] = directional_sample < forward_end
    self.is_backward_env[env_ids] = (directional_sample >= forward_end) & (
      directional_sample < backward_end
    )
    self.is_lateral_env[env_ids] = (directional_sample >= backward_end) & (
      directional_sample < lateral_end
    )
    self.is_low_speed_env[env_ids] = (directional_sample >= lateral_end) & (
      directional_sample < low_speed_end
    )

    directional = (
      self.is_forward_env[env_ids]
      | self.is_backward_env[env_ids]
      | self.is_lateral_env[env_ids]
      | self.is_low_speed_env[env_ids]
    )
    # Heading/world transforms would overwrite the pure directional commands.
    self.is_heading_env[env_ids] &= ~directional
    self.is_world_env[env_ids] &= ~directional

    fwd_ids = env_ids[self.is_forward_env[env_ids]]
    if len(fwd_ids) > 0:
      max_forward = max(self.cfg.ranges.lin_vel_x[1], 0.0)
      min_forward = min(self.cfg.min_forward_speed, max_forward)
      self.vel_command_b[fwd_ids, 0] = (
        self.vel_command_b[fwd_ids, 0].abs().clamp(min=min_forward, max=max_forward)
      )
      self.vel_command_b[fwd_ids, 1] = 0.0
      self.vel_command_b[fwd_ids, 2] = 0.0

    back_ids = env_ids[self.is_backward_env[env_ids]]
    if len(back_ids) > 0:
      max_backward = max(-self.cfg.ranges.lin_vel_x[0], 0.0)
      min_backward = min(self.cfg.min_backward_speed, max_backward)
      self.vel_command_b[back_ids, 0] = (
        -self.vel_command_b[back_ids, 0]
        .abs()
        .clamp(
          min=min_backward,
          max=max_backward,
        )
      )
      self.vel_command_b[back_ids, 1] = 0.0
      self.vel_command_b[back_ids, 2] = 0.0

    lateral_ids = env_ids[self.is_lateral_env[env_ids]]
    if len(lateral_ids) > 0:
      sampled_y = self.vel_command_b[lateral_ids, 1]
      direction = torch.where(sampled_y >= 0.0, 1.0, -1.0)
      limits = torch.where(
        direction > 0.0,
        torch.full_like(sampled_y, self.cfg.ranges.lin_vel_y[1]),
        torch.full_like(sampled_y, -self.cfg.ranges.lin_vel_y[0]),
      )
      minimum = torch.minimum(
        limits, torch.full_like(limits, self.cfg.min_lateral_speed)
      )
      magnitude = torch.maximum(torch.minimum(sampled_y.abs(), limits), minimum)
      self.vel_command_b[lateral_ids, 0] = 0.0
      self.vel_command_b[lateral_ids, 1] = direction * magnitude
      self.vel_command_b[lateral_ids, 2] = 0.0

    low_speed_ids = env_ids[self.is_low_speed_env[env_ids]]
    if len(low_speed_ids) > 0:
      direction = torch.where(
        self.vel_command_b[low_speed_ids, 0] >= 0.0,
        1.0,
        -1.0,
      )
      magnitude = torch.empty(len(low_speed_ids), device=self.device).uniform_(
        *self.cfg.low_speed_range
      )
      self.vel_command_b[low_speed_ids, 0] = direction * magnitude
      self.vel_command_b[low_speed_ids, 1:] = 0.0

  def reset(self, env_ids: torch.Tensor | slice | None) -> dict[str, float]:
    extras = super().reset(env_ids)
    if self.cfg.init_velocity_prob > 0.0:
      assert isinstance(env_ids, torch.Tensor)
      r = torch.empty(len(env_ids), device=self.device)
      init_ids = env_ids[r.uniform_(0.0, 1.0) < self.cfg.init_velocity_prob]
      if len(init_ids) > 0:
        # Start these envs already moving at the commanded planar velocity.
        # Safe pre-forward: the body-frame write reads orientation from qpos.
        vel_b = torch.zeros(len(init_ids), 6, device=self.device)
        vel_b[:, :2] = self.vel_command_b[init_ids, :2]
        vel_b[:, 5] = self.vel_command_b[init_ids, 2]
        self.robot.write_root_link_velocity_b_to_sim(vel_b, env_ids=init_ids)
    return extras

  def _update_command(self, env_ids: torch.Tensor | None = None) -> None:
    # Pure function of the current state; refreshing all envs is safe.
    del env_ids
    if self.cfg.heading_command:
      self.heading_error = wrap_to_pi(self.heading_target - self.robot.data.heading_w)
      heading_ids = self.is_heading_env.nonzero(as_tuple=False).flatten()
      self.vel_command_b[heading_ids, 2] = torch.clip(
        self.cfg.heading_control_stiffness * self.heading_error[heading_ids],
        min=self.cfg.ranges.ang_vel_z[0],
        max=self.cfg.ranges.ang_vel_z[1],
      )
    # World-frame envs: rotate world-frame linear vel into body frame.
    if self.is_world_env.any():
      w_ids = self.is_world_env.nonzero(as_tuple=False).flatten()
      heading = self.robot.data.heading_w[w_ids]
      cos_h = torch.cos(heading)
      sin_h = torch.sin(heading)
      vx_w = self.vel_command_w[w_ids, 0]
      vy_w = self.vel_command_w[w_ids, 1]
      self.vel_command_b[w_ids, 0] = cos_h * vx_w + sin_h * vy_w
      self.vel_command_b[w_ids, 1] = -sin_h * vx_w + cos_h * vy_w

    standing_env_ids = self.is_standing_env.nonzero(as_tuple=False).flatten()
    self.vel_command_b[standing_env_ids, :] = 0.0
    self.vel_command_w[standing_env_ids, :] = 0.0

  # GUI.

  def set_recording_velocity_override(
    self, env_idx: int, velocity: tuple[float, float, float]
  ) -> None:
    """Pin one env's body-frame command without changing training ranges."""
    value = torch.tensor(velocity, device=self.device, dtype=self.vel_command_b.dtype)
    self.recording_velocity_override = (env_idx, value)
    self.vel_command_b[env_idx] = value

  def create_gui(
    self,
    name: str,
    server: viser.ViserServer,
    get_env_idx: Callable[[], int],
    on_change: Callable[[], None] | None = None,
    request_action: Callable[[str, Any], None] | None = None,
  ) -> None:
    """Create velocity joystick sliders in the Viser viewer."""
    from viser import Icon

    ranges = self.cfg.ranges

    axes = [
      ("lin_vel_x", ranges.lin_vel_x[1]),
      ("lin_vel_y", ranges.lin_vel_y[1]),
      ("ang_vel_z", ranges.ang_vel_z[1]),
    ]
    sliders: list = []

    with server.gui.add_folder(name.capitalize()):
      enabled = server.gui.add_checkbox("Enable", initial_value=False)

      for label, max_val in axes:
        # The commanded range upper bound can legitimately be above the slider
        # window (e.g. >10) or below 0.1 (e.g. 0 for a forward-only task), so
        # clamp the initial value and allow a zero lower bound.
        max_input = server.gui.add_slider(
          f"Max {label}",
          initial_value=float(min(max(max_val, 0.0), 10.0)),
          step=0.1,
          min=0.0,
          max=10.0,
        )
        slider = server.gui.add_slider(
          label,
          min=-max_val,
          max=max_val,
          step=0.05,
          initial_value=0.0,
        )

        @max_input.on_update
        def _(_ev, _s=slider, _m=max_input) -> None:
          _s.min = -_m.value
          _s.max = _m.value

        sliders.append(slider)

      zero_btn = server.gui.add_button("Zero", icon=Icon.SQUARE_X)

      @zero_btn.on_click
      def _(_) -> None:
        for s in sliders:
          s.value = 0.0

    # Store GUI state for compute() override.
    self._joystick_enabled = enabled
    self._joystick_sliders = sliders
    self._joystick_get_env_idx = get_env_idx

  def compute(
    self, dt: float | torch.Tensor, env_ids: torch.Tensor | None = None
  ) -> None:
    super().compute(dt, env_ids)
    if self._joystick_enabled is not None and self._joystick_enabled.value:
      assert self._joystick_get_env_idx is not None
      idx = self._joystick_get_env_idx()
      for i, s in enumerate(self._joystick_sliders):
        self.vel_command_b[idx, i] = s.value
    if self.recording_velocity_override is not None:
      idx, value = self.recording_velocity_override
      self.vel_command_b[idx] = value

  # Visualization.

  def _debug_vis_impl(self, visualizer: "DebugVisualizer") -> None:
    """Draw velocity command and actual velocity arrows."""
    env_indices = visualizer.get_env_indices(self.num_envs)
    if not env_indices:
      return

    cmds = self.command.cpu().numpy()
    base_pos_ws = self.robot.data.root_link_pos_w.cpu().numpy()
    base_quat_w = self.robot.data.root_link_quat_w
    base_mat_ws = matrix_from_quat(base_quat_w).cpu().numpy()
    lin_vel_bs = self.robot.data.root_link_lin_vel_b.cpu().numpy()
    ang_vel_bs = self.robot.data.root_link_ang_vel_b.cpu().numpy()

    scale = self.cfg.viz.scale
    z_offset = self.cfg.viz.z_offset

    for batch in env_indices:
      base_pos_w = base_pos_ws[batch]
      base_mat_w = base_mat_ws[batch]
      cmd = cmds[batch]
      lin_vel_b = lin_vel_bs[batch]
      ang_vel_b = ang_vel_bs[batch]

      # Skip if robot appears uninitialized (at origin).
      if np.linalg.norm(base_pos_w) < 1e-6:
        continue

      # Helper to transform local to world coordinates.
      def local_to_world(
        vec: np.ndarray, pos: np.ndarray = base_pos_w, mat: np.ndarray = base_mat_w
      ) -> np.ndarray:
        return pos + mat @ vec

      # Command linear velocity arrow (blue).
      cmd_lin_from = local_to_world(np.array([0, 0, z_offset]) * scale)
      cmd_lin_to = local_to_world(
        (np.array([0, 0, z_offset]) + np.array([cmd[0], cmd[1], 0])) * scale
      )
      visualizer.add_arrow(
        cmd_lin_from, cmd_lin_to, color=(0.2, 0.2, 0.6, 0.6), width=0.015
      )

      # Command angular velocity arrow (green).
      cmd_ang_from = cmd_lin_from
      cmd_ang_to = local_to_world(
        (np.array([0, 0, z_offset]) + np.array([0, 0, cmd[2]])) * scale
      )
      visualizer.add_arrow(
        cmd_ang_from, cmd_ang_to, color=(0.2, 0.6, 0.2, 0.6), width=0.015
      )

      # Actual linear velocity arrow (cyan).
      act_lin_from = local_to_world(np.array([0, 0, z_offset]) * scale)
      act_lin_to = local_to_world(
        (np.array([0, 0, z_offset]) + np.array([lin_vel_b[0], lin_vel_b[1], 0])) * scale
      )
      visualizer.add_arrow(
        act_lin_from, act_lin_to, color=(0.0, 0.6, 1.0, 0.7), width=0.015
      )

      # Actual angular velocity arrow (light green).
      act_ang_from = act_lin_from
      act_ang_to = local_to_world(
        (np.array([0, 0, z_offset]) + np.array([0, 0, ang_vel_b[2]])) * scale
      )
      visualizer.add_arrow(
        act_ang_from, act_ang_to, color=(0.0, 1.0, 0.4, 0.7), width=0.015
      )


@dataclass(kw_only=True)
class UniformVelocityCommandCfg(CommandTermCfg):
  entity_name: str
  heading_command: bool = False
  heading_control_stiffness: float = 1.0
  rel_standing_envs: float = 0.0
  rel_heading_envs: float = 1.0
  rel_world_envs: float = 0.0
  """Fraction of environments that use world-frame velocity commands.
  World-frame envs sample linear velocity in world frame and rotate to body
  frame each step, so the command direction stays fixed in the world."""
  rel_forward_envs: float = 0.0
  """Fraction of environments that receive forward-only commands (positive
  lin_vel_x, zero lin_vel_y and ang_vel_z). Increases training coverage for
  straight-line walking, which is important for stair climbing."""
  rel_backward_envs: float = 0.0
  """Fraction receiving backward-only commands. Directional fractions are
  sampled as mutually exclusive buckets."""
  rel_lateral_envs: float = 0.0
  """Fraction receiving left/right lateral-only commands. Directional
  fractions are sampled as mutually exclusive buckets."""
  rel_low_speed_envs: float = 0.0
  """Fraction receiving pure forward/backward commands in ``low_speed_range``."""
  low_speed_range: tuple[float, float] = (0.05, 0.2)
  """Dedicated non-zero low-speed magnitude interval in m/s."""
  min_forward_speed: float = 0.3
  """Minimum speed magnitude for forward-only samples in m/s."""
  min_backward_speed: float = 0.3
  """Minimum speed magnitude for backward-only samples in m/s."""
  min_lateral_speed: float = 0.2
  """Minimum speed magnitude for lateral-only samples in m/s."""
  init_velocity_prob: float = 0.0
  """Probability that an env starts its episode already moving at its sampled
  planar command velocity. Applied on reset only."""

  @dataclass
  class Ranges:
    lin_vel_x: tuple[float, float]
    lin_vel_y: tuple[float, float]
    ang_vel_z: tuple[float, float]
    heading: tuple[float, float] | None = None

  ranges: Ranges

  @dataclass
  class VizCfg:
    z_offset: float = 0.2
    scale: float = 0.5

  viz: VizCfg = field(default_factory=VizCfg)

  def build(self, env: ManagerBasedRlEnv) -> UniformVelocityCommand:
    return UniformVelocityCommand(self, env)

  def __post_init__(self):
    if self.heading_command and self.ranges.heading is None:
      raise ValueError(
        "The velocity command has heading commands active (heading_command=True) but "
        "the `ranges.heading` parameter is set to None."
      )
    directional_fractions = (
      self.rel_forward_envs,
      self.rel_backward_envs,
      self.rel_lateral_envs,
      self.rel_low_speed_envs,
    )
    if any(fraction < 0.0 for fraction in directional_fractions):
      raise ValueError("Directional environment fractions must be non-negative.")
    if sum(directional_fractions) > 1.0:
      raise ValueError("Directional environment fractions must sum to at most 1.0.")
    if not 0.0 <= self.low_speed_range[0] < self.low_speed_range[1]:
      raise ValueError("low_speed_range must be a positive increasing interval")
    directional_min_speeds = (
      self.min_forward_speed,
      self.min_backward_speed,
      self.min_lateral_speed,
    )
    if any(speed < 0.0 for speed in directional_min_speeds):
      raise ValueError("Directional minimum speeds must be non-negative.")
