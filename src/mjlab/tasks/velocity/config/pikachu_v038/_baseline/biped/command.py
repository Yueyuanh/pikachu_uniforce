"""pikachu_v038 本地训练组件：command。"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from mjlab.tasks.velocity.mdp import (
  UniformVelocityCommand,
  UniformVelocityCommandCfg,
)
from mjlab.utils.lab_api.math import wrap_to_pi


@dataclass(kw_only=True)
class HeadingHoldVelocityCommandCfg(UniformVelocityCommandCfg):
  """Velocity command that holds the heading of straight segments."""

  hold_straight_heading: bool = True
  """Enable the proportional heading loop for forward/backward buckets."""

  heading_hold_stiffness: float = 1.0
  """Proportional gain [1/s]: ``wz = gain * wrap(target - heading)``."""

  def build(self, env) -> "HeadingHoldVelocityCommand":
    return HeadingHoldVelocityCommand(self, env)


class HeadingHoldVelocityCommand(UniformVelocityCommand):
  cfg: HeadingHoldVelocityCommandCfg

  def __init__(self, cfg: HeadingHoldVelocityCommandCfg, env) -> None:
    super().__init__(cfg, env)
    self._hold = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
    # Reset 只打标记：``command_manager.reset`` 在 ``sim.forward()`` 之前执行，
    # 那一刻 ``heading_w`` 还是上一回合的朝向，直接读会把目标定成随机角。
    self._armed = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
    self._target = torch.zeros(self.num_envs, device=self.device)

  def hold_current_heading(self, env_ids: torch.Tensor | None = None) -> None:
    """Freeze the current heading as the target for the selected envs.

    Only valid once the sim has been forwarded (post-reset or mid-episode).
    """
    if env_ids is None:
      env_ids = torch.arange(self.num_envs, device=self.device)
    self._hold[env_ids] = True
    self._armed[env_ids] = False
    self._target[env_ids] = self.robot.data.heading_w[env_ids]

  def _resample_command(self, env_ids: torch.Tensor) -> None:
    super()._resample_command(env_ids)
    self._hold[env_ids] = False
    self._armed[env_ids] = False
    if not self.cfg.hold_straight_heading:
      return
    straight = (
      self.is_forward_env[env_ids] | self.is_backward_env[env_ids]
    ) & ~self.is_standing_env[env_ids]
    self._armed[env_ids[straight]] = True

  def _update_command(self, env_ids: torch.Tensor | None = None) -> None:
    super()._update_command(env_ids)
    if not self.cfg.hold_straight_heading:
      return
    armed = self._armed.nonzero(as_tuple=False).flatten()
    if len(armed) > 0:
      # 这里已经是 reset 之后的 ``sim.forward()`` 之后，朝向可信。
      self.hold_current_heading(armed)
    if not self._hold.any():
      return
    ids = self._hold.nonzero(as_tuple=False).flatten()
    error = wrap_to_pi(self._target[ids] - self.robot.data.heading_w[ids])
    low, high = self.cfg.ranges.ang_vel_z
    self.vel_command_b[ids, 2] = torch.clip(
      self.cfg.heading_hold_stiffness * error, min=low, max=high
    )
