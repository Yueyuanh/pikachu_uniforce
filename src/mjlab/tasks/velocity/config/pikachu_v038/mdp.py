"""V038-specific costs expressed in its redesigned coordinates."""

import torch

from mjlab.entity import Entity
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.sensor import ContactSensor

_DEFAULT_ASSET_CFG = SceneEntityCfg("robot")


def low_speed_progress_deficit(
  env,
  command_name: str,
  min_speed: float,
  max_speed: float,
  normalization_floor: float,
  max_angular_speed: float = 0.02,
  max_deficit: float = 2.0,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
):
  """Penalize failing to make commanded progress in the low-speed regime.

  Exponential velocity tracking gives a nearly maximal reward for standing at
  small nonzero commands. This one-sided companion retains a useful gradient
  at zero achieved speed, but becomes exactly zero at and above the commanded
  progress. True standing and commands outside the V038 low-speed band are not
  affected.
  """
  if not 0.0 < min_speed < max_speed:
    raise ValueError("low-speed bounds must be positive and increasing")
  if normalization_floor <= 0.0:
    raise ValueError("normalization_floor must be positive")
  if max_angular_speed < 0.0:
    raise ValueError("max_angular_speed must be non-negative")
  if max_deficit <= 0.0:
    raise ValueError("max_deficit must be positive")

  asset: Entity = env.scene[asset_cfg.name]
  command = env.command_manager.get_command(command_name)
  assert command is not None, f"Command '{command_name}' not found."

  command_xy = command[:, :2]
  command_speed = torch.norm(command_xy, dim=1)
  direction = command_xy / command_speed.clamp_min(1.0e-6).unsqueeze(1)
  achieved_progress = torch.sum(
    asset.data.root_link_lin_vel_b[:, :2] * direction, dim=1
  )
  active = (
    (command_speed >= min_speed)
    & (command_speed <= max_speed)
    & (torch.abs(command[:, 2]) <= max_angular_speed)
  )
  scale = command_speed.clamp_min(normalization_floor)
  deficit = torch.clamp(
    (command_speed - achieved_progress) / scale, min=0.0, max=max_deficit
  )
  cost = torch.square(deficit) * active.float()

  n_active = active.sum().clamp(min=1)
  env.extras["log"]["Metrics/low_speed_progress"] = (
    achieved_progress * active.float()
  ).sum() / n_active
  env.extras["log"]["Metrics/low_speed_deficit"] = cost.sum() / n_active
  return cost


def _standing_mask(env, command_name: str, command_threshold: float):
  command = env.command_manager.get_command(command_name)
  assert command is not None, f"Command '{command_name}' not found."
  magnitude = torch.norm(command[:, :2], dim=1) + torch.abs(command[:, 2])
  return (magnitude < command_threshold).float()


def standing_joint_velocity(
  env,
  asset_cfg: SceneEntityCfg,
  command_name: str,
  command_threshold: float,
  velocity_std: float = 1.0,
):
  velocity = env.scene[asset_cfg.name].data.joint_vel[:, asset_cfg.joint_ids]
  return torch.square(velocity / velocity_std).mean(-1) * _standing_mask(
    env, command_name, command_threshold
  )


def standing_base_motion(env, command_name: str, command_threshold: float):
  data = env.scene["robot"].data
  linear = torch.square(data.root_link_lin_vel_w / 0.05).sum(-1)
  angular = torch.square(data.root_link_ang_vel_w / 0.15).sum(-1)
  return torch.log1p(linear + angular) * _standing_mask(
    env, command_name, command_threshold
  )


def standing_foot_motion(
  env,
  asset_cfg: SceneEntityCfg,
  command_name: str,
  command_threshold: float,
  velocity_std: float = 0.03,
):
  velocity = env.scene[asset_cfg.name].data.site_lin_vel_w[:, asset_cfg.site_ids]
  motion = torch.square(velocity / velocity_std).sum(-1).mean(-1)
  return torch.log1p(motion) * _standing_mask(env, command_name, command_threshold)


def standing_support(
  env, sensor_name: str, command_name: str, command_threshold: float
):
  sensor = env.scene[sensor_name]
  assert isinstance(sensor, ContactSensor)
  assert sensor.data.found is not None
  missing_support = (sensor.data.found == 0).float().mean(-1)
  return missing_support * _standing_mask(env, command_name, command_threshold)


def joint_window_cost(
  env, asset_cfg, lower: tuple[float, ...], upper: tuple[float, ...]
):
  position = env.scene[asset_cfg.name].data.joint_pos[:, asset_cfg.joint_ids]
  low = position.new_tensor(lower)
  high = position.new_tensor(upper)
  if position.shape[-1] != low.numel() or low.shape != high.shape:
    raise ValueError("joint window and selected joints must have identical dimensions")
  return (
    ((low - position).clamp_min(0) + (position - high).clamp_min(0)).square().sum(-1)
  )
