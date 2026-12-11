"""pikachu_v038 本地训练组件：mdp。"""

import math
from typing import TYPE_CHECKING

import torch

from mjlab.envs import mdp as common
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.sensor import ContactSensor
from mjlab.utils.lab_api.math import (
  quat_apply,
  quat_apply_inverse,
  wrap_to_pi,
  yaw_quat,
)

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv


def straight_walking_mask(env: "ManagerBasedRlEnv") -> torch.Tensor:
  command = env.command_manager.get_command("twist")
  assert command is not None
  # Release the constraint gradually for lateral motion and turning.
  straight = (1 - command[:, 1].abs() / 0.15).clamp(0, 1)
  straight *= (1 - command[:, 2].abs() / 0.3).clamp(0, 1)
  return straight * (command[:, 0].abs() > 0.05)


def straight_hip_roll(
  env: "ManagerBasedRlEnv",
  asset_cfg: SceneEntityCfg,
  deadzone: float = 0.14,
  std: float = 0.10,
) -> torch.Tensor:
  """Allow balance excursions but penalize sustained large straight gait roll."""
  position = env.scene[asset_cfg.name].data.joint_pos[:, asset_cfg.joint_ids]
  excess = (position.abs() - deadzone).clamp_min(0)
  return (excess / std).square().mean(-1) * straight_walking_mask(env)


def straight_stance_width_max(
  env: "ManagerBasedRlEnv",
  asset_cfg: SceneEntityCfg,
  max_distance: float = 0.20,
  std: float = 0.04,
) -> torch.Tensor:
  """Upper bound at double support, without pulling the airborne foot outward."""
  robot = env.scene[asset_cfg.name]
  positions = robot.data.site_pos_w[:, asset_cfg.site_ids]
  delta = quat_apply_inverse(
    yaw_quat(robot.data.root_link_quat_w), positions[:, 0] - positions[:, 1]
  )
  excess = (delta[:, 1].abs() - max_distance).clamp_min(0)
  sensor = env.scene["feet_ground_contact"]
  assert isinstance(sensor, ContactSensor)
  support = (sensor.data.found > 0).all(-1)
  return (excess / std).square() * support * straight_walking_mask(env)


def _foot_forward_yaw(
  env: "ManagerBasedRlEnv", asset_cfg: SceneEntityCfg
) -> torch.Tensor:
  """World yaw of each selected body's local +x axis (foot forward)."""
  robot = env.scene[asset_cfg.name]
  quaternion = robot.data.body_link_quat_w[:, asset_cfg.body_ids]
  forward = torch.zeros(*quaternion.shape[:-1], 3, device=quaternion.device)
  forward[..., 0] = 1.0
  rotated = quat_apply(quaternion, forward)
  return torch.atan2(rotated[..., 1], rotated[..., 0])


def foot_yaw_alignment(
  env: "ManagerBasedRlEnv",
  asset_cfg: SceneEntityCfg,
  sensor_name: str,
  deadzone: float = 0.04,
  std: float = 0.10,
) -> torch.Tensor:
  """Penalize stance feet whose forward axis is not parallel to the base.

  The V035 foot capsules run along the ankle link's local +x. A positive
  ``toe_in`` on the diagnostic recorder means both toes point inward, which
  this term removes once it exceeds ``deadzone``. Only feet in contact are
  scored, and only while the command is a straight walk, so swing yaw and
  deliberate turning are left alone.
  """
  robot = env.scene[asset_cfg.name]
  foot_yaw = _foot_forward_yaw(env, asset_cfg)
  base_forward = torch.zeros(env.num_envs, 3, device=env.device)
  base_forward[:, 0] = 1.0
  rotated = quat_apply(robot.data.root_link_quat_w, base_forward)
  base_yaw = torch.atan2(rotated[:, 1], rotated[:, 0])
  error = wrap_to_pi(foot_yaw - base_yaw[:, None])

  sensor = env.scene[sensor_name]
  assert isinstance(sensor, ContactSensor)
  found = sensor.data.found
  assert found is not None
  names = asset_cfg.body_names
  if not names:
    raise ValueError("foot_yaw_alignment needs named foot bodies")
  if isinstance(names, str):
    names = (names,)
  columns = [sensor.primary_names.index(name) for name in names]
  support = found[:, columns] > 0

  excess = (error.abs() - deadzone).clamp_min(0)
  cost = (excess / std).square() * support
  return cost.sum(-1) / support.sum(-1).clamp_min(1) * straight_walking_mask(env)


def standing_mask(
  env: "ManagerBasedRlEnv", command_name: str = "twist", threshold: float = 0.05
) -> torch.Tensor:
  command = env.command_manager.get_command(command_name)
  assert command is not None
  return (
    torch.linalg.vector_norm(command[:, :2], dim=-1) + command[:, 2].abs() <= threshold
  )


def arm_position_window(
  env: "ManagerBasedRlEnv",
  asset_cfg: SceneEntityCfg,
  bounds_degrees: tuple[tuple[float, float], ...],
) -> torch.Tensor:
  """Mean squared excess beyond absolute, asymmetric joint windows.

  Normalize each excess by that window's half-width. Only actual positions
  are read: policy outputs, actuator targets and mechanical limits are intact.
  """
  robot = env.scene[asset_cfg.name]
  positions = robot.data.joint_pos[:, asset_cfg.joint_ids]
  if len(bounds_degrees) != positions.shape[-1] or any(
    low >= high for low, high in bounds_degrees
  ):
    raise ValueError("Each selected joint needs one increasing position window")
  bounds = positions.new_tensor(bounds_degrees) * (math.pi / 180)
  low, high = bounds.unbind(-1)
  half_width = (high - low) / 2
  excess = (low - positions).clamp_min(0) + (positions - high).clamp_min(0)
  return (excess / half_width).square().mean(-1)


def arm_leg_clearance(
  env: "ManagerBasedRlEnv", sensor_name: str, clearance: float = 0.01
) -> torch.Tensor:
  """Penalize closest mesh contacts within the detection-only gap zone."""
  if clearance <= 0:
    raise ValueError("clearance must be positive")
  sensor = env.scene[sensor_name]
  assert isinstance(sensor, ContactSensor)
  data = sensor.data
  assert data.found is not None and data.dist is not None
  shortfall = (1.0 - data.dist / clearance).clamp_min(0)
  return (shortfall.square() * (data.found > 0)).sum(-1)


def standing_joint_velocity(
  env: "ManagerBasedRlEnv", asset_cfg: SceneEntityCfg, velocity_std: float = 1.0
) -> torch.Tensor:
  velocity = env.scene[asset_cfg.name].data.joint_vel[:, asset_cfg.joint_ids]
  return (velocity / velocity_std).square().mean(-1) * standing_mask(env)


def standing_base_motion(env: "ManagerBasedRlEnv") -> torch.Tensor:
  data = env.scene["robot"].data
  linear = (data.root_link_lin_vel_w / 0.05).square().sum(-1)
  angular = (data.root_link_ang_vel_w / 0.15).square().sum(-1)
  # Preserve strong curvature near zero without letting a fall's large speed
  # dominate the whole return and make short episodes artificially attractive.
  return torch.log1p(linear + angular) * standing_mask(env)


def standing_foot_motion(
  env: "ManagerBasedRlEnv", asset_cfg: SceneEntityCfg, velocity_std: float = 0.03
) -> torch.Tensor:
  velocity = env.scene[asset_cfg.name].data.site_lin_vel_w[:, asset_cfg.site_ids]
  motion = (velocity / velocity_std).square().sum(-1).mean(-1)
  return torch.log1p(motion) * standing_mask(env)


def standing_support(env: "ManagerBasedRlEnv", sensor_name: str) -> torch.Tensor:
  sensor = env.scene[sensor_name]
  assert isinstance(sensor, ContactSensor)
  found = sensor.data.found
  assert found is not None
  return (found == 0).float().mean(-1) * standing_mask(env)


def push_moving_robots(
  env: "ManagerBasedRlEnv",
  env_ids: torch.Tensor | None,
  velocity_range: dict[str, tuple[float, float]],
) -> None:
  """Keep walking perturbations without kicking zero-command standing samples."""
  if env_ids is None:
    env_ids = torch.arange(env.num_envs, device=env.device)
  moving = env_ids[~standing_mask(env)[env_ids]]
  if moving.numel():
    common.push_by_setting_velocity(env, moving, velocity_range)


class heading_rate_tracking:
  """Match a low-passed base yaw rate against the commanded ``wz``.

  ``track_angular_velocity`` compares the instantaneous yaw rate, but a walking
  gait swings it by ±0.7 rad/s. That oscillation dominates the exponential and
  leaves almost no gradient for the *mean* turn rate — the quantity that makes
  the robot walk in a straight line. Filtering first keeps a straight-walking
  agent close to full reward while still charging a sustained bias.

  The term is gated to moving commands (``movement_threshold``): a zero-command
  env would otherwise collect the full reward for standing still, which is the
  standing local optimum this repository has already been bitten by.
  """

  def __init__(self, cfg: RewardTermCfg, env: "ManagerBasedRlEnv"):
    self._ema = torch.zeros(env.num_envs, device=env.device)

  def reset(self, env_ids: torch.Tensor | slice | None) -> None:
    if env_ids is None:
      env_ids = slice(None)
    self._ema[env_ids] = 0.0

  def __call__(
    self,
    env: "ManagerBasedRlEnv",
    command_name: str = "twist",
    alpha: float = 0.04,
    std: float = 0.15,
    movement_threshold: float = 0.05,
  ) -> torch.Tensor:
    command = env.command_manager.get_command(command_name)
    assert command is not None
    wz = env.scene["robot"].data.root_link_ang_vel_b[:, 2]
    self._ema = self._ema + alpha * (wz - self._ema)
    error = self._ema - command[:, 2]
    moving = command.abs().amax(dim=-1) > movement_threshold
    return torch.exp(-error.square() / std**2) * moving.float()


class joint_bias_penalty:
  """Charge the low-passed *bias* of selected joints during straight walking.

  ``straight_hip_roll`` only charges |hip_roll| past a 0.14 rad deadzone, so the
  sustained ±5° toe-in the R07 policy settled on cost nothing. The foot-yaw
  term cannot fix that either: it scores the foot body's forward axis, so the
  policy can satisfy it and still hold a skewed stance -- splay both legs with
  hip_roll while twisting the toes back in with hip_yaw, which is where the
  20000-iteration full run converged (±14° hip_roll, ∓16° hip_yaw).

  Filtering first removes the gait oscillation and leaves the persistent bias,
  whose target in a neutral stance is exactly zero for both hips. The term is
  gated to straight walks so deliberate turns and lateral motion are free.
  """

  def __init__(self, cfg: RewardTermCfg, env: "ManagerBasedRlEnv"):
    asset_cfg = cfg.params["asset_cfg"]
    asset = env.scene[asset_cfg.name]
    joint_ids, _ = asset.find_joints(asset_cfg.joint_names)
    if not joint_ids:
      raise ValueError(f"joint_bias_penalty matched no joints in {asset_cfg}")
    self._asset_name = asset_cfg.name
    self._joint_ids = torch.tensor(joint_ids, device=env.device, dtype=torch.long)
    self._ema = torch.zeros(env.num_envs, len(joint_ids), device=env.device)

  def reset(self, env_ids: torch.Tensor | slice | None) -> None:
    if env_ids is None:
      env_ids = slice(None)
    self._ema[env_ids] = 0.0

  def __call__(
    self,
    env: "ManagerBasedRlEnv",
    asset_cfg: SceneEntityCfg,
    alpha: float = 0.04,
    std: float = 0.06,
  ) -> torch.Tensor:
    position = env.scene[self._asset_name].data.joint_pos[:, self._joint_ids]
    self._ema = self._ema + alpha * (position - self._ema)
    cost = (self._ema / std).square().mean(-1)
    return cost * straight_walking_mask(env)
