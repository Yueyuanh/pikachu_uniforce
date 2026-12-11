"""pikachu_v038 本地训练组件：mdp。"""

from typing import TYPE_CHECKING, cast

import torch
import torch.nn.functional as F

from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.tasks.pikachu_foot_telemetry import (
  SOLE_COMPLIANCE_M,
  FootSensorGrid,
  build_foot_sensor_grid,
)
from mjlab.utils.lab_api.math import quat_apply

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv


def head_joint_target_l2(
  env: "ManagerBasedRlEnv",
  asset_cfg: SceneEntityCfg,
  target: tuple[float, float, float],
) -> torch.Tensor:
  """Squared head-joint error in the explicit pitch/roll/yaw order."""
  robot = env.scene[asset_cfg.name]
  position = robot.data.joint_pos[:, asset_cfg.joint_ids]
  target_tensor = position.new_tensor(target)
  return torch.square(position - target_tensor).sum(dim=-1)


def head_joint_velocity_l2(
  env: "ManagerBasedRlEnv", asset_cfg: SceneEntityCfg
) -> torch.Tensor:
  """Suppress high-frequency head motion without locking the head."""
  robot = env.scene[asset_cfg.name]
  velocity = robot.data.joint_vel[:, asset_cfg.joint_ids]
  return torch.square(velocity).sum(dim=-1)


def zero_command_hold(
  env: "ManagerBasedRlEnv",
  asset_cfg: SceneEntityCfg,
  command_name: str = "twist",
  command_threshold: float = 0.04,
  position_scale: float = 0.35,
  velocity_scale: float = 1.5,
) -> torch.Tensor:
  """Penalize joint motion and drift from the reset pose only at zero command."""
  if command_threshold < 0.0 or position_scale <= 0.0 or velocity_scale <= 0.0:
    raise ValueError("zero-command hold thresholds and scales must be valid")
  command = env.command_manager.get_command(command_name)
  assert command is not None, f"Command '{command_name}' not found."
  standing = (command[:, :2].norm(dim=-1) + command[:, 2].abs()) <= command_threshold

  robot = env.scene[asset_cfg.name]
  joint_ids = asset_cfg.joint_ids
  position_error = (
    robot.data.joint_pos[:, joint_ids] - robot.data.default_joint_pos[:, joint_ids]
  ) / position_scale
  velocity = robot.data.joint_vel[:, joint_ids] / velocity_scale
  error = position_error.square().mean(dim=-1) + velocity.square().mean(dim=-1)
  return error * standing


def phase_joint_symmetry_l2(
  env: "ManagerBasedRlEnv",
  asset_cfg: SceneEntityCfg,
  position_scale: float = 0.35,
  velocity_scale: float = 4.0,
) -> torch.Tensor:
  """Match left/right joint motion on the crawl clock's half-cycle offset.

  ``asset_cfg`` is ordered as adjacent left/right pairs.  Every V036 paired
  joint has mirror sign ``-1``; because the two sides are also half a gait
  cycle apart, those two sign changes cancel.  Equal gait distributions
  therefore have equal numeric position offsets and velocities at each instant.
  """
  if position_scale <= 0.0 or velocity_scale <= 0.0:
    raise ValueError("phase symmetry scales must be positive")
  robot = env.scene[asset_cfg.name]
  joint_ids = asset_cfg.joint_ids
  position = robot.data.joint_pos[:, joint_ids]
  default = robot.data.default_joint_pos[:, joint_ids]
  velocity = robot.data.joint_vel[:, joint_ids]
  if position.shape[-1] % 2:
    raise ValueError("phase symmetry requires adjacent left/right joint pairs")

  position = ((position - default) / position_scale).reshape(position.shape[0], -1, 2)
  velocity = (velocity / velocity_scale).reshape(velocity.shape[0], -1, 2)
  error = (position[..., 0] - position[..., 1]).square()
  error += (velocity[..., 0] - velocity[..., 1]).square()

  command = env.command_manager.get_command("twist")
  assert command is not None
  moving = (command[:, :2].norm(dim=-1) + command[:, 2].abs()) > 0.04
  return error.mean(dim=-1) * moving


def elbow_bilateral_symmetry_l2(
  env: "ManagerBasedRlEnv",
  asset_cfg: SceneEntityCfg,
  position_scale: float = 0.25,
  velocity_scale: float = 4.0,
  command_threshold: float = 0.04,
) -> torch.Tensor:
  """Penalize opposite elbow bends during moving crawl.

  The two elbow joints share the same zero-pose target.  A separate term keeps
  this front-support posture from being diluted by the larger leg symmetry
  term, while preserving elbow motion when the command is stationary.
  """
  if position_scale <= 0.0 or velocity_scale <= 0.0 or command_threshold < 0.0:
    raise ValueError("elbow symmetry scales and threshold must be valid")
  robot = env.scene[asset_cfg.name]
  joint_ids = cast(list[int], asset_cfg.joint_ids)
  if len(joint_ids) != 2:
    raise ValueError("elbow symmetry requires exactly left and right elbow joints")
  position = (
    robot.data.joint_pos[:, joint_ids] - robot.data.default_joint_pos[:, joint_ids]
  ) / position_scale
  velocity = robot.data.joint_vel[:, joint_ids] / velocity_scale
  error = (position[:, 0] - position[:, 1]).square()
  error += (velocity[:, 0] - velocity[:, 1]).square()
  command = env.command_manager.get_command("twist")
  assert command is not None
  moving = (command[:, :2].norm(dim=-1) + command[:, 2].abs()) > command_threshold
  return error * moving


class _SoleContact:
  """后足鞋底的 taxel 接触几何，与 play 时的 foot telemetry 同源。

  阵列由 :func:`build_foot_sensor_grid` 从脚掌胶囊烘出来，每只脚
  ``n_per_foot`` 个点、按 ``(脚, y, x)`` 排序，因此可以 view 成
  ``[B, 2, n, 3]`` 逐脚聚合。触地判据沿用遥测的弹性垫模型：taxel 到
  地面的间隙小于 ``contact_gap_m`` 就算压上。

  用几何代理而不是接触传感器，是为了让"接触面积"可定义（求解器每只脚
  只有一个净力），并且不依赖 ``feet_ground_contact`` 的列序。
  """

  def __init__(self, cfg: RewardTermCfg, env: "ManagerBasedRlEnv"):
    self.grid: FootSensorGrid = build_foot_sensor_grid(
      env, entity_name=str(cfg.params.get("entity_name", "robot"))
    )
    self.n_per_foot = self.grid.n_per_foot
    self.local_pos = self.grid.local_pos  # (S, 3)
    self.local_normal = self.grid.local_normal  # (S, 3)
    self.side = self.grid.side  # (S,)，0=左 1=右
    self.body_ids = self.grid.body_local_ids  # (2,)
    self.ground_z = self.grid.ground_z
    self.contact_gap = float(cfg.params.get("contact_gap_m", SOLE_COMPLIANCE_M))
    if not torch.equal(self.side, self.side.sort().values):
      raise ValueError("taxel 阵列必须按脚分组排序才能按脚聚合")

  def state(
    self, env: "ManagerBasedRlEnv"
  ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """返回 ``(每脚接触 taxel 数, 每脚鞋底倾角°, 每脚是否触地)``。"""
    robot = env.scene["robot"]
    pose = robot.data.body_link_pose_w[:, self.body_ids, :]  # [B,2,7]
    pos, quat = pose[..., 0:3], pose[..., 3:7]
    n = pos.shape[0]
    taxel_pos = pos[:, self.side, :] + quat_apply(
      quat[:, self.side, :], self.local_pos.unsqueeze(0).expand(n, -1, -1)
    )
    normal_w = quat_apply(
      quat[:, self.side, :],
      self.local_normal.unsqueeze(0).expand(n, -1, -1),
    )
    contact = (taxel_pos[..., 2] - self.ground_z < self.contact_gap).view(
      n, 2, self.n_per_foot
    )
    count = contact.sum(dim=-1).float()  # [B,2]
    # 阵列存的是鞋底**朝外**（站立时朝下）的法向，取反才是"鞋底面"的向上
    # 法向 —— 与遥测的 foot_tilt_deg 同一约定，水平踩实 = 0°。
    sole_up = -normal_w.view(n, 2, self.n_per_foot, 3).mean(dim=-2)
    sole_up = F.normalize(sole_up, dim=-1)
    tilt = torch.rad2deg(torch.acos(sole_up[..., 2].clamp(-1.0, 1.0)))
    return count, tilt, count > 0.0


class foot_flat:
  """惩罚支撑脚鞋底与地面不平行 —— "脚尖点地"的直接观测量。

  爬行时后足由踝关节支撑，鞋底本应与地面平行；只要有一只脚只靠脚尖接触，
  它的鞋底法向就明显偏离竖直（实测问题版本右/左倾斜 32°/21°）。只在 taxel
  判为触地时计罚，摆动相不罚，避免"把脚抬高一点"反而受罚。
  """

  def __init__(self, cfg: RewardTermCfg, env: "ManagerBasedRlEnv"):
    self.sole = _SoleContact(cfg, env)

  def __call__(
    self,
    env: "ManagerBasedRlEnv",
    tolerance_deg: float = 15.0,
    scale_deg: float = 15.0,
    entity_name: str = "robot",
    contact_gap_m: float | None = None,
  ) -> torch.Tensor:
    if scale_deg <= 0.0:
      raise ValueError("foot_flat 的角度尺度必须为正")
    _, tilt, stance = self.sole.state(env)
    excess = ((tilt - tolerance_deg).clamp(min=0.0) / scale_deg).square()
    return (excess * stance).sum(dim=-1) / stance.sum(dim=-1).clamp(min=1.0)


class sole_area_symmetry:
  """左右脚同时触地时，鞋底接触 taxel 数之差。

  爬行步态左右脚相差半个周期，两脚同时承重占绝大多数时间；这段时间里两只
  脚压出来的接触面积应当接近。问题版本实测右/左 4.2 / 10.0 个 taxel，差的
  是"哪只脚只用脚尖踩"本身。只罚差值（带死区），不奖励"越大越好"，免得和
  合理的小不对称、路面差异冲突。
  """

  def __init__(self, cfg: RewardTermCfg, env: "ManagerBasedRlEnv"):
    self.sole = _SoleContact(cfg, env)

  def __call__(
    self,
    env: "ManagerBasedRlEnv",
    tolerance: float = 0.05,
    scale: float = 0.20,
    entity_name: str = "robot",
    contact_gap_m: float | None = None,
  ) -> torch.Tensor:
    if scale <= 0.0:
      raise ValueError("sole_area_symmetry 的面积尺度必须为正")
    count, _, stance = self.sole.state(env)
    both = stance[:, 0] & stance[:, 1]  # [B]
    fraction = (count[:, 0] - count[:, 1]).abs() / float(self.sole.n_per_foot)
    excess = ((fraction - tolerance).clamp(min=0.0) / scale).square()
    # 奖励项必须逐环境返回；只有两脚同时承重的环境计罚，其余为 0。
    return excess * both
