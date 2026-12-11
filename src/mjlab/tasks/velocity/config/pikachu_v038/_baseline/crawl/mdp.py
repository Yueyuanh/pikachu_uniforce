"""pikachu_v038 本地训练组件：mdp。"""

import math
from typing import TYPE_CHECKING

import torch

from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.sensor import ContactSensor
from mjlab.utils.lab_api.math import (
  quat_apply,
  quat_apply_inverse,
  quat_from_euler_xyz,
  quat_mul,
)

from .robot import HEIGHT, PITCH, SUPPORT_SITES

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv

# 步态周期。旧值 1.6 s（2.5 次起脚/s）与策略实际选定的节拍相差 2.5 倍：实测
# 6.2 次起脚/s、每 162 ms 一步、每腿摆动 154–210 ms（0.10–0.20 m/s 三档几乎不变）。
# 时钟与真实步频长期错拍时，smooth_gait_contacts 只能靠 120 ms 平滑拿 82% 的分，
# swing_height 的摆动窗口也落不到真实摆动上。这里对齐到实测节拍。
GAIT_PERIOD_S = 0.66
# 每个支撑点的标称摆动占空比：0.26 × 0.66 s = 172 ms，覆盖实测 154–210 ms。
SWING_FRACTION = 0.26
# 列序 [左前手, 右前手, 左后脚, 右后脚]；依次在 0.0/0.25/0.5/0.75 起摆。
SWING_OFFSETS = (0.25, 0.75, 0.50, 0.00)
# 摆动期目标抬升量（相对该 site 最近一次接触高度）。
SWING_TARGET_HEIGHT = 0.02

# Seed-42, 10 s / 50 Hz fixed-protocol measurement of the E10 full checkpoint.
# Forward crawl naturally settles here even though the reset pose is steeper.
FORWARD_CRAWL_PITCH = math.radians(68.66)
FORWARD_CRAWL_HEIGHT = 0.2271


def crawl_heading(quat: torch.Tensor) -> torch.Tensor:
  """Use the torso +Z projection; stays continuous across 90-degree pitch."""
  axis = quat.new_tensor([0.0, 0.0, 1.0]).expand(quat.shape[0], -1)
  forward = quat_apply(quat, axis)
  yaw = torch.atan2(forward[:, 1], forward[:, 0])
  return quat_from_euler_xyz(torch.zeros_like(yaw), torch.zeros_like(yaw), yaw)


def heading_lin_vel(env: "ManagerBasedRlEnv") -> torch.Tensor:
  robot = env.scene["robot"]
  return quat_apply_inverse(
    crawl_heading(robot.data.root_link_quat_w), robot.data.root_link_lin_vel_w
  )


def heading_ang_vel(env: "ManagerBasedRlEnv") -> torch.Tensor:
  robot = env.scene["robot"]
  return quat_apply_inverse(
    crawl_heading(robot.data.root_link_quat_w), robot.data.root_link_ang_vel_w
  )


def moving(env: "ManagerBasedRlEnv") -> torch.Tensor:
  command = env.command_manager.get_command("twist")
  assert command is not None
  return (command[:, :2].norm(dim=-1) + command[:, 2].abs()) > 0.04


def phase_observation(env: "ManagerBasedRlEnv") -> torch.Tensor:
  phase = env.episode_length_buf * env.step_dt / GAIT_PERIOD_S
  return (
    torch.stack((torch.sin(2 * math.pi * phase), torch.cos(2 * math.pi * phase)), -1)
    * moving(env)[:, None]
  )


def swing_mask(env: "ManagerBasedRlEnv") -> torch.Tensor:
  # 列序 [FL, FR, RL, RR]；摆动顺序 RR -> FL -> RL -> FR。
  phase = env.episode_length_buf[:, None] * env.step_dt / GAIT_PERIOD_S
  offsets = phase.new_tensor(SWING_OFFSETS)
  return (torch.remainder(phase - offsets, 1.0) < SWING_FRACTION) & moving(env)[:, None]


def tracking(
  env: "ManagerBasedRlEnv",
  angular: bool = False,
  lin_std: float = 0.08,
  ang_std: float = 0.3,
) -> torch.Tensor:
  """水平 heading 系速度跟踪；std 决定"多接近才算满分"。

  0.08 m/s 的线性 std 只适合 ±0.25 m/s 的命令范围：命令抬到 ±0.5 后，
  同样的误差在奖励里被放大到几乎为零，梯度消失。放大命令范围时要同步
  放大 std（见 ``pikachu_v036_crawl_omni_env_cfg``）。
  """
  if lin_std <= 0.0 or ang_std <= 0.0:
    raise ValueError("tracking std must be positive")
  command = env.command_manager.get_command("twist")
  assert command is not None
  if angular:
    error = (command[:, 2] - heading_ang_vel(env)[:, 2]).square()
    return torch.exp(-error / ang_std**2)
  error = (command[:, :2] - heading_lin_vel(env)[:, :2]).square().sum(-1)
  return torch.exp(-error / lin_std**2)


def tracking_huber(env: "ManagerBasedRlEnv") -> torch.Tensor:
  command = env.command_manager.get_command("twist")
  assert command is not None
  error = ((command[:, :2] - heading_lin_vel(env)[:, :2]) / 0.10).abs()
  return torch.where(error < 1, 0.5 * error.square(), error - 0.5).sum(-1)


def gait_contacts(env: "ManagerBasedRlEnv") -> torch.Tensor:
  sensor = env.scene["feet_ground_contact"]
  assert isinstance(sensor, ContactSensor) and sensor.data.found is not None
  return ((sensor.data.found > 0) == ~swing_mask(env)).float().mean(-1)


class swing_height:
  """摆动期抬升量偏离目标高度的平方误差。

  旧实现直接把 site 世界高度与 20 mm 比较，但 v035 的接触面是肘部 mesh：
  ``left_hand`` / ``right_hand`` site 在接触状态下仍位于地面以上约 43–49 mm。
  实测该项 99% 的惩罚来自这个固定高度（每只手 4.9–5.3，每只脚仅 0.04–0.05），
  对"脚要抬多高"几乎没有梯度（见 doc/crawl_stutter_20261104/ANALYSIS.md）。

  这里改为相对抬升：支撑相记录每个 site 的接触高度作为基准，摆动相用
  ``height - base_height`` 对 ``target_height`` 求平方。手/脚各自使用自己的
  接触基准，不需要硬编码常数，也不受躯干俯仰/滚转影响。
  """

  def __init__(self, cfg: RewardTermCfg, env: "ManagerBasedRlEnv"):
    sensor = env.scene[cfg.params["sensor_name"]]
    assert isinstance(sensor, ContactSensor)
    n = len(SUPPORT_SITES)
    found = sensor.data.found
    assert found is not None and found.shape[-1] == n, (
      "feet_ground_contact 列序必须与 SUPPORT_SITES 一致"
    )
    self.base_height = torch.zeros((env.num_envs, n), device=env.device)
    self.has_base = torch.zeros((env.num_envs, n), device=env.device, dtype=torch.bool)

  def __call__(
    self,
    env: "ManagerBasedRlEnv",
    asset_cfg: SceneEntityCfg,
    target_height: float,
    sensor_name: str,
  ) -> torch.Tensor:
    robot = env.scene["robot"]
    sensor = env.scene[sensor_name]
    assert isinstance(sensor, ContactSensor) and sensor.data.found is not None
    heights = (
      robot.data.site_pos_w[:, asset_cfg.site_ids, 2] - env.scene.env_origins[:, 2:3]
    )
    in_air = sensor.data.found == 0
    # episode 开始时清空基准，等第一次接触重新标定。
    reset = env.episode_length_buf == 0
    self.base_height = torch.where(
      reset[:, None], torch.zeros_like(self.base_height), self.base_height
    )
    self.has_base = torch.where(
      reset[:, None], torch.zeros_like(self.has_base), self.has_base
    )
    self.base_height = torch.where(in_air, self.base_height, heights)
    self.has_base = torch.where(in_air, self.has_base, torch.ones_like(self.has_base))
    error = ((heights - self.base_height - target_height) / target_height).square()
    error = torch.where(in_air & self.has_base, error, torch.zeros_like(error))
    return error.mean(-1)


def orientation_error(env: "ManagerBasedRlEnv") -> torch.Tensor:
  gravity = env.scene["robot"].data.projected_gravity_b
  command = env.command_manager.get_command("twist")
  assert command is not None
  pitch = torch.where(
    command[:, 0] < -0.04,
    gravity.new_full((gravity.shape[0],), FORWARD_CRAWL_PITCH),
    gravity.new_full((gravity.shape[0],), PITCH),
  )
  target = torch.stack(
    (torch.sin(pitch), torch.zeros_like(pitch), -torch.cos(pitch)), dim=-1
  )
  return (gravity - target).square().sum(-1)


def backward_orientation_error(env: "ManagerBasedRlEnv") -> torch.Tensor:
  """Apply extra attitude authority only to meaningful reverse commands."""
  command = env.command_manager.get_command("twist")
  assert command is not None
  reverse_weight = (-command[:, 0] / 0.12).clamp(0.0, 1.0)
  return orientation_error(env) * reverse_weight


def fell_over(env: "ManagerBasedRlEnv") -> torch.Tensor:
  z = env.scene["robot"].data.root_link_pos_w[:, 2] - env.scene.env_origins[:, 2]
  return (orientation_error(env) > 0.7) | (z < 0.10)


def posture(env: "ManagerBasedRlEnv") -> torch.Tensor:
  """All 18 joints are driven in v035; measure deviation from the crawl pose."""
  robot = env.scene["robot"]
  error = robot.data.joint_pos - robot.data.default_joint_pos
  return error.square().mean(-1)


def height_error(
  env: "ManagerBasedRlEnv",
  tolerance: float = 0.006,
  scale: float = 0.020,
) -> torch.Tensor:
  """Match reverse height to the measured forward posture without pinning bounce."""
  if tolerance < 0 or scale <= 0:
    raise ValueError("height tolerance must be non-negative and scale positive")
  z = env.scene["robot"].data.root_link_pos_w[:, 2] - env.scene.env_origins[:, 2]
  command = env.command_manager.get_command("twist")
  assert command is not None
  target = torch.where(
    command[:, 0] < -0.04,
    z.new_full(z.shape, FORWARD_CRAWL_HEIGHT),
    z.new_full(z.shape, HEIGHT),
  )
  excess = ((z - target).abs() - tolerance).clamp_min(0.0)
  return (excess / scale).square()


def backward_height_error(env: "ManagerBasedRlEnv") -> torch.Tensor:
  """Add reverse-only authority to the shared direction-conditioned height cost."""
  command = env.command_manager.get_command("twist")
  assert command is not None
  reverse_weight = (-command[:, 0] / 0.12).clamp(0.0, 1.0)
  return height_error(env) * reverse_weight


def support_count(env: "ManagerBasedRlEnv") -> torch.Tensor:
  sensor = env.scene["feet_ground_contact"]
  assert isinstance(sensor, ContactSensor) and sensor.data.found is not None
  return (sensor.data.found > 0).float().sum(-1)


def support_cost(env: "ManagerBasedRlEnv") -> torch.Tensor:
  return (3 - support_count(env)).clamp_min(0).square()


def contact_forces(env: "ManagerBasedRlEnv") -> torch.Tensor:
  sensor = env.scene["feet_ground_contact"]
  assert isinstance(sensor, ContactSensor) and sensor.data.force is not None
  force = sensor.data.force
  q = crawl_heading(env.scene["robot"].data.root_link_quat_w)[:, None, :].expand(
    -1, force.shape[1], -1
  )
  force = quat_apply_inverse(q, force)
  return (torch.sign(force) * torch.log1p(force.abs())).flatten(1)


def hand_load(
  env: "ManagerBasedRlEnv",
  minimum_newtons: float = 12.0,
  scale_newtons: float = 6.0,
  hand_suffix: str = "_elbow_link",
) -> torch.Tensor:
  """支撑相的前肢负载：手接触地面时必须真的承重。

  e8 实测（``metrics/force_{forward,backward}``）：前进时双手各承 19 N
  （前后负载比 47:53），后退时只有 8 N（21:79），脚几乎扛下全部体重——
  视觉上就是"拖着手臂走"，``arm_pitch`` 也因此退回接近重置姿态的静态值。

  这里按 ``smooth_swing_weight`` 的门控给每个手一个不等式：该手不在摆动窗口
  时，法向力不得低于 ``minimum_newtons``。站桩（命令为 0）时门控恒为 0，
  不会因为站立时的自然负载分配（约 12 N）被误罚。

  ``hand_suffix`` 用来在接触传感器列里定位两只手：crawl 的前掌是肘部链接
  末端，列名以 ``_elbow_link`` 结尾。
  """
  if minimum_newtons <= 0 or scale_newtons <= 0:
    raise ValueError("minimum_newtons and scale_newtons must be positive")
  sensor = env.scene["feet_ground_contact"]
  force = getattr(getattr(sensor, "data", None), "force", None)
  if force is None:
    raise ValueError("feet_ground_contact sensor has no force data")
  names = list(sensor.primary_names)
  columns = [i for i, name in enumerate(names) if name.endswith(hand_suffix)]
  if len(columns) != 2:
    raise ValueError(
      f"expected two {hand_suffix!r} columns in contact sensor, got {columns}"
    )
  force = (-force[:, columns, 2]).clamp_min(0)
  stance_weight = 1.0 - smooth_swing_weight(env)[:, :2]
  shortfall = (force.new_tensor(minimum_newtons) - force).clamp_min(0)
  shortfall = shortfall / scale_newtons
  return (shortfall.square() * stance_weight * moving(env).float()[:, None]).mean(-1)


def backward_hand_load(
  env: "ManagerBasedRlEnv",
  minimum_newtons: float = 22.0,
  scale_newtons: float = 6.0,
) -> torch.Tensor:
  """Strengthen forelimb support continuously as a reverse command increases."""
  command = env.command_manager.get_command("twist")
  assert command is not None
  reverse_weight = (-command[:, 0] / 0.12).clamp(0.0, 1.0)
  return hand_load(env, minimum_newtons, scale_newtons) * reverse_weight


def arm_posture_window(
  env: "ManagerBasedRlEnv",
  asset_cfg: SceneEntityCfg,
  tolerance_degrees: float = 5.0,
) -> torch.Tensor:
  """软窗口：只罚超出容差的关节角，中心是配置的重置姿态。"""
  if tolerance_degrees <= 0:
    raise ValueError("tolerance_degrees must be positive")
  robot = env.scene[asset_cfg.name]
  delta = (
    robot.data.joint_pos[:, asset_cfg.joint_ids]
    - robot.data.default_joint_pos[:, asset_cfg.joint_ids]
  )
  tolerance = math.radians(tolerance_degrees)
  excess = (delta.abs() - tolerance).clamp_min(0)
  return (excess / tolerance).square().mean(-1)


# 肘角符号统一成「正 = 小臂抬起并前摆」。arm_yaw 固定 ±90° 后，左肘负角
# 抬臂（site x +15 mm / z +19 mm @ −23°），右肘正角抬臂。
ELBOW_LIFT_SIGN = (-1.0, 1.0)


def elbow_swing_window(
  env: "ManagerBasedRlEnv",
  asset_cfg: SceneEntityCfg,
  swing_degrees: float = 10.0,
  stance_degrees: float = 4.0,
  scale_degrees: float = 5.0,
) -> torch.Tensor:
  """相位门控的肘部窗口：摆动的同侧小臂要抬起，支撑相要落回。

  为什么需要它：arm_yaw 转到 ±90° 后肘铰链轴变成前后方向，小臂的前后摆
  完全由肘角决定；如果仍用原来的静态 ``elbow_window``（±8° 锁死），小臂
  就只能僵在 0°，四足爬行又退化成"肩关节整条手臂抬落"。

  这里**不规定轨迹形状**，只给两条与步态时钟（``smooth_swing_weight``）
  同相的不等式：

  - 该手进入计划摆动窗口时，``lift ≥ swing_degrees``；
  - 其余时间 ``|lift| ≤ stance_degrees``：抬着会把前掌抬离地面，压下去
    （``lift < 0``，即肘反关节）会让肘部网格穿地（−10° 约 −8.5 mm），
    两个方向都要罚。

  ``asset_cfg.joint_names`` 必须按 ``(左肘, 右肘)`` 排列，``preserve_order``
  为真；两侧符号由 :data:`ELBOW_LIFT_SIGN` 统一。
  """
  if swing_degrees <= stance_degrees:
    raise ValueError("swing_degrees must exceed stance_degrees")
  if scale_degrees <= 0:
    raise ValueError("scale_degrees must be positive")
  robot = env.scene[asset_cfg.name]
  q = robot.data.joint_pos[:, asset_cfg.joint_ids]
  lift = q * q.new_tensor(ELBOW_LIFT_SIGN)
  # 列 0/1 = 左/右手，与 SUPPORT_SITES 的列序一致。
  gate = smooth_swing_weight(env)[:, :2]
  scale = math.radians(scale_degrees)
  swing_excess = (math.radians(swing_degrees) - lift).clamp_min(0.0) / scale
  stance_excess = (lift.abs() - math.radians(stance_degrees)).clamp_min(0.0) / scale
  return (swing_excess.square() * gate + stance_excess.square() * (1.0 - gate)).mean(-1)


def endpoint_distance_window(
  env: "ManagerBasedRlEnv",
  asset_cfg: SceneEntityCfg,
  minimum: float = 0.10,
  maximum: float = 0.25,
  std: float = 0.08,
) -> torch.Tensor:
  """Same-side hand-foot 3D distance soft band.

  ``asset_cfg.site_names`` 必须是成对排列：``(右手, 右脚, 左手, 左脚)``，
  这样 ``0::2`` 与 ``1::2`` 才是同侧端点。
  """
  if not 0 < minimum < maximum or std <= 0:
    raise ValueError("Require 0 < minimum < maximum and std > 0")
  points = env.scene[asset_cfg.name].data.site_pos_w[:, asset_cfg.site_ids]
  distance = (points[:, 0::2] - points[:, 1::2]).norm(dim=-1)
  excess = (distance - maximum).clamp_min(0)
  shortage = (minimum - distance).clamp_min(0)
  return ((excess / std).square() + (shortage / std).square()).mean(-1)


def sole_geometry(quat: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
  """True sole tilt and 80 mm toe/heel height separation, in world coordinates."""
  z = quat_apply(quat, quat.new_tensor([0.0, 0.0, 1.0]).expand(*quat.shape[:-1], 3))
  x = quat_apply(quat, quat.new_tensor([1.0, 0.0, 0.0]).expand(*quat.shape[:-1], 3))
  tilt = torch.atan2(z[..., :2].norm(dim=-1), z[..., 2])
  return tilt, 0.08 * x[..., 2].abs()


def sole_stance_weight(env: "ManagerBasedRlEnv") -> torch.Tensor:
  """后脚支撑权重：摆动相边缘 0.10 周期内淡出，missing contact 不能规避。"""
  phase = env.episode_length_buf[:, None] * env.step_dt / GAIT_PERIOD_S
  # 后右在 0.0 摆动、后左在 0.5 摆动（未取模前的两个支撑窗口）。
  phase = torch.remainder(phase - phase.new_tensor([0.0, 0.5]), 1.0)
  weight = torch.minimum((phase - SWING_FRACTION) / 0.10, (1.0 - phase) / 0.10)
  weight = weight.clamp(0, 1)
  return torch.where(moving(env)[:, None], weight, torch.ones_like(weight))


def _ankle_contact_indices(env: "ManagerBasedRlEnv") -> list[int]:
  sensor = env.scene["feet_ground_contact"]
  assert isinstance(sensor, ContactSensor)
  return [
    next(
      i
      for i, name in enumerate(sensor.primary_names)
      if name.endswith(f"{side}_ankle_link")
    )
    for side in ("right", "left")
  ]


def sole_support_cost(
  env: "ManagerBasedRlEnv",
  asset_cfg: SceneEntityCfg,
  endpoint: bool = False,
  tolerance_degrees: float = 5.0,
  scale_degrees: float = 10.0,
) -> torch.Tensor:
  """Constrain soles only in planned stance, without imposing a swing path."""
  quat = env.scene[asset_cfg.name].data.body_link_quat_w[:, asset_cfg.body_ids]
  tilt, gap = sole_geometry(quat)
  error = (
    (gap - 0.008).clamp_min(0) / 0.01
    if endpoint
    else (tilt - math.radians(tolerance_degrees)).clamp_min(0)
    / math.radians(scale_degrees)
  )
  planned = sole_stance_weight(env)
  sensor = env.scene["feet_ground_contact"]
  assert isinstance(sensor, ContactSensor) and sensor.data.found is not None
  indices = _ankle_contact_indices(env)
  measured = (sensor.data.current_contact_time[:, indices] / 0.08).clamp(0, 1)
  measured *= (sensor.data.found[:, indices] > 0).float()
  # 实际支撑可能比时钟更久或相位漂移：保留计划下限防止「躲接触」，
  # 同时覆盖真实持续接触。
  return (error.square() * torch.maximum(planned, measured)).mean(-1)


def ankle_limit_margin(
  env: "ManagerBasedRlEnv", asset_cfg: SceneEntityCfg
) -> torch.Tensor:
  """Penalize measured ankle angles within 8 degrees of a physical stop."""
  robot = env.scene[asset_cfg.name]
  q = robot.data.joint_pos[:, asset_cfg.joint_ids]
  limits = robot.data.soft_joint_pos_limits[:, asset_cfg.joint_ids]
  distance = torch.minimum(q - limits[..., 0], limits[..., 1] - q)
  return (
    ((math.radians(8.0) - distance).clamp_min(0) / math.radians(8.0)).square().mean(-1)
  )


def forward_weight(
  env: "ManagerBasedRlEnv", forward: float = 1.0, backward: float = 0.75
) -> torch.Tensor:
  """Keep direction-specific shaping strong in both straight directions."""
  command = env.command_manager.get_command("twist")
  assert command is not None
  moving_env = command[:, 0].abs() > 0.04
  scale = torch.where(command[:, 0] > 0.04, forward, backward)
  return torch.where(moving_env, scale, torch.zeros_like(scale))


def directional_sole_cost(
  env: "ManagerBasedRlEnv",
  asset_cfg: SceneEntityCfg,
  endpoint: bool = False,
  tolerance_degrees: float = 5.0,
  scale_degrees: float = 10.0,
) -> torch.Tensor:
  """Add sole shaping mainly to forward motion."""
  cost = sole_support_cost(
    env,
    asset_cfg,
    endpoint=endpoint,
    tolerance_degrees=tolerance_degrees,
    scale_degrees=scale_degrees,
  )
  return cost * forward_weight(env)


def smooth_swing_weight(
  env: "ManagerBasedRlEnv", transition_seconds: float = 0.10
) -> torch.Tensor:
  """Return a continuous target swing confidence with softened phase edges."""
  if not 0 < transition_seconds <= 0.16:
    raise ValueError("transition_seconds must be in (0, 0.16]")
  phase = env.episode_length_buf[:, None] * env.step_dt / GAIT_PERIOD_S
  offsets = phase.new_tensor(SWING_OFFSETS)
  relative = torch.remainder(phase - offsets, 1.0)
  inside = relative < SWING_FRACTION
  distance = torch.minimum(relative, SWING_FRACTION - relative)
  alpha = (distance / (transition_seconds / GAIT_PERIOD_S)).clamp(0.0, 1.0)
  smooth = alpha.square() * (3.0 - 2.0 * alpha)
  return torch.where(inside, smooth, torch.zeros_like(smooth)) * moving(env)[:, None]


def smooth_gait_mismatch(
  env: "ManagerBasedRlEnv", transition_seconds: float = 0.10
) -> torch.Tensor:
  """Measure contact error against a continuous four-limb gait target."""
  sensor = env.scene["feet_ground_contact"]
  assert isinstance(sensor, ContactSensor) and sensor.data.found is not None
  contact = (sensor.data.found > 0).float()
  target_contact = 1.0 - smooth_swing_weight(env, transition_seconds)
  return (contact - target_contact).abs().mean(-1)


def smooth_gait_contacts(
  env: "ManagerBasedRlEnv", transition_seconds: float = 0.10
) -> torch.Tensor:
  return 1.0 - smooth_gait_mismatch(env, transition_seconds)


def directional_gait_mismatch(env: "ManagerBasedRlEnv") -> torch.Tensor:
  return (1.0 - gait_contacts(env)) * forward_weight(env)


def directional_smooth_gait_mismatch(
  env: "ManagerBasedRlEnv", transition_seconds: float = 0.10
) -> torch.Tensor:
  return smooth_gait_mismatch(env, transition_seconds) * forward_weight(env)


def signed_velocity_shortfall(env: "ManagerBasedRlEnv") -> torch.Tensor:
  """Penalize under-speed symmetrically for forward and reverse commands."""
  command = env.command_manager.get_command("twist")
  assert command is not None
  command_x = command[:, 0]
  direction = torch.sign(command_x)
  progress = heading_lin_vel(env)[:, 0] * direction
  error = (command_x.abs() - progress).clamp_min(0.0)
  return (error / 0.08).square() * (command_x.abs() > 0.04)


def reset_base(
  env: "ManagerBasedRlEnv",
  env_ids: torch.Tensor,
  yaw_range: tuple[float, float] = (-math.pi, math.pi),
  pose_range: dict[str, tuple[float, float]] | None = None,
) -> None:
  # The generic dummy-agent player supplies zero pose offsets to pin reset.
  offsets = pose_range or {}
  for axis in ("z", "roll", "pitch"):
    if offsets.get(axis, (0.0, 0.0)) != (0.0, 0.0):
      raise ValueError(f"Crawl reset does not support a {axis} pose offset")
  yaw_range = offsets.get("yaw", yaw_range)
  robot = env.scene["robot"]
  default = robot.data.default_root_state[env_ids].clone()
  n = len(env_ids)
  yaw = torch.rand(n, device=env.device) * (yaw_range[1] - yaw_range[0]) + yaw_range[0]
  q = quat_from_euler_xyz(torch.zeros_like(yaw), torch.zeros_like(yaw), yaw)
  default[:, 3:7] = quat_mul(q, default[:, 3:7])
  default[:, :3] += env.scene.env_origins[env_ids]
  for axis, name in enumerate(("x", "y")):
    low, high = offsets.get(name, (-0.1, 0.1))
    default[:, axis] += torch.rand(n, device=env.device) * (high - low) + low
  robot.write_root_link_pose_to_sim(default[:, :7], env_ids=env_ids)
  robot.write_root_link_velocity_to_sim(default[:, 7:13], env_ids=env_ids)


##
# 遥测（play 档逐帧进 CSV）。
##


def heading_velocity_metric(env: "ManagerBasedRlEnv", axis: int = 0) -> torch.Tensor:
  return (heading_lin_vel(env) if axis < 2 else heading_ang_vel(env))[
    :, axis if axis < 2 else 2
  ]


def heading_velocity_error_metric(
  env: "ManagerBasedRlEnv", axis: int = 0
) -> torch.Tensor:
  command = env.command_manager.get_command("twist")
  assert command is not None
  return command[:, axis] - heading_velocity_metric(env, axis)


def heading_velocity_error_norm_metric(env: "ManagerBasedRlEnv") -> torch.Tensor:
  command = env.command_manager.get_command("twist")
  assert command is not None
  return torch.norm(command[:, :2] - heading_lin_vel(env)[:, :2], dim=-1)


def heading_yaw_metric(env: "ManagerBasedRlEnv") -> torch.Tensor:
  quat = crawl_heading(env.scene["robot"].data.root_link_quat_w)
  return 2.0 * torch.atan2(quat[:, 3], quat[:, 0])


def rear_foot_contact_speed_metric(
  env: "ManagerBasedRlEnv", threshold: float | None = None
) -> torch.Tensor:
  """Use only ankle contacts; the crawl sensor also tracks the two front hands."""
  robot = env.scene["robot"]
  sensor = env.scene["feet_ground_contact"]
  assert isinstance(sensor, ContactSensor) and sensor.data.found is not None
  indices = _ankle_contact_indices(env)
  site_ids = robot.find_sites(("left_foot", "right_foot"), preserve_order=True)[0]
  contact = (sensor.data.found[:, indices] > 0).float()
  speed = robot.data.site_lin_vel_w[:, site_ids, :2].norm(dim=-1)
  value = speed if threshold is None else (speed > threshold).float()
  return (value * contact).sum(dim=-1) / contact.sum(dim=-1).clamp_min(1)


def rear_foot_lateral_separation_metric(env: "ManagerBasedRlEnv") -> torch.Tensor:
  robot = env.scene["robot"]
  site_ids = robot.find_sites(("left_foot", "right_foot"), preserve_order=True)[0]
  points = robot.data.site_pos_w[:, site_ids]
  heading = crawl_heading(robot.data.root_link_quat_w)
  return quat_apply_inverse(heading, points[:, 0] - points[:, 1])[:, 1].abs()


def support_contact_metric(env: "ManagerBasedRlEnv", body_name: str) -> torch.Tensor:
  sensor = env.scene["feet_ground_contact"]
  assert isinstance(sensor, ContactSensor) and sensor.data.found is not None
  index = next(
    i for i, name in enumerate(sensor.primary_names) if name.endswith(body_name)
  )
  return (sensor.data.found[:, index] > 0).float()


def support_normal_force_metric(
  env: "ManagerBasedRlEnv", body_name: str
) -> torch.Tensor:
  sensor = env.scene["feet_ground_contact"]
  assert isinstance(sensor, ContactSensor) and sensor.data.force is not None
  index = next(
    i for i, name in enumerate(sensor.primary_names) if name.endswith(body_name)
  )
  return (-sensor.data.force[:, index, 2]).clamp_min(0)
