"""pikachu_v038 本地训练组件：env_cfgs。"""

from dataclasses import fields

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs import mdp as envs_mdp
from mjlab.envs.mdp.actions import JointPositionActionCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.sensor import (
  ContactMatch,
  ContactSensorCfg,
  ObjRef,
  RingPatternCfg,
  TerrainHeightSensorCfg,
)
from mjlab.tasks.pikachu_foot_telemetry import add_pikachu_foot_telemetry_metrics
from mjlab.tasks.pikachu_metrics import add_pikachu_telemetry_metrics
from mjlab.tasks.velocity import mdp
from mjlab.tasks.velocity.config.pikachu_v038._baseline.biped.assets import (
  ACTUATOR_GROUPS,
  FOOT_GEOMS,
  JOINT_NAMES,
  STAND_HEIGHT,
)
from mjlab.tasks.velocity.mdp import UniformVelocityCommandCfg
from mjlab.tasks.velocity.velocity_env_cfg import make_velocity_env_cfg

from . import mdp as biped_mdp
from .command import HeadingHoldVelocityCommandCfg
from .robot import ARM_BODIES, CLEARANCE_M, biped_robot_cfg

# 足部 site 名。顺序 = 接触传感器列序 = 高度扫描列序 = 左右脚标量观测列序。
FOOT_SITES = ("left_foot", "right_foot")
TORSO_BODY = "base_link"

# 臂位窗口按 **左右臂各自的实际符号** 给（v035 的 arm_roll 轴与 v033 相反）：
# 右臂 arm_roll 默认 -53°，左臂 +53°；elbow 与 arm_pitch / arm_yaw 仍是左右
# 反号。窗口是「绝对角度可接受区间」，不强制回到默认位，只禁止把手臂抬到
# 水平面以上或甩到身后。
ARM_JOINTS = tuple(
  f"{side}_{kind}_joint"
  for side in ("right", "left")
  for kind in ("arm_pitch", "arm_roll", "arm_yaw", "elbow")
)
ARM_BOUNDS_DEGREES = (
  (-10.0, 10.0),
  (-53.0, -45.0),
  (-5.0, 5.0),
  (0.0, 10.0),
  (-10.0, 10.0),
  (45.0, 53.0),
  (-5.0, 5.0),
  (-10.0, 0.0),
)

# 默认站姿双脚间距 17.77 cm（FK 实测）。下限取 0.65 倍 -> 0.115 m，低于它才罚；
# 双支撑时的宽度上限取 1.18 倍 -> 0.21 m，高于它才罚。
STANCE_WIDTH_MIN = 0.115
STANCE_WIDTH_MAX = 0.21


def _as_heading_hold(
  cmd: UniformVelocityCommandCfg,
) -> HeadingHoldVelocityCommandCfg:
  """把已配好的 twist 命令换成同一份字段的航向保持版本。"""
  return HeadingHoldVelocityCommandCfg(
    **{f.name: getattr(cmd, f.name) for f in fields(UniformVelocityCommandCfg)}
  )


def pikachu_v035_biped_t6_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """创建 v035 双足 T6/E0 base 配置（先学会走）。

  Args:
    play: 播放/评估档：关闭观测噪声、推扰与课程，命令范围放大到训练课程
      的并集，并追加足底遥测指标。
  """
  cfg = make_velocity_env_cfg()

  # --- 平地基线 -----------------------------------------------------------
  cfg.sim.njmax = 300
  cfg.sim.mujoco.ccd_iterations = 50
  cfg.sim.contact_sensor_maxmatch = 64
  cfg.sim.nconmax = None

  cfg.scene.entities = {"robot": biped_robot_cfg()}
  # Base 档用 1024 env（v033 E0 实际训练档）；E1 精调档在包装函数里收到 512。
  cfg.scene.num_envs = 1024
  # BIPED_KEYFRAME 已把鞋底放在地面上；通用 velocity reset 会额外抬 1--5 cm。
  cfg.events["reset_base"].params["pose_range"]["z"] = (0.0, 0.0)

  assert cfg.scene.terrain is not None
  cfg.scene.terrain.terrain_type = "plane"
  cfg.scene.terrain.terrain_generator = None
  cfg.curriculum.pop("terrain_levels", None)
  cfg.terminations.pop("out_of_terrain_bounds", None)

  cfg.scene.sensors = tuple(
    s for s in (cfg.scene.sensors or ()) if s.name != "terrain_scan"
  )
  del cfg.observations["actor"].terms["height_scan"]
  del cfg.observations["critic"].terms["height_scan"]

  # 平地档仍保留 raycast 高度传感器用于抬脚高度奖励，但基线的 frame 指向 G1
  # 躯干，必须改到 v035 的足部 site，否则射线源为空会直接崩。
  for sensor in cfg.scene.sensors or ():
    if sensor.name == "foot_height_scan":
      assert isinstance(sensor, TerrainHeightSensorCfg)
      sensor.frame = tuple(
        ObjRef(type="site", name=s, entity="robot") for s in FOOT_SITES
      )
      sensor.pattern = RingPatternCfg.single_ring(radius=0.03, num_samples=6)

  feet_ground_cfg = ContactSensorCfg(
    name="feet_ground_contact",
    primary=ContactMatch(
      mode="subtree",
      pattern=r"^(left|right)_ankle_link$",
      entity="robot",
    ),
    secondary=ContactMatch(mode="body", pattern="terrain"),
    fields=("found", "force"),
    reduce="netforce",
    num_slots=1,
    track_air_time=True,
  )
  # T6/E0 用整机自碰撞传感器；E1 档再换成更窄的臂-腿传感器。
  self_collision_cfg = ContactSensorCfg(
    name="self_collision",
    primary=ContactMatch(mode="subtree", pattern=TORSO_BODY, entity="robot"),
    secondary=ContactMatch(mode="subtree", pattern=TORSO_BODY, entity="robot"),
    fields=("found", "force"),
    reduce="none",
    num_slots=1,
    history_length=4,
  )
  cfg.scene.sensors = (cfg.scene.sensors or ()) + (
    feet_ground_cfg,
    self_collision_cfg,
  )

  cfg.viewer.body_name = TORSO_BODY

  # --- 动作缩放 -----------------------------------------------------------
  # 每个正则恰好命中一种关节，不能重叠：resolve_matching_names_values 对
  # 「一个名字命中多条正则」直接报错。knee 的机械行程 2.09 rad，比 v033 的
  # knee_up（1.7 rad）宽，按比例取 0.50。
  joint_pos_action = cfg.actions["joint_pos"]
  assert isinstance(joint_pos_action, JointPositionActionCfg)
  joint_pos_action.scale = {
    r".*_hip_pitch_joint": 0.50,
    r".*_knee_joint": 0.50,
    r".*_hip_roll_joint": 0.20,
    r".*_hip_yaw_joint": 0.20,
    r".*_ankle_joint": 0.35,
    r".*_arm_pitch_joint": 0.35,
    r".*_arm_roll_joint": 0.30,
    r".*_arm_yaw_joint": 0.20,
    r".*_elbow_joint": 0.30,
  }

  # --- 命令覆盖与课程 -----------------------------------------------------
  twist_cmd = cfg.commands["twist"]
  assert isinstance(twist_cmd, UniformVelocityCommandCfg)
  twist_cmd.viz.z_offset = 0.15
  twist_cmd.rel_forward_envs = 0.25
  twist_cmd.rel_backward_envs = 0.25
  twist_cmd.rel_lateral_envs = 0.25
  twist_cmd.rel_heading_envs = 1.0
  # T6 把站桩样本从 0.05 提到 0.10（v033 E0 同值）；E1 精调再提到 0.25。
  twist_cmd.rel_standing_envs = 0.10
  twist_cmd.ranges.lin_vel_x = (-0.4, 0.5)
  twist_cmd.ranges.lin_vel_y = (-0.35, 0.35)
  twist_cmd.ranges.ang_vel_z = (-0.3, 0.3)
  cfg.curriculum["command_vel"].params["velocity_stages"] = [
    {
      "step": 0,
      "lin_vel_x": (-0.4, 0.5),
      "lin_vel_y": (-0.35, 0.35),
      "ang_vel_z": (-0.3, 0.3),
    },
    {
      "step": 2000 * 24,
      "lin_vel_x": (-0.6, 0.8),
      "lin_vel_y": (-0.5, 0.5),
      "ang_vel_z": (-0.5, 0.5),
    },
  ]

  # --- 域随机化 -----------------------------------------------------------
  cfg.events["foot_friction"].params["asset_cfg"].geom_names = FOOT_GEOMS
  cfg.events["base_com"].params["asset_cfg"].body_names = (TORSO_BODY,)
  # Base 档保留基线 COM 随机化（±25 mm）与推扰；E1 精调档再分别收紧/换强扰。

  # --- pose 奖励：覆盖全部 18 个驱动关节 --------------------------------
  pose = cfg.rewards["pose"]
  pose.params["asset_cfg"].joint_names = JOINT_NAMES
  pose.params["std_standing"] = {".*": 0.05}
  # 行走档的 std 要比真实摆幅略宽；hip_roll / hip_yaw 限位只有 ±0.26，
  # 不能收太紧，否则转向和侧移都会被罚掉。
  pose.params["std_walking"] = {
    r".*hip_pitch.*": 0.5,
    r".*hip_roll.*": 0.25,
    r".*hip_yaw.*": 0.30,
    r".*knee.*": 0.5,
    r".*ankle.*": 0.45,
    r".*arm_pitch.*": 0.50,
    r".*arm_roll.*": 0.30,
    r".*arm_yaw.*": 0.30,
    r".*elbow.*": 0.40,
  }
  pose.params["std_running"] = {
    r".*hip_pitch.*": 0.5,
    r".*hip_roll.*": 0.2,
    r".*hip_yaw.*": 0.2,
    r".*knee.*": 0.5,
    r".*ankle.*": 0.35,
    r".*arm_pitch.*": 0.5,
    r".*arm_roll.*": 0.25,
    r".*arm_yaw.*": 0.2,
    r".*elbow.*": 0.35,
  }
  pose.params["running_threshold"] = 2.0

  cfg.rewards["upright"].params["asset_cfg"].body_names = (TORSO_BODY,)
  cfg.rewards["body_ang_vel"].params["asset_cfg"].body_names = (TORSO_BODY,)

  for reward_name in ("foot_clearance", "foot_slip"):
    cfg.rewards[reward_name].params["asset_cfg"] = SceneEntityCfg(
      "robot", site_names=FOOT_SITES, preserve_order=True
    )

  # --- track 奖励的 std 必须随命令范围缩放 --------------------------------
  # 默认 std（lin 0.5 / ang 0.707）是配 G1 那种 ±3 m/s 命令的。命令收窄到
  # lin ±0.5 / ang ±0.3 后，「原地站住」的误差只有 ≈0.29 m/s，std=0.5 时
  # 站桩白拿 72% 的分数，梯度压力消失。收到命令上限量级：lin 0.20。
  cfg.rewards["track_linear_velocity"].params["std"] = 0.20
  # ang 比 lin 宽：行走时未被命令的偏航本底就有 0.2~0.33 rad/s。
  cfg.rewards["track_angular_velocity"].params["std"] = 0.40

  cfg.rewards["body_ang_vel"].weight = -0.05
  cfg.rewards["angular_momentum"].weight = -0.02

  # --- 抬脚奖励 -----------------------------------------------------------
  # air_time（每步给分）负责把策略推离「站着不动」的鞍点；alternating
  # （落地质量）负责把步态收成真正的交替步。两者缺一不可。
  cfg.rewards["air_time"] = RewardTermCfg(
    func=mdp.feet_air_time,
    weight=1.0,
    params={
      "sensor_name": feet_ground_cfg.name,
      "threshold_min": 0.05,
      "threshold_max": 0.5,
      "command_name": "twist",
      "command_threshold": 0.15,
    },
  )
  cfg.rewards["alternating_air_time"] = RewardTermCfg(
    func=mdp.alternating_feet_air_time,
    weight=3.0,
    params={
      "sensor_name": feet_ground_cfg.name,
      "target_air_time": 0.22,
      "std": 0.08,
      "command_name": "twist",
      "command_threshold": 0.15,
    },
  )
  cfg.rewards["flight"] = RewardTermCfg(
    func=mdp.feet_flight_time,
    weight=-2.0,
    params={
      "sensor_name": feet_ground_cfg.name,
      "grace_period": 0.04,
      "command_name": "twist",
      "command_threshold": 0.15,
    },
  )
  cfg.rewards["base_vertical_velocity"] = RewardTermCfg(
    func=mdp.base_vertical_velocity_penalty,
    weight=-0.5,
  )
  cfg.rewards["base_height"] = RewardTermCfg(
    func=mdp.base_height_penalty,
    weight=-0.2,
    params={"target_height": STAND_HEIGHT, "std": 0.02},
  )

  cfg.rewards["foot_clearance"].params["target_height"] = 0.04
  cfg.rewards["foot_clearance"].weight = -4.0
  cfg.rewards["foot_swing_height"].params["target_height"] = 0.04
  cfg.rewards["foot_swing_height"].weight = -2.0
  cfg.rewards["soft_landing"].weight = -2e-3
  cfg.rewards["action_rate_l2"].weight = -0.15
  cfg.rewards["action_acc_l2"] = RewardTermCfg(
    func=envs_mdp.action_acc_l2,
    weight=-0.02,
  )

  # --- 遥测指标（只观测，不影响训练） -------------------------------------
  add_pikachu_telemetry_metrics(
    cfg,
    joint_names=JOINT_NAMES,
    actuator_groups=ACTUATOR_GROUPS,
  )
  mdp.add_velocity_tracking_metrics(cfg, command_name="twist")

  # =======================================================================
  # T6 奖励档（E0 base）
  # =======================================================================
  driven_joints = SceneEntityCfg("robot", joint_names=JOINT_NAMES)
  foot_sites = SceneEntityCfg("robot", site_names=FOOT_SITES)

  cfg.rewards["self_collisions"] = RewardTermCfg(
    func=mdp.self_collision_cost,
    weight=-1.0,
    params={"sensor_name": self_collision_cfg.name, "force_threshold": 10.0},
  )

  # 指数型 pose 奖励会饱和（站立关节 RMSE 一大，exp 项就归零、梯度也归零），
  # 补一个**无界二次罚**，只在命令≈0 的环境生效，走路环境恒为 0。
  cfg.rewards["standing_posture_l2"] = RewardTermCfg(
    func=mdp.standing_posture_l2,
    weight=-0.25,
    params={
      "std": {
        r".*hip_pitch.*": 0.12,
        r".*hip_roll.*": 0.08,
        r".*hip_yaw.*": 0.08,
        r".*knee.*": 0.12,
        r".*ankle.*": 0.12,
        r".*arm_pitch.*": 0.20,
        r".*arm_roll.*": 0.15,
        r".*arm_yaw.*": 0.15,
        r".*elbow.*": 0.20,
      },
      "asset_cfg": driven_joints,
      "command_name": "twist",
      "command_threshold": 0.10,
    },
  )

  # 完整 keyframe 正则已隐含标称站宽，删掉这条恒定外推的精确距离力。
  cfg.rewards.pop("feet_lateral_distance", None)
  # 支撑多边形只在双支撑且窄于下限时生效；高于下限恒为 0。
  cfg.rewards["walking_stance_width"] = RewardTermCfg(
    func=mdp.feet_lateral_separation_min,
    weight=-0.20,
    params={
      "sensor_name": "feet_ground_contact",
      "min_distance": STANCE_WIDTH_MIN,
      "std": 0.04,
      "command_name": "twist",
      "command_threshold": 0.15,
      "asset_cfg": foot_sites,
    },
  )
  # 步频过高 = 每步推进太少：把短促的支撑摆动显式罚掉，把落地奖励中心挪到
  # 0.28 s；速度跟踪会把降低的步频转化成更长的步幅。
  cfg.rewards["air_time"].weight = 0.50
  cfg.rewards["alternating_air_time"].params["target_air_time"] = 0.28
  cfg.rewards["alternating_air_time"].params["std"] = 0.10
  cfg.rewards["short_step_air_time"] = RewardTermCfg(
    func=mdp.short_step_air_time,
    weight=-2.0,
    params={
      "sensor_name": "feet_ground_contact",
      "min_air_time": 0.18,
      "std": 0.08,
      "command_name": "twist",
      "command_threshold": 0.15,
    },
  )
  # 指数跟踪器在弱档（后退/侧移）饱和后梯度趋零，补 Huber 项保住 0 附近精度。
  cfg.rewards["linear_velocity_huber"] = RewardTermCfg(
    func=mdp.linear_velocity_huber_error,
    weight=-0.25,
    params={"command_name": "twist", "delta": 0.20},
  )
  # 只在扭矩用到上限 80% 以上时罚。上限与 pikachu_v035_constants 的
  # effort_limit 一致：J4340 knee = 40，J4310 = 12.5，J3507 = 3.0。
  cfg.rewards["torque_soft_limit"] = RewardTermCfg(
    func=mdp.joint_torque_soft_limit,
    weight=-0.25,
    params={
      "effort_limits": {
        r".*_knee_joint": 40.0,
        r".*(hip_pitch|hip_roll|hip_yaw|ankle|arm_pitch|arm_roll)_joint": 12.5,
        r".*(arm_yaw|elbow)_joint": 3.0,
      },
      "soft_ratio": 0.80,
      "asset_cfg": driven_joints,
    },
  )

  if play:
    # 交互回放默认只起 4 个机器人；训练档的 1024 env 全量塞进 viser 没有意义。
    cfg.scene.num_envs = 4
    cfg.episode_length_s = int(1e9)
    cfg.observations["actor"].enable_corruption = False
    cfg.events.pop("push_robot", None)
    cfg.curriculum = {}
    twist_cmd.ranges.lin_vel_x = (-0.6, 0.8)
    twist_cmd.ranges.lin_vel_y = (-0.5, 0.5)
    twist_cmd.ranges.ang_vel_z = (-0.5, 0.5)
    add_pikachu_foot_telemetry_metrics(
      cfg, joint_names=JOINT_NAMES, entity_name="robot"
    )

  return cfg


def pikachu_v035_biped_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """E1 精调档：T6 base + 显式静站、臂位窗口与选择性臂-腿接触。

  必须从 Base 档的最终 checkpoint 热启动；冷启动 500 iter 会收敛到「站住不动」
  的局部最优（见模块 docstring）。
  """
  cfg = pikachu_v035_biped_t6_env_cfg(play=play)
  if not play:
    cfg.scene.num_envs = 512
  foot_sites = SceneEntityCfg("robot", site_names=FOOT_SITES)

  # 选择性臂-腿接触：机器人只有 arm 与 leg 互碰，其余自碰撞在资产里被禁用。
  # 一个 primary 覆盖两端，碰撞发生在 policy step 内部也能被 history 抓到。
  arm_leg_cfg = ContactSensorCfg(
    name="arm_leg_contact",
    primary=ContactMatch(mode="body", pattern=ARM_BODIES, entity="robot"),
    fields=("found", "dist", "force"),
    reduce="mindist",
    history_length=cfg.decimation,
  )
  # E1 用更窄的臂-腿传感器替代整机自碰撞检测。
  cfg.scene.sensors = tuple(
    s for s in (cfg.scene.sensors or ()) if s.name != "self_collision"
  ) + (arm_leg_cfg,)

  twist_cmd = cfg.commands["twist"]
  assert isinstance(twist_cmd, UniformVelocityCommandCfg)
  # E1 把站桩样本提到 25%：静站项只由 standing 环境携带，样本太少收敛慢。
  twist_cmd.rel_standing_envs = 0.25
  # 25 mm 的 COM 偏移相对 v035 的鞋底面积太大。静站是新任务，先用小幅随机化。
  cfg.events["base_com"].params["ranges"] = {i: (-0.005, 0.005) for i in range(3)}
  # play 档在 Base 里已经删掉 push_robot。
  if "push_robot" in cfg.events:
    cfg.events["push_robot"].func = biped_mdp.push_moving_robots

  # 收紧站姿目标，并在 walk 档把步态门限从 0.15 收到 0.05。
  cfg.rewards["standing_posture_l2"].weight = -1.0
  cfg.rewards["standing_posture_l2"].params.update(
    std={
      r".*hip_pitch.*": 0.06,
      r".*hip_roll.*": 0.05,
      r".*hip_yaw.*": 0.05,
      r".*knee.*": 0.06,
      r".*ankle.*": 0.06,
      r".*arm_pitch.*": 0.08,
      r".*arm_roll.*": 0.05,
      r".*arm_yaw.*": 0.04,
      r".*elbow.*": 0.05,
    },
    command_threshold=0.05,
  )
  cfg.rewards["pose"].params["walking_threshold"] = 0.05
  for name in (
    "air_time",
    "alternating_air_time",
    "flight",
    "short_step_air_time",
    "foot_clearance",
    "foot_swing_height",
    "walking_stance_width",
  ):
    if name in cfg.rewards:
      cfg.rewards[name].params["command_threshold"] = 0.05

  cfg.rewards["arm_position_window"] = RewardTermCfg(
    func=biped_mdp.arm_position_window,
    weight=-2.0,
    params={
      "asset_cfg": SceneEntityCfg("robot", joint_names=ARM_JOINTS, preserve_order=True),
      "bounds_degrees": ARM_BOUNDS_DEGREES,
    },
  )
  cfg.rewards["straight_hip_roll"] = RewardTermCfg(
    func=biped_mdp.straight_hip_roll,
    weight=-0.15,
    params={
      "asset_cfg": SceneEntityCfg("robot", joint_names=(r".*_hip_roll_joint",)),
    },
  )
  cfg.rewards["straight_stance_width_max"] = RewardTermCfg(
    func=biped_mdp.straight_stance_width_max,
    weight=-0.20,
    params={
      "asset_cfg": foot_sites,
      "max_distance": STANCE_WIDTH_MAX,
      "std": 0.04,
    },
  )
  cfg.rewards["arm_leg_clearance"] = RewardTermCfg(
    func=biped_mdp.arm_leg_clearance,
    weight=-2.0,
    params={"sensor_name": "arm_leg_contact", "clearance": CLEARANCE_M},
  )
  # 用选择性臂-腿传感器替换宽泛的自碰撞检测，并保留 policy step 内的短暂冲击。
  cfg.rewards["self_collisions"] = RewardTermCfg(
    func=mdp.self_collision_cost,
    weight=-2.0,
    params={"sensor_name": "arm_leg_contact", "force_threshold": 1.0},
  )

  cfg.rewards["standing_joint_velocity"] = RewardTermCfg(
    func=biped_mdp.standing_joint_velocity,
    weight=-0.5,
    params={"asset_cfg": SceneEntityCfg("robot", joint_names=JOINT_NAMES)},
  )
  cfg.rewards["standing_base_motion"] = RewardTermCfg(
    func=biped_mdp.standing_base_motion,
    weight=-0.5,
  )
  cfg.rewards["standing_foot_motion"] = RewardTermCfg(
    func=biped_mdp.standing_foot_motion,
    weight=-1.0,
    params={"asset_cfg": foot_sites},
  )
  cfg.rewards["standing_support"] = RewardTermCfg(
    func=biped_mdp.standing_support,
    weight=-3.0,
    params={"sensor_name": "feet_ground_contact"},
  )
  # 新增的软代价不能让「早点摔倒」比「继续平衡」更划算：RewardManager 按
  # dt=0.02 缩放，一次非超时摔倒贡献 -50。
  cfg.rewards["alive"] = RewardTermCfg(func=envs_mdp.is_alive, weight=1.0)
  cfg.rewards["fall"] = RewardTermCfg(func=envs_mdp.is_terminated, weight=-2500.0)
  return cfg


def pikachu_v035_biped_straight_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """E2 直线档：在 E1 上修「前进内八 + 走不直」。

  两个缺陷在评估速度上都被放大，根因不是缺奖励，而是**训练命令覆盖不到
  评估速度**。E1 的同一 checkpoint 在三个速度下的诊断（``--command-x``）：

  ========  =========  ============  =============  ==============
  命令 vx   内八均值   航向最大漂移  横向偏移终值   实测 vx
  ========  =========  ============  =============  ==============
  0.40      3.15°      10.3°         0.07 m         0.314
  0.50      4.12°      20.5°         0.87 m         0.398
  0.64      5.68°      27.2°         1.84 m         0.515
  ========  =========  ============  =============  ==============

  0.64 是 play 档上限 0.8 的 80%，也是规范评估值；但 E1 只训 500 iter，
  ``common_step_counter`` 最多到 12000，而命令课程第二段在 48000 步才把
  ``lin_vel_x`` 放到 (−0.6, 0.8)。也就是说 E1 全程只在 vx≤0.5 上训练，
  0.64 是外推。内八和航向漂移都随速度单调恶化，先对齐训练/评估范围。

  E2 因此做两件事：

  1. 命令课程从第 0 步就用 play 档的完整范围 (−0.6, 0.8) / ±0.5 / ±0.5，
     让 0.64 落在训练分布内；
  2. 保留 ``straight_foot_yaw``：支撑脚 local +x（鞋尖）必须与机体同向，
     只在纯前/后命令下生效，不干扰转向和横移。std=0.10 时基线 5.7° 的
     代价约 −0.2/s，低于行走收益 ~0.9/s，不会把策略推向站桩。

  R02 曾追加「以直线段起始 yaw 为参考」的 ``straight_heading``，已删除：
  actor 观测里没有绝对航向，参考不可观测；而该项只按**命令**判断是否生效，
  站住不动反而让航向误差恒为 0，于是策略用减速/站桩来降罚
  （``track_linear_velocity`` 0.75→0.35，后退实速 −0.09 m/s）。

  R03（范围对齐 + 足端朝向）实测：内八修好（5.68°→0.83° 绝对值均值），但航向
  反而变差（10 s 最大 38.9°，横向 1.76 m）。残差是**持续偏航角速度偏置**
  （+0.047 rad/s，叠加在 ±0.7 rad/s 的步态摆动上），不是起步瞬态；镜像对称
  损失已收敛到 ~0.0012，说明不是左右不对称。没有绝对航向观测时，纯奖励
  无法把这个偏置压掉。

  因此 E2 把航向控制挪到**命令层**（``HeadingHoldVelocityCommand``）：纯前/
  后命令的 episode 开始时冻结当次 yaw 为目标，每步用比例环算出 ``wz`` 并写进
  既有 ``ang_vel_z`` 命令通道。actor 本来就要跟踪可观测的 yaw 角速度，不需要
  新增观测；目标航向由命令自己维护，也不存在「站住即满分」的漏洞。

  但 R05/R06 暴露了前提不成立：策略**根本没有偏航执行能力**。实测把 ``wz``
  命令从 0 扫到 ±0.6，实测平均 wz 几乎不动（−0.11 → −0.08 rad/s），所以命令
  层闭环等于空转；把 ``track_angular_velocity`` 权重从 2 提到 6 也没用。原因
  有两个：该项比较瞬时 wz，步态摆动 ±0.7 rad/s 让它对**平均**转向几乎无梯度，
  且站桩白拿满分；命令桶只留 ~19% 的样本能采到非零 wz。

  R07 因此同时补两处观测/奖励上的欠账（详见函数体注释）：
  ``heading_rate_tracking``（低通后比较平均偏航角速度，只在移动 env 生效）
  + 命令桶配比调整，让 ~30% 的 env 采样到非零 wz。
  """
  cfg = pikachu_v035_biped_env_cfg(play=play)
  twist_cmd = cfg.commands["twist"]
  assert isinstance(twist_cmd, UniformVelocityCommandCfg)
  full_range = {
    "lin_vel_x": (-0.6, 0.8),
    "lin_vel_y": (-0.5, 0.5),
    "ang_vel_z": (-0.5, 0.5),
  }
  twist_cmd.ranges.lin_vel_x = full_range["lin_vel_x"]
  twist_cmd.ranges.lin_vel_y = full_range["lin_vel_y"]
  twist_cmd.ranges.ang_vel_z = full_range["ang_vel_z"]
  # R07 命令桶配比：原配比 forward/backward/lateral 各 0.25，只有 fall-through
  # 的那部分会采样到非零 wz（再扣掉其中的站桩样本只剩 ~19%），策略几乎没有
  # 机会学「跟踪 yaw 角速度」。收窄 lateral、给前进更多权重，让 ~30% 的 env
  # 拿到完整采样的 (vx, vy, wz)，航向环才可能有执行机构。E1 不动。
  # 必须在 ``_as_heading_hold`` 之前改：它按字段拷贝出一个新 cfg。
  twist_cmd.rel_forward_envs = 0.30
  twist_cmd.rel_backward_envs = 0.25
  twist_cmd.rel_lateral_envs = 0.10
  twist_cmd.rel_standing_envs = 0.15
  cfg.commands["twist"] = _as_heading_hold(twist_cmd)
  if not play:
    cfg.curriculum["command_vel"].params["velocity_stages"] = [
      {"step": 0, **full_range}
    ]

  feet = SceneEntityCfg(
    "robot",
    body_names=("left_ankle_link", "right_ankle_link"),
    preserve_order=True,
  )
  cfg.rewards["straight_foot_yaw"] = RewardTermCfg(
    func=biped_mdp.foot_yaw_alignment,
    weight=-0.5,
    params={
      "asset_cfg": feet,
      "sensor_name": "feet_ground_contact",
      "deadzone": 0.04,
      "std": 0.10,
    },
  )
  # R08：把「髋部偏置」本身压到 0。``straight_hip_roll`` 的 0.14 rad 死区让
  # R07 的 ±4.8° 内八完全免费；而 ``straight_foot_yaw`` 只看脚朝向，策略可以
  # 一边把两条腿外撇（hip_roll 左正右负）一边用 hip_yaw 把脚尖拧回来，两项
  # 都低成本——4-full 就是这么漂到 hip_roll ±14°、hip_yaw ∓16° 的。
  # 低通后惩罚的是**平均偏置**，步态摆动被滤掉，不会和正常重心转移打架。
  # 量级：hip_roll 偏 5° 约 −0.98/s，偏 1° 约 −0.04/s（行走收益约 0.5/s）。
  cfg.rewards["straight_hip_roll_bias"] = RewardTermCfg(
    func=biped_mdp.joint_bias_penalty,
    weight=-0.5,
    params={
      "asset_cfg": SceneEntityCfg("robot", joint_names=(r".*_hip_roll_joint",)),
      "alpha": 0.04,
      "std": 0.06,
    },
  )
  cfg.rewards["straight_hip_yaw_bias"] = RewardTermCfg(
    func=biped_mdp.joint_bias_penalty,
    weight=-0.2,
    params={
      "asset_cfg": SceneEntityCfg("robot", joint_names=(r".*_hip_yaw_joint",)),
      "alpha": 0.04,
      "std": 0.10,
    },
  )

  # R07：航向闭环要有执行机构，而 R06 证明单纯加大 ``track_angular_velocity``
  # 的权重没用——该项比较的是**瞬时** wz，步态本身的摆动就有 ±0.7 rad/s，
  # std=0.40 时走动恒接近 0 分、站桩拿满分，权重越大越推向站桩。
  # 这里改为两条互补措施：
  #
  # 1. 新增 ``heading_rate_tracking``：先低通（alpha=0.04 @ 50 Hz，约 0.5 s
  #    时间常数）再和命令比较。摆动被压到 ±0.1 以内，剩下的是**平均偏航角
  #    速度**——也就是「走不直」的那个量。权重 1.0、std 0.15 时，R03 测到的
  #    +0.047 rad/s 偏置值 ~0.33/s，约占行走收益的三分之一，够形成梯度。
  #    该项只在有速度命令的 env 上生效，站桩既不加分也不扣分。
  # 2. 把 ``track_angular_velocity`` 权重退回 2.0，std 不动。
  cfg.rewards["heading_rate_tracking"] = RewardTermCfg(
    func=biped_mdp.heading_rate_tracking,
    weight=1.0,
    params={
      "command_name": "twist",
      "alpha": 0.04,
      "std": 0.15,
      "movement_threshold": 0.05,
    },
  )
  cfg.rewards["track_angular_velocity"].weight = 2.0
  return cfg
