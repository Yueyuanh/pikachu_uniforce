"""pikachu_v038 本地训练组件：env_cfgs。"""

from dataclasses import fields

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs import mdp as common
from mjlab.envs.mdp.actions import JointPositionActionCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.metrics_manager import MetricsTermCfg
from mjlab.managers.observation_manager import ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg
from mjlab.tasks.pikachu_foot_telemetry import add_pikachu_foot_telemetry_metrics
from mjlab.tasks.pikachu_metrics import add_pikachu_telemetry_metrics
from mjlab.tasks.velocity import mdp as velocity
from mjlab.tasks.velocity.config.pikachu_v038._baseline.biped.assets import (
  ACTUATOR_GROUPS,
  JOINT_NAMES,
)
from mjlab.tasks.velocity.mdp import UniformVelocityCommandCfg
from mjlab.tasks.velocity.velocity_env_cfg import make_velocity_env_cfg
from mjlab.utils.noise import UniformNoiseCfg

from . import mdp
from .command import CrawlVelocityCommandCfg
from .robot import SUPPORT_GEOMS, SUPPORT_SITES, robot_cfg

# E1 臂窗口：滚转/偏航四个关节。
ARM_WINDOW_JOINTS = (
  "right_arm_roll_joint",
  "left_arm_roll_joint",
  "right_arm_yaw_joint",
  "left_arm_yaw_joint",
)


def crawl_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  cfg = make_velocity_env_cfg()
  cfg.scene.entities = {"robot": robot_cfg()}
  assert cfg.scene.terrain is not None
  cfg.scene.terrain.terrain_type = "plane"
  cfg.scene.terrain.terrain_generator = None
  cfg.scene.num_envs = 512

  # 四支撑接触：两个前手（elbow 子树）+ 两个后脚（ankle 子树）。primary 的
  # 解析顺序是 body 顺序 [前左, 前右, 后左, 后右]；行内所有按列取值的地方
  # 都通过 primary_names 查找，不硬编码下标。
  cfg.scene.sensors = (
    ContactSensorCfg(
      name="feet_ground_contact",
      primary=ContactMatch(
        mode="body", pattern=r"(right|left)_(ankle|elbow)_link", entity="robot"
      ),
      secondary=ContactMatch(mode="body", pattern="terrain"),
      fields=("found", "force"),
      reduce="netforce",
      num_slots=1,
      track_air_time=True,
    ),
  )

  # 观测：去掉地形/足高射线（平地），速度换成水平 heading 系，补步态相位。
  for group in cfg.observations.values():
    group.terms.pop("height_scan", None)
    group.terms.pop("foot_height", None)
    group.terms["base_lin_vel"].func = mdp.heading_lin_vel
    group.terms["base_lin_vel"].params = {}
    group.terms["base_ang_vel"].func = mdp.heading_ang_vel
    group.terms["base_ang_vel"].params = {}
  cfg.observations["critic"].terms["foot_contact_forces"] = ObservationTermCfg(
    func=mdp.contact_forces
  )
  cfg.observations["actor"].terms["base_lin_vel"].noise = UniformNoiseCfg(
    n_min=-0.05, n_max=0.05
  )
  cfg.observations["actor"].terms["base_ang_vel"].noise = UniformNoiseCfg(
    n_min=-0.10, n_max=0.10
  )
  for group in cfg.observations.values():
    group.terms["crawl_phase"] = ObservationTermCfg(func=mdp.phase_observation)

  # 动作缩放：全部 18 个执行器都在接口里，姿态约束放在奖励侧。
  # knee 由 v033 的 0.25（knee_up 行程 1.7 rad）按 2.09 rad 的行程放大到 0.30。
  action = cfg.actions["joint_pos"]
  assert isinstance(action, JointPositionActionCfg)
  action.actuator_names = (".*",)
  action.scale = {
    r".*_hip_pitch_joint": 0.35,
    r".*_hip_roll_joint": 0.15,
    r".*_hip_yaw_joint": 0.15,
    r".*_knee_joint": 0.30,
    r".*_ankle_joint": 0.25,
    r".*_arm_pitch_joint": 0.25,
    r".*_arm_roll_joint": 0.25,
    r".*_arm_yaw_joint": 0.20,
    # 小臂前后摆由肘角承担：手 site 抬 20 mm 需要约 0.42 rad（24°），
    # 旧 scale 0.25 即使 action 打满也够不到 swing_height 目标。
    r".*_elbow_joint": 0.50,
  }

  # 命令：水平 heading 系，无 heading 控制器，显式方向桶。
  base_command = cfg.commands["twist"]
  assert isinstance(base_command, UniformVelocityCommandCfg)
  command = CrawlVelocityCommandCfg(
    **{field.name: getattr(base_command, field.name) for field in fields(base_command)}
  )
  cfg.commands["twist"] = command
  command.heading_command = False
  command.ranges.heading = None
  command.rel_heading_envs = 0
  command.rel_forward_envs = 0.40
  command.rel_backward_envs = 0.40
  command.rel_lateral_envs = 0.10
  command.rel_standing_envs = 0.10
  command.debug_vis = True
  command.viz.z_offset = 0.15
  command.ranges.lin_vel_x = (-0.15, 0.20)
  command.ranges.lin_vel_y = (-0.04, 0.04)
  command.ranges.ang_vel_z = (-0.15, 0.15)
  cfg.curriculum = {}

  # 爬行姿态是斜置的：用专门的 reset，禁止 z/roll/pitch 偏移。
  cfg.events["reset_base"] = EventTermCfg(func=mdp.reset_base, mode="reset")
  cfg.events.pop("push_robot", None)
  cfg.events["foot_friction"].params["asset_cfg"].geom_names = SUPPORT_GEOMS
  cfg.events["base_com"].params["asset_cfg"].body_names = ("base_link",)
  cfg.events["base_com"].params["ranges"] = {
    0: (-0.005, 0.005),
    1: (-0.005, 0.005),
    2: (-0.005, 0.005),
  }

  cfg.rewards = {
    # --- base -------------------------------------------------------------
    "track_linear_velocity": RewardTermCfg(func=mdp.tracking, weight=3),
    "linear_velocity_huber": RewardTermCfg(func=mdp.tracking_huber, weight=-0.75),
    "track_angular_velocity": RewardTermCfg(
      func=mdp.tracking, weight=1, params={"angular": True}
    ),
    "crawl_orientation": RewardTermCfg(func=mdp.orientation_error, weight=-3),
    "backward_orientation": RewardTermCfg(
      func=mdp.backward_orientation_error, weight=-40
    ),
    "crawl_height": RewardTermCfg(
      func=mdp.height_error,
      weight=-0.8,
      params={"tolerance": 0.006, "scale": 0.020},
    ),
    "backward_height": RewardTermCfg(func=mdp.backward_height_error, weight=-3.2),
    "crawl_pose": RewardTermCfg(func=mdp.posture, weight=-0.5),
    "support": RewardTermCfg(func=mdp.support_cost, weight=-0.5),
    "gait_contacts": RewardTermCfg(func=mdp.gait_contacts, weight=0.0),
    "swing_height": RewardTermCfg(
      func=mdp.swing_height,
      weight=-1.0,
      params={
        "asset_cfg": SceneEntityCfg(
          "robot", site_names=SUPPORT_SITES, preserve_order=True
        ),
        "target_height": mdp.SWING_TARGET_HEIGHT,
        "sensor_name": "feet_ground_contact",
      },
    ),
    "swing_air_time": RewardTermCfg(
      func=velocity.feet_air_time,
      weight=0.3,
      params={
        "sensor_name": "feet_ground_contact",
        "threshold_min": 0.03,
        "threshold_max": 0.3,
        "command_name": "twist",
        "command_threshold": 0.04,
      },
    ),
    "support_slip": RewardTermCfg(
      func=velocity.feet_slip,
      weight=-18.0,
      params={
        "sensor_name": "feet_ground_contact",
        "asset_cfg": SceneEntityCfg(
          "robot", site_names=SUPPORT_SITES, preserve_order=True
        ),
        "command_name": "twist",
        "command_threshold": 0.0,
      },
    ),
    "action_rate_l2": RewardTermCfg(func=common.action_rate_l2, weight=-0.05),
    "dof_pos_limits": RewardTermCfg(func=common.joint_pos_limits, weight=-2),
    "vertical_velocity": RewardTermCfg(
      func=velocity.base_vertical_velocity_penalty, weight=-0.5
    ),
  }

  # --- E1：软臂窗口（滚转/偏航 ±5°） -------------------------------------
  cfg.rewards["arm_posture_window"] = RewardTermCfg(
    func=mdp.arm_posture_window,
    weight=-1.0,
    params={
      "asset_cfg": SceneEntityCfg(
        "robot", joint_names=ARM_WINDOW_JOINTS, preserve_order=True
      ),
      "tolerance_degrees": 5.0,
    },
  )

  # --- E2：紧凑同侧支撑 + 小臂摆动窗口 + 脚掌姿态 ------------------------
  # 肘角不再锁死在 0°：arm_yaw 固定 ±90° 后，肘铰链轴朝向世界的 y 轴，
  # 小臂只能前后摆。这里用与步态时钟同相的不等式约束小臂：
  # 该手计划摆动时抬起，支撑时落回（细节见 mdp.elbow_swing_window）。
  # 摆动目标/权重迭代：e6 10°/−0.30（实测摆动期只抬 7.8–9.4°，罚 −0.026）
  # → e7 16°/−1.2（抬 13.1–13.6°，罚 −0.245）→ e8 18°/−1.8。
  # e7 支撑期肘压到 −6.1°（肘网格穿地约 4.5 mm），故支撑约束改为 |lift|。
  cfg.rewards["elbow_swing_window"] = RewardTermCfg(
    func=mdp.elbow_swing_window,
    weight=-1.8,
    params={
      "asset_cfg": SceneEntityCfg(
        "robot",
        joint_names=("left_elbow_joint", "right_elbow_joint"),
        preserve_order=True,
      ),
      "swing_degrees": 18.0,
      "stance_degrees": 4.0,
      "scale_degrees": 5.0,
    },
  )
  # e8 实测前肢负载：前进 19 N/手（前后 47:53），后退 8 N（21:79），
  # 后退时脚几乎扛下全部体重、手臂只是拖着走。这条按支撑相门控要求手真的承重，
  # 阈值 12 N = 站立时单手的自然负载。
  cfg.rewards["hand_load"] = RewardTermCfg(
    func=mdp.hand_load,
    weight=-0.6,
    params={"minimum_newtons": 12.0, "scale_newtons": 6.0},
  )
  cfg.rewards["backward_hand_load"] = RewardTermCfg(
    func=mdp.backward_hand_load,
    weight=-1.5,
    params={"minimum_newtons": 22.0, "scale_newtons": 6.0},
  )
  cfg.rewards["compact_endpoints"] = RewardTermCfg(
    func=mdp.endpoint_distance_window,
    weight=-0.40,
    params={
      "asset_cfg": SceneEntityCfg(
        "robot",
        site_names=("right_hand", "right_foot", "left_hand", "left_foot"),
        preserve_order=True,
      ),
      "minimum": 0.10,
      "maximum": 0.25,
      "std": 0.08,
    },
  )
  feet = SceneEntityCfg(
    "robot", body_names=("right_ankle_link", "left_ankle_link"), preserve_order=True
  )
  cfg.rewards["stance_sole_normal"] = RewardTermCfg(
    func=mdp.sole_support_cost,
    weight=-0.8,
    params={"asset_cfg": feet},
  )
  cfg.rewards["stance_sole_endpoints"] = RewardTermCfg(
    func=mdp.sole_support_cost,
    weight=-0.20,
    params={"asset_cfg": feet, "endpoint": True},
  )
  cfg.rewards["stance_sole_outlier"] = RewardTermCfg(
    func=mdp.sole_support_cost,
    weight=-0.5,
    params={"asset_cfg": feet, "tolerance_degrees": 10.0, "scale_degrees": 5.0},
  )
  cfg.rewards["ankle_limit_margin"] = RewardTermCfg(
    func=mdp.ankle_limit_margin,
    weight=-1.0,
    params={
      "asset_cfg": SceneEntityCfg(
        "robot",
        joint_names=("right_ankle_joint", "left_ankle_joint"),
        preserve_order=True,
      )
    },
  )

  # --- E3：前向加权（保留后退排练） -------------------------------------
  cfg.rewards["forward_sole_normal"] = RewardTermCfg(
    func=mdp.directional_sole_cost,
    weight=-0.45,
    params={"asset_cfg": feet},
  )
  cfg.rewards["forward_sole_endpoints"] = RewardTermCfg(
    func=mdp.directional_sole_cost,
    weight=-0.10,
    params={"asset_cfg": feet, "endpoint": True},
  )
  cfg.rewards["forward_gait_mismatch"] = RewardTermCfg(
    func=mdp.directional_gait_mismatch,
    weight=0.0,
  )
  for milliseconds in (80, 120):
    cfg.rewards[f"gait_contacts_smooth_{milliseconds:03d}"] = RewardTermCfg(
      func=mdp.smooth_gait_contacts,
      weight=1.50 if milliseconds == 80 else 0.0,
      params={"transition_seconds": milliseconds / 1000},
    )
    cfg.rewards[f"forward_gait_mismatch_smooth_{milliseconds:03d}"] = RewardTermCfg(
      func=mdp.directional_smooth_gait_mismatch,
      weight=-0.40 if milliseconds == 80 else 0.0,
      params={"transition_seconds": milliseconds / 1000},
    )
  cfg.rewards["signed_velocity_shortfall"] = RewardTermCfg(
    func=mdp.signed_velocity_shortfall,
    weight=-0.25,
  )
  cfg.rewards["action_acc_l2"] = RewardTermCfg(
    func=common.action_acc_l2,
    weight=-0.015,
  )

  cfg.metrics["support_count"] = MetricsTermCfg(func=mdp.support_count)
  cfg.terminations = {
    "time_out": TerminationTermCfg(func=common.time_out, time_out=True),
    "fell_over": TerminationTermCfg(func=mdp.fell_over),
  }
  cfg.viewer.body_name = "base_link"
  cfg.viewer.distance = 1.2
  cfg.sim.njmax = 300
  cfg.sim.nconmax = None
  cfg.sim.contact_sensor_maxmatch = 64

  if play:
    # 交互回放默认起 4 个机器人，避免把训练档的 512 env 全量塞进 viser。
    cfg.scene.num_envs = 4
    cfg.observations["actor"].enable_corruption = False
    cfg.curriculum = {}
    # 播放档命令范围取训练范围的并集（E3 无课程，两者相同）。
    command.ranges.lin_vel_x = (-0.15, 0.20)
    command.ranges.lin_vel_y = (-0.04, 0.04)
    command.ranges.ang_vel_z = (-0.15, 0.15)
    for side in ("right", "left"):
      for location, body in (("rear", "ankle"), ("front", "elbow")):
        name = f"{side}_{body}_link"
        label = f"{side}_{location}"
        cfg.metrics[f"support_contact/{label}"] = MetricsTermCfg(
          func=mdp.support_contact_metric,
          params={"body_name": name},
          reduce="mean",
        )
        cfg.metrics[f"support_force_normal_n/{label}"] = MetricsTermCfg(
          func=mdp.support_normal_force_metric,
          params={"body_name": name},
          reduce="max",
        )
    add_pikachu_telemetry_metrics(
      cfg,
      joint_names=JOINT_NAMES,
      actuator_groups=ACTUATOR_GROUPS,
    )
    velocity.add_velocity_tracking_metrics(cfg, command_name="twist")
    for axis_name, axis in (("x", 0), ("y", 1), ("yaw", 2)):
      cfg.metrics[f"vel/act_{axis_name}"].func = mdp.heading_velocity_metric
      cfg.metrics[f"vel/act_{axis_name}"].params = {"axis": axis}
      cfg.metrics[f"vel/err_{axis_name}"].func = mdp.heading_velocity_error_metric
      cfg.metrics[f"vel/err_{axis_name}"].params = {"axis": axis}
    cfg.metrics["vel/err_xy_norm"].func = mdp.heading_velocity_error_norm_metric
    cfg.metrics["vel/err_xy_norm"].params = {}
    cfg.metrics["vel/yaw_w"].func = mdp.heading_yaw_metric
    cfg.metrics["vel/yaw_w"].params = {}
    # 四列接触传感器不能直接用双脚滑移指标，改成只统计两个后踝。
    cfg.metrics["foot_slip_velocity_m_s"].func = mdp.rear_foot_contact_speed_metric
    cfg.metrics["foot_slip_velocity_m_s"].params = {}
    cfg.metrics["foot_slide_fraction"].func = mdp.rear_foot_contact_speed_metric
    cfg.metrics["foot_slide_fraction"].params = {"threshold": 0.2}
    cfg.metrics[
      "foot_lateral_separation_m"
    ].func = mdp.rear_foot_lateral_separation_metric
    cfg.metrics["foot_lateral_separation_m"].params = {}
    add_pikachu_foot_telemetry_metrics(
      cfg, joint_names=JOINT_NAMES, entity_name="robot"
    )
  return cfg
