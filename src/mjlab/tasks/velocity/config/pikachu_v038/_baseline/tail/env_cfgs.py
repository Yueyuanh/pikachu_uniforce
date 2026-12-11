"""pikachu_v038 本地训练组件：env_cfgs。"""

import math

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs.mdp.actions import JointPositionActionCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg
from mjlab.tasks.pikachu_foot_telemetry import add_pikachu_foot_telemetry_metrics
from mjlab.tasks.pikachu_metrics import add_pikachu_telemetry_metrics
from mjlab.tasks.velocity import mdp
from mjlab.tasks.velocity.config.pikachu_v038._baseline.crawl import mdp as crawl_mdp
from mjlab.tasks.velocity.config.pikachu_v038._baseline.head.env_cfgs import (
  pikachu_v036_biped_env_cfg,
  pikachu_v036_crawl_omni_env_cfg,
)
from mjlab.tasks.velocity.config.pikachu_v038._baseline.tail.assets import (
  ACTUATOR_GROUPS,
  POLICY_OBSERVATION_JOINT_NAMES,
)
from mjlab.tasks.velocity.config.pikachu_v038.robot import (
  biped_robot_cfg,
  crawl_robot_cfg,
)
from mjlab.tasks.velocity.mdp import UniformVelocityCommandCfg

from . import reverse_mdp, yaw_mdp


def _configure_tail(
  cfg: ManagerBasedRlEnvCfg, *, pitch_action_scale: float = math.radians(15.0)
) -> None:
  action = cfg.actions["joint_pos"]
  assert isinstance(action, JointPositionActionCfg)
  if isinstance(action.scale, dict):
    action.scale["tail_pitch_joint"] = pitch_action_scale
    action.scale["tail_yaw_joint"] = 0.25
  add_pikachu_telemetry_metrics(
    cfg,
    joint_names=POLICY_OBSERVATION_JOINT_NAMES,
    actuator_groups=ACTUATOR_GROUPS,
  )
  if any(name.startswith("foot_") for name in cfg.metrics):
    add_pikachu_foot_telemetry_metrics(
      cfg, joint_names=POLICY_OBSERVATION_JOINT_NAMES, entity_name="robot"
    )


def _forbid_biped_tail_ground_contact(cfg: ManagerBasedRlEnvCfg) -> None:
  sensor = ContactSensorCfg(
    name="tail_ground_contact",
    primary=ContactMatch(
      mode="body",
      pattern=r"^tail_(pitch|yaw)_link$",
      entity="robot",
    ),
    secondary=ContactMatch(mode="body", pattern="terrain"),
    fields=("found", "force"),
    reduce="netforce",
    num_slots=1,
    history_length=4,
  )
  cfg.scene.sensors = (cfg.scene.sensors or ()) + (sensor,)
  cfg.rewards["tail_ground_contact"] = RewardTermCfg(
    func=mdp.self_collision_cost,
    weight=-2.0,
    params={"sensor_name": sensor.name, "force_threshold": 1.0},
  )
  cfg.terminations["tail_ground_contact"] = TerminationTermCfg(
    func=mdp.illegal_contact,
    params={"sensor_name": sensor.name, "force_threshold": 1.0},
  )


def pikachu_v0375_biped_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  cfg = pikachu_v036_biped_env_cfg(play=play)
  cfg.scene.entities = {"robot": biped_robot_cfg()}
  command = cfg.commands["twist"]
  assert isinstance(command, UniformVelocityCommandCfg)
  # 与 V037 E03 相同的低速命令桶：0.05 m/s 起，补上"几乎不动"的区间。
  command.min_forward_speed = 0.05
  command.min_backward_speed = 0.05
  command.min_lateral_speed = 0.05
  _configure_tail(cfg, pitch_action_scale=math.radians(15.0))
  _forbid_biped_tail_ground_contact(cfg)
  return cfg


def pikachu_v0375_biped_transfer_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  cfg = pikachu_v0375_biped_env_cfg(play=play)
  action = cfg.actions["joint_pos"]
  assert isinstance(action, JointPositionActionCfg) and isinstance(action.scale, dict)
  action.scale["tail_pitch_joint"] = 0.25
  return cfg


def pikachu_v0375_crawl_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  cfg = pikachu_v036_crawl_omni_env_cfg(play=play)
  cfg.scene.entities = {"robot": crawl_robot_cfg()}
  _configure_tail(cfg)
  cfg.metrics["foot_slip_velocity_m_s"].func = crawl_mdp.rear_foot_contact_speed_metric
  cfg.metrics["foot_slip_velocity_m_s"].params = {}
  cfg.metrics["foot_slide_fraction"].func = crawl_mdp.rear_foot_contact_speed_metric
  cfg.metrics["foot_slide_fraction"].params = {"threshold": 0.2}
  return cfg


def pikachu_v0375_crawl_yaw10_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  cfg = pikachu_v0375_crawl_env_cfg(play=play)
  action = cfg.actions["joint_pos"]
  assert isinstance(action, JointPositionActionCfg) and isinstance(action.scale, dict)
  action.scale["tail_pitch_joint"] = 0.25
  cfg.rewards["arm_yaw_outside_10deg"] = RewardTermCfg(
    func=yaw_mdp.arm_yaw_excess_squared,
    weight=-2.0,
    params={
      "asset_cfg": SceneEntityCfg(
        "robot", joint_names=("left_arm_yaw_joint", "right_arm_yaw_joint")
      ),
      "limit_rad": math.radians(10.0),
    },
  )
  return cfg


def pikachu_v0375_crawl_reverse_sym_env_cfg(
  play: bool = False,
) -> ManagerBasedRlEnvCfg:
  cfg = pikachu_v0375_crawl_env_cfg(play=play)
  action = cfg.actions["joint_pos"]
  assert isinstance(action, JointPositionActionCfg) and isinstance(action.scale, dict)
  action.scale["tail_pitch_joint"] = 0.25
  cfg.rewards["arm_yaw_80_90"] = RewardTermCfg(
    func=reverse_mdp.arm_yaw_window_cost,
    weight=-2.0,
    params={
      "asset_cfg": SceneEntityCfg(
        "robot",
        joint_names=("left_arm_yaw_joint", "right_arm_yaw_joint"),
        preserve_order=True,
      ),
    },
  )
  cfg.rewards["reverse_leg_phase_symmetry"] = RewardTermCfg(
    func=reverse_mdp.reverse_leg_phase_symmetry_cost,
    weight=-0.6,
    params={
      "asset_cfg": SceneEntityCfg(
        "robot",
        joint_names=tuple(
          f"{side}_{joint}_joint"
          for joint in ("hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle")
          for side in ("left", "right")
        ),
        preserve_order=True,
      )
    },
  )
  return cfg
