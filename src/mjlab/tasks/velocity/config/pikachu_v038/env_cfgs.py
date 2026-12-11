"""Independent V038 locomotion tasks with low-speed and collision coverage."""

import math

from mjlab.asset_zoo.robots.pikachu.pikachu_v038_constants import (
  ACTUATOR_GROUPS,
  POLICY_OBSERVATION_JOINT_NAMES,
)
from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg
from mjlab.tasks.pikachu_foot_telemetry import add_pikachu_foot_telemetry_metrics
from mjlab.tasks.pikachu_metrics import add_pikachu_telemetry_metrics
from mjlab.tasks.velocity import mdp as velocity_mdp
from mjlab.tasks.velocity.config.pikachu_v038._baseline.tail.env_cfgs import (
  pikachu_v0375_biped_transfer_env_cfg,
  pikachu_v0375_crawl_reverse_sym_env_cfg,
)
from mjlab.tasks.velocity.mdp import UniformVelocityCommandCfg

from . import mdp
from .robot import CRAWL_POSE, biped_robot_cfg, crawl_robot_cfg


def _replace_telemetry(cfg: ManagerBasedRlEnvCfg) -> None:
  foot_metrics = {
    name: cfg.metrics[name]
    for name in ("foot_slip_velocity_m_s", "foot_slide_fraction")
    if name in cfg.metrics
  }
  add_pikachu_telemetry_metrics(
    cfg,
    joint_names=POLICY_OBSERVATION_JOINT_NAMES,
    actuator_groups=ACTUATOR_GROUPS,
  )
  # Crawl uses a four-support contact sensor; keep its rear-foot-specific
  # implementations instead of replacing them with the biped two-foot metric.
  cfg.metrics.update(foot_metrics)
  if any(name.startswith("foot_") for name in cfg.metrics):
    add_pikachu_foot_telemetry_metrics(
      cfg, joint_names=POLICY_OBSERVATION_JOINT_NAMES, entity_name="robot"
    )


def pikachu_v038_biped_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  cfg = pikachu_v0375_biped_transfer_env_cfg(play=play)
  cfg.scene.entities = {"robot": biped_robot_cfg()}
  command = cfg.commands["twist"]
  assert isinstance(command, UniformVelocityCommandCfg)
  # E02: the E01 actor converged to a stable stand at 0.10 m/s. Give the
  # difficult band more coverage and separate true standing (<0.02) from
  # every requested nonzero evaluation speed (>=0.03).
  command.rel_forward_envs = 0.20
  command.rel_backward_envs = 0.15
  command.rel_lateral_envs = 0.10
  command.rel_low_speed_envs = 0.45
  command.rel_standing_envs = 0.10
  command.low_speed_range = (0.03, 0.20)
  movement_threshold = 0.02
  cfg.rewards["standing_posture_l2"].params["command_threshold"] = movement_threshold
  cfg.rewards["pose"].params["walking_threshold"] = movement_threshold
  for name in (
    "air_time",
    "alternating_air_time",
    "flight",
    "short_step_air_time",
    "foot_clearance",
    "foot_swing_height",
    "foot_slip",
    "soft_landing",
    "walking_stance_width",
  ):
    if name in cfg.rewards:
      cfg.rewards[name].params["command_threshold"] = movement_threshold
  for name, func in (
    ("standing_joint_velocity", mdp.standing_joint_velocity),
    ("standing_base_motion", mdp.standing_base_motion),
    ("standing_foot_motion", mdp.standing_foot_motion),
    ("standing_support", mdp.standing_support),
  ):
    cfg.rewards[name].func = func
    cfg.rewards[name].params.update(
      command_name="twist", command_threshold=movement_threshold
    )
  cfg.rewards["low_speed_progress_deficit"] = RewardTermCfg(
    func=mdp.low_speed_progress_deficit,
    weight=-3.0,
    params={
      "command_name": "twist",
      "min_speed": movement_threshold,
      "max_speed": 0.20,
      "normalization_floor": 0.05,
      "max_angular_speed": 0.02,
      "max_deficit": 2.0,
    },
  )
  _replace_telemetry(cfg)
  return cfg


def _add_arm_leg_collision_guard(cfg: ManagerBasedRlEnvCfg) -> None:
  sensor = ContactSensorCfg(
    name="arm_leg_interference",
    primary=ContactMatch(
      mode="body",
      pattern=r"^(left|right)_(arm_(pitch|roll|yaw)|elbow)_link$",
      entity="robot",
    ),
    secondary=ContactMatch(
      mode="subtree",
      pattern="base_link",
      entity="robot",
    ),
    fields=("found", "force"),
    reduce="maxforce",
    num_slots=1,
    history_length=cfg.decimation,
  )
  cfg.scene.sensors = (cfg.scene.sensors or ()) + (sensor,)
  cfg.rewards["arm_leg_interference"] = RewardTermCfg(
    func=velocity_mdp.self_collision_cost,
    weight=-2.0,
    params={"sensor_name": sensor.name, "force_threshold": 2.0},
  )
  cfg.terminations["arm_leg_interference"] = TerminationTermCfg(
    func=velocity_mdp.illegal_contact,
    params={"sensor_name": sensor.name, "force_threshold": 40.0},
  )


def pikachu_v038_crawl_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  cfg = pikachu_v0375_crawl_reverse_sym_env_cfg(play=play)
  cfg.scene.entities = {"robot": crawl_robot_cfg()}
  cfg.rewards.pop("arm_yaw_80_90", None)
  cfg.rewards["arm_yaw_safe_window"] = RewardTermCfg(
    func=mdp.joint_window_cost,
    weight=-2.0,
    params={
      "asset_cfg": SceneEntityCfg(
        "robot",
        joint_names=("left_arm_yaw_joint", "right_arm_yaw_joint"),
        preserve_order=True,
      ),
      "lower": tuple(
        CRAWL_POSE[name] - math.radians(10.0)
        for name in ("left_arm_yaw_joint", "right_arm_yaw_joint")
      ),
      "upper": tuple(
        CRAWL_POSE[name] + math.radians(10.0)
        for name in ("left_arm_yaw_joint", "right_arm_yaw_joint")
      ),
    },
  )
  _add_arm_leg_collision_guard(cfg)
  _replace_telemetry(cfg)
  return cfg
