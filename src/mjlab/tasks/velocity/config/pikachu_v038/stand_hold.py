"""Anchored standing using the authoritative V038 constants pose and height."""

import copy
import inspect
import math
import re
from pathlib import Path

import torch

from mjlab.asset_zoo.robots.pikachu.pikachu_v038_constants import (
  ACTUATOR_GROUPS,
  BIPED_INIT_STATE,
  BIPED_STAND_HEIGHT,
  POLICY_ACTION_JOINT_NAMES,
)
from mjlab.managers import (
  EventTermCfg,
  ObservationTermCfg,
  RewardTermCfg,
  SceneEntityCfg,
)
from mjlab.tasks.velocity.config.pikachu_v038._baseline.biped.command import (
  HeadingHoldVelocityCommand,
  HeadingHoldVelocityCommandCfg,
)

from . import mdp
from .rl_cfg import V0375_BIPED, V0375_BIPED_SHA
from .v0375_baseline import baseline_env_cfg, baseline_rl_cfg

TASK_ID = "Mjlab-Velocity-Flat-Pikachu-V038-Biped-Stand-Hold"
EXPERIMENT = "biped-stand-hold-e08-23dof"
ROOT = Path(__file__).resolve().parents[6]
PARENT = V0375_BIPED
PARENT_SHA = V0375_BIPED_SHA
LEG_NAMES = tuple(
  n
  for n in POLICY_ACTION_JOINT_NAMES
  if any(p in n for p in ("hip_", "knee_", "ankle_"))
)


def is_stand(command):
  return (command[:, :2].norm(dim=-1) < 0.01) & (command[:, 2].abs() < 0.02)


def huber(x):
  a = x.abs()
  return torch.where(a <= 1, 0.5 * x.square(), a - 0.5)


class HoldState:
  """Per-world anchors, idempotent within a control frame."""

  def __init__(self, count, device):
    self.anchor = torch.zeros(count, 3, device=device)
    self.yaw = torch.zeros(count, device=device)
    self.elapsed = torch.zeros(count, device=device)
    self.last_step = torch.full((count,), -1, device=device, dtype=torch.long)
    self.initial = torch.ones(count, device=device, dtype=torch.bool)
    self.was_stand = torch.zeros_like(self.initial)
    self.captured = torch.zeros_like(self.initial)
    self.valid = torch.zeros_like(self.initial)

  def reset(self, ids=None):
    ids = slice(None) if ids is None else ids
    self.initial[ids] = True
    self.was_stand[ids] = False
    self.captured[ids] = False
    self.valid[ids] = False
    self.elapsed[ids] = 0
    self.last_step[ids] = -1

  def update(self, pos, yaw, origins, command, step, dt, height):
    stand = is_stand(command)
    entering = stand & ~self.was_stand
    moving = ~stand
    self.elapsed[entering | moving] = 0
    self.captured[entering | moving] = False
    advance = (self.last_step != step) & (self.last_step >= 0) & stand & ~entering
    self.elapsed += advance * dt
    self.initial[moving] = False
    capture = stand & ~self.captured & (self.initial | (self.elapsed >= 0.5 - 1e-6))
    self.anchor[capture] = pos[capture]
    self.anchor[capture, 2] = origins[capture, 2] + height
    self.yaw[capture] = yaw[capture]
    self.captured |= capture
    delay = torch.where(self.initial, 0.2, 0.5)
    self.valid = stand & self.captured & (self.elapsed >= delay - 1e-6)
    self.was_stand.copy_(stand)
    self.last_step[:] = step
    return self


def state(env):
  if not hasattr(env, "_v038_hold"):
    env._v038_hold = HoldState(env.num_envs, env.device)
  d = env.scene["robot"].data
  return env._v038_hold.update(
    d.root_link_pos_w,
    d.heading_w,
    env.scene.env_origins,
    env.command_manager.get_command("twist"),
    env.common_step_counter,
    env.step_dt,
    BIPED_STAND_HEIGHT,
  )


def reset_hold(env, env_ids):
  if hasattr(env, "_v038_hold"):
    env._v038_hold.reset(env_ids)


def hold_observation(env):
  s = state(env)
  d = env.scene["robot"].data
  pos = d.root_link_pos_w - s.anchor
  c, t = s.yaw.cos(), s.yaw.sin()
  local = torch.stack(
    (c * pos[:, 0] + t * pos[:, 1], -t * pos[:, 0] + c * pos[:, 1], pos[:, 2]), -1
  )
  local = local / local.new_tensor((0.01, 0.01, 0.005))
  angle = d.heading_w - s.yaw
  result = torch.cat(
    (local, angle.sin()[:, None], angle.cos()[:, None], s.valid.float()[:, None]), -1
  )
  return torch.where(s.valid[:, None], result, torch.zeros_like(result))


def hold_cost(env, kind, asset_cfg=None, sensor_name="feet_ground_contact"):
  asset_cfg = SceneEntityCfg("robot") if asset_cfg is None else asset_cfg
  s = state(env)
  d = env.scene["robot"].data
  if kind == "xy":
    result = huber((d.root_link_pos_w[:, :2] - s.anchor[:, :2]) / 0.01).sum(-1)
  elif kind == "height":
    result = huber((d.root_link_pos_w[:, 2] - s.anchor[:, 2]) / 0.005)
  elif kind == "orientation":
    tilt = d.projected_gravity_b[:, :2] / math.sin(math.radians(2))
    yaw = torch.atan2((d.heading_w - s.yaw).sin(), (d.heading_w - s.yaw).cos())
    result = huber(tilt).sum(-1) + huber(yaw / math.radians(2))
  elif kind == "posture":
    result = huber(
      (
        d.joint_pos[:, asset_cfg.joint_ids]
        - d.default_joint_pos[:, asset_cfg.joint_ids]
      )
      / math.radians(2)
    ).mean(-1)
  elif kind == "joint_velocity":
    result = huber(d.joint_vel[:, asset_cfg.joint_ids] / 0.15).mean(-1)
  elif kind == "base_motion":
    result = huber(d.root_link_lin_vel_w / 0.01).sum(-1) + huber(
      d.root_link_ang_vel_w / 0.05
    ).sum(-1)
  elif kind == "foot_motion":
    contact = env.scene[sensor_name].data.found > 0
    result = (
      huber(d.site_lin_vel_w[:, asset_cfg.site_ids] / 0.01).sum(-1) * contact
    ).mean(-1)
  elif kind == "support":
    result = (env.scene[sensor_name].data.found == 0).float().mean(-1)
  else:
    raise ValueError(kind)
  return result * s.valid


class MovingReward:
  """Keep original moving rewards with one unit-separated gate."""

  def __init__(self, cfg, env):
    for param in cfg.params["inner_params"].values():
      if isinstance(param, SceneEntityCfg):
        param.resolve(env.scene)
    inner_cfg = RewardTermCfg(
      func=cfg.params["inner"], weight=cfg.weight, params=cfg.params["inner_params"]
    )
    self.inner = (
      inner_cfg.func(inner_cfg, env)
      if inspect.isclass(inner_cfg.func)
      else inner_cfg.func
    )

  def reset(self, env_ids=None):
    if hasattr(self.inner, "reset"):
      self.inner.reset(env_ids)

  def __call__(self, env, inner, inner_params):
    del inner
    return self.inner(env, **inner_params) * ~is_stand(
      env.command_manager.get_command("twist")
    )


class HoldVelocityCommand(HeadingHoldVelocityCommand):
  def _resample_command(self, env_ids):
    super()._resample_command(env_ids)
    holding = self.is_standing_env[env_ids]
    times = torch.empty(len(env_ids), device=self.device).uniform_(10, 15)
    self.time_left[env_ids] = torch.where(holding, times, self.time_left[env_ids])

  def _update_command(self, env_ids=None):
    super()._update_command(env_ids)
    if self.cfg.debug_vis:
      return
    ids = (
      torch.arange(self.num_envs, device=self.device) if env_ids is None else env_ids
    )
    rehearsal = (ids % 10 < 2) & ~self.is_standing_env[ids]
    t = self._env.episode_length_buf[ids] * self._env.step_dt
    zero = (t >= 5) & (t < 15)
    direction = torch.where(ids % 2 == 0, 0.1, -0.1)
    self.vel_command_b[ids[rehearsal]] = 0
    self.vel_command_b[ids[rehearsal], 0] = torch.where(zero, 0.0, direction)[rehearsal]


class HoldVelocityCommandCfg(HeadingHoldVelocityCommandCfg):
  def build(self, env):
    return HoldVelocityCommand(self, env)


def push_moving(env, env_ids, velocity_range):
  from mjlab.envs import mdp

  if env_ids is None:
    env_ids = torch.arange(env.num_envs, device=env.device)
  moving = env_ids[~is_stand(env.command_manager.get_command("twist"))[env_ids]]
  if moving.numel():
    mdp.push_by_setting_velocity(env, moving, velocity_range)


def stand_hold_env_cfg(play=False):
  cfg = baseline_env_cfg(play=play)
  # Restore constants before action offsets, posture costs and reset are resolved.
  cfg.scene.entities["robot"].init_state = copy.deepcopy(BIPED_INIT_STATE)
  cfg.rewards["base_height"].params["target_height"] = BIPED_STAND_HEIGHT
  cfg.commands["twist"] = HoldVelocityCommandCfg(**vars(cfg.commands["twist"]))
  cfg.commands["twist"].rel_standing_envs = 0.20
  # debug_vis is not a train/play flag in the inherited recipe.
  cfg.commands["twist"].debug_vis = play
  for group in ("actor", "critic"):
    cfg.observations[group].terms["stand_hold"] = ObservationTermCfg(
      func=hold_observation
    )
  cfg.events["hold_reset"] = EventTermCfg(func=reset_hold, mode="reset")
  if "push_robot" in cfg.events:
    cfg.events["push_robot"].func = push_moving
  for name in (
    "standing_posture_l2",
    "standing_joint_velocity",
    "standing_base_motion",
    "standing_foot_motion",
    "standing_support",
  ):
    cfg.rewards.pop(name)
  weights = {
    "xy": -1,
    "height": -2,
    "orientation": -0.5,
    "posture": -1,
    "joint_velocity": -0.5,
    "base_motion": -0.5,
    "foot_motion": -1,
    "support": -3,
  }
  for kind, weight in weights.items():
    params = {"kind": kind}
    if kind in ("posture", "joint_velocity"):
      params["asset_cfg"] = SceneEntityCfg(
        "robot", joint_names=LEG_NAMES, preserve_order=True
      )
    if kind == "foot_motion":
      params["asset_cfg"] = SceneEntityCfg(
        "robot", site_names=("left_foot", "right_foot"), preserve_order=True
      )
    cfg.rewards["hold_" + kind] = RewardTermCfg(
      func=hold_cost, weight=weight, params=params
    )
  for name, reward in list(cfg.rewards.items()):
    if name.startswith("hold_"):
      continue
    if name in ("pose", "base_height") or any(
      k in reward.params
      for k in ("command_threshold", "movement_threshold", "walking_threshold")
    ):
      params = copy.deepcopy(reward.params)
      for threshold in ("command_threshold", "movement_threshold", "walking_threshold"):
        if threshold in params:
          params[threshold] = 0.0
      cfg.rewards[name] = RewardTermCfg(
        func=MovingReward,
        weight=reward.weight,
        params={"inner": reward.func, "inner_params": params},
      )
  # E07: standing must never be a profitable substitute for a nonzero command.
  # The normalized deficit is 1.0 for a stationary robot at every commanded
  # speed, including the 0.03--0.20 m/s band that collapsed in E06.
  cfg.rewards["command_progress_deficit"] = RewardTermCfg(
    func=mdp.low_speed_progress_deficit,
    weight=-2.0,
    params={
      "command_name": "twist",
      "min_speed": 0.02,
      "max_speed": 0.80,
      "normalization_floor": 0.05,
      "max_angular_speed": 0.02,
      "max_deficit": 2.0,
    },
  )
  torque = cfg.rewards["torque_soft_limit"]
  torque.params["asset_cfg"] = SceneEntityCfg(
    "robot", joint_names=POLICY_ACTION_JOINT_NAMES, preserve_order=True
  )
  torque.params["effort_limits"] = {
    n: next(s.effort_limit for p, s in ACTUATOR_GROUPS if re.fullmatch(p, n))
    for n in POLICY_ACTION_JOINT_NAMES
  }
  return cfg


def stand_hold_rl_cfg():
  cfg = baseline_rl_cfg()
  cfg.experiment_name = f"pikachu_v038/velocity-flat/{EXPERIMENT}"
  cfg.source_checkpoint = str(PARENT)
  cfg.source_sha256 = PARENT_SHA
  cfg.actor.class_name = (
    "mjlab.tasks.velocity.config.pikachu_v038.stand_hold_runner:HoldActor"
  )
  cfg.algorithm.symmetry_cfg["data_augmentation_func"] = (
    "mjlab.tasks.velocity.config.pikachu_v038.stand_hold_runner:hold_augmentation"
  )
  cfg.algorithm.learning_rate = 3.0e-5
  cfg.algorithm.entropy_coef = 0.0
  cfg.wandb_project = "pikachu-v038-biped-stand-hold-e08"
  cfg.wandb_tags = (
    "v038",
    "E08",
    "stand-hold",
    "constants-pose",
    "protected-residual-actor",
    "original-pretrain",
    "fresh-critic",
  )
  return cfg
