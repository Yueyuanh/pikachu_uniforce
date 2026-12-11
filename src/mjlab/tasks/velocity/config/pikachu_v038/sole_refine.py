"""Named rear-foot geometry and bounded PPO sole-refinement recipes."""

from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np
import torch

from mjlab.managers import RewardTermCfg
from mjlab.tasks.pikachu_foot_telemetry import build_foot_sensor_grid
from mjlab.tasks.velocity.config.pikachu_v038._baseline.crawl.mdp import crawl_heading
from mjlab.tasks.velocity.config.pikachu_v038.posture_refine import (
  ROOT,
  posture_refine_env_cfg,
  posture_refine_rl_cfg,
  shaping_scale,
)
from mjlab.utils.lab_api.math import quat_apply, quat_apply_inverse

TASK_ID = "Mjlab-Velocity-Flat-Pikachu-V038-Crawl-Sole-Refine"
INITIAL_PARENT = ROOT / (
  "logs/rsl_rl/pikachu_v038/velocity-flat/crawl-posture-refine-e03-23dof/"
  "3-pilot/E03-R01-26-12-07/checkpoints/model_2250.pt"
)


@dataclass(frozen=True)
class SoleRecipe:
  stance: float = 0.35
  approach: float = 0.35
  coverage: float = 0.12
  heading: float = 0.08
  width: float = 0.10
  learning_rate: float = 1e-5


def rear_contact_indices(names):
  result = []
  for side in ("left", "right"):
    matches = [
      i for i, n in enumerate(names) if n.rsplit("/", 1)[-1] == f"{side}_ankle_link"
    ]
    if len(matches) != 1:
      raise ValueError(f"expected one {side} ankle contact slot: {names}")
    result.append(matches[0])
  return result


def deadzone(value, tolerance, scale):
  return ((value.abs() - tolerance).clamp_min(0) / scale).square().clamp_max(4)


def per_foot_mean(value, gate):
  return (value * gate).sum(-1) / gate.sum(-1).clamp_min(1)


def approach_gate(clearance, vertical_speed, contact):
  return (
    (clearance < 0.02) & (clearance > -0.002) & (vertical_speed < -0.005) & ~contact
  )


def straight_gate(command):
  return (command[:, 1].abs() < 0.02) & (command[:, 2].abs() < 0.06)


class RearGeometry:
  def __init__(self, env):
    self.grid = build_foot_sensor_grid(env)
    self.sensor = env.scene["feet_ground_contact"]
    self.permutation = rear_contact_indices(self.sensor.primary_names)
    self.local = torch.stack(
      [self.grid.local_pos[self.grid.side == i] for i in range(2)]
    )
    self.normal = torch.stack(
      [self.grid.local_normal[self.grid.side == i].mean(0) for i in range(2)]
    )
    robot = env.scene["robot"]
    self.body_ids = self.grid.body_local_ids
    global_ids = robot.indexing.body_ids[self.body_ids].cpu().tolist()
    rest = mujoco.MjData(env.sim.mj_model)
    mujoco.mj_forward(env.sim.mj_model, rest)
    axes = np.array(
      [rest.xmat[b].reshape(3, 3).T @ np.array([1.0, 0.0, 0.0]) for b in global_ids]
    )
    self.axis = self.local.new_tensor(axes)
    longitudinal = (self.local * self.axis[:, None]).sum(-1)
    self.toe = longitudinal >= longitudinal.amax(-1, keepdim=True) - 1e-4
    self.heel = longitudinal <= longitudinal.amin(-1, keepdim=True) + 1e-4
    self.step = -1
    self.cached = {}

  def invalidate(self):
    self.step = -1

  def state(self, env):
    if self.step == env.common_step_counter:
      return self.cached
    robot = env.scene["robot"]
    pose = robot.data.body_link_pose_w[:, self.body_ids]
    quat = pose[..., 3:7]
    count = self.local.shape[1]
    points = pose[..., None, :3] + quat_apply(
      quat[:, :, None].expand(-1, -1, count, -1),
      self.local[None].expand(env.num_envs, -1, -1, -1),
    )
    height = points[..., 2] - self.grid.ground_z
    normal = -quat_apply(quat, self.normal[None].expand(env.num_envs, -1, -1))
    tilt = torch.rad2deg(torch.atan2(normal[..., :2].norm(dim=-1), normal[..., 2]))
    heading = crawl_heading(robot.data.root_link_quat_w)
    forward = quat_apply(quat, self.axis[None].expand(env.num_envs, -1, -1))
    forward = quat_apply_inverse(heading[:, None].expand(-1, 2, -1), forward)
    yaw = torch.rad2deg(torch.atan2(forward[..., 1], forward[..., 0]))
    centers = points.mean(-2)
    relative = quat_apply_inverse(
      heading[:, None].expand(-1, 2, -1), centers - robot.data.root_link_pos_w[:, None]
    )
    contact = self.sensor.data.found[:, self.permutation] > 0
    toe_z = (height * self.toe).sum(-1) / self.toe.sum(-1)
    heel_z = (height * self.heel).sum(-1) / self.heel.sum(-1)
    velocity = robot.data.body_link_lin_vel_w[:, self.body_ids]
    self.cached = {
      "tilt": tilt,
      "yaw": yaw,
      "gap": (toe_z - heel_z).abs(),
      "contact": contact,
      "coverage": (height < 0.004).float().mean(-1),
      "clearance": height.amin(-1),
      "vertical_speed": velocity[..., 2],
      "width": relative[:, 0, 1] - relative[:, 1, 1],
      "slip": velocity[..., :2].norm(dim=-1),
      "contact_age": self.sensor.data.current_contact_time[:, self.permutation],
    }
    self.step = env.common_step_counter
    return self.cached


def geometry(env):
  if not hasattr(env, "_v038_rear_geometry"):
    env._v038_rear_geometry = RearGeometry(env)
  return env._v038_rear_geometry


def constraint_cost(state, command, mode):
  contact = state["contact"]
  if mode == "stance":
    cost = deadzone(state["tilt"], 3.0, 10.0) + 0.5 * deadzone(
      state["gap"], 0.003, 0.008
    )
    return per_foot_mean(cost, contact)
  if mode == "approach":
    gate = approach_gate(state["clearance"], state["vertical_speed"], contact)
    return per_foot_mean(deadzone(state["tilt"], 3.0, 10.0), gate)
  if mode == "coverage":
    settled = contact * (state["contact_age"] / 0.06).clamp(0, 1)
    error = ((0.60 - state["coverage"]).clamp_min(0) / 0.40).square()
    return per_foot_mean(error, settled)
  if mode == "heading":
    return per_foot_mean(deadzone(state["yaw"], 3.0, 6.0), contact) * straight_gate(
      command
    )
  if mode == "width":
    error = (
      (0.16 - state["width"]).clamp_min(0) + (state["width"] - 0.19).clamp_min(0)
    ) / 0.02
    return error.square().clamp_max(4) * contact.all(-1) * straight_gate(command)
  raise ValueError(mode)


class RearConstraint:
  def __init__(self, cfg, env):
    self.geometry = geometry(env)

  def reset(self, env_ids=None):
    self.geometry.invalidate()

  def __call__(self, env, mode, warmup_updates=500):
    command = env.command_manager.get_command("twist")
    return constraint_cost(self.geometry.state(env), command, mode) * shaping_scale(
      env, warmup_updates
    )


def sole_refine_env_cfg(play=False, recipe=None):
  recipe = recipe or SoleRecipe()
  cfg = posture_refine_env_cfg(play)
  cfg.rewards.pop("landing_flat_refine")
  for name in ("stance", "approach", "coverage", "heading", "width"):
    cfg.rewards[f"rear_sole_{name}"] = RewardTermCfg(
      func=RearConstraint, weight=-getattr(recipe, name), params={"mode": name}
    )
  return cfg


def sole_refine_rl_cfg(parent: Path = INITIAL_PARENT, recipe=None):
  cfg = posture_refine_rl_cfg()
  cfg.source_checkpoint = str(parent)
  cfg.source_sha256 = ""
  cfg.algorithm.learning_rate = (recipe or SoleRecipe()).learning_rate
  cfg.experiment_name = "pikachu_v038/velocity-flat/crawl-sole-refine-e04-23dof"
  cfg.wandb_project = "pikachu-v038-crawl-sole-refine"
  cfg.wandb_tags = ("v038", "crawl", "sole-refine", "bounded-auto-iteration")
  return cfg
