"""Capability A: real point forces and bounded force-follow velocity targets."""

import copy
import math
from dataclasses import dataclass
from pathlib import Path

import torch

from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import MjlabOnPolicyRunner
from mjlab.tasks.registry import register_mjlab_task
from mjlab.tasks.velocity.config.pikachu_v038.posture_refine import (
  posture_refine_env_cfg,
)
from mjlab.tasks.velocity.config.pikachu_v038.rl_cfg import _base_ppo_cfg
from mjlab.tasks.velocity.config.pikachu_v038.stand_hold import stand_hold_env_cfg
from mjlab.tasks.velocity.config.pikachu_v038.stand_hold_runner import HoldActor
from mjlab.tasks.velocity.mdp import UniformVelocityCommand, UniformVelocityCommandCfg

ROOT = Path(__file__).resolve().parents[2]
TASKS = {
  m: f"Mjlab-Interaction-Flat-Pikachu-V038-Force-Follow-{m.title()}"
  for m in ("biped", "crawl")
}


def heading_rotate(x, yaw, inverse=False):
  a = -yaw if inverse else yaw
  c, s = a.cos(), a.sin()
  return torch.stack(
    (c * x[:, 0] - s * x[:, 1], s * x[:, 0] + c * x[:, 1], x[:, 2]), -1
  )


def admittance(previous, force, dt, mass=2.0, damping=15.0, limit=0.2):
  active = torch.sign(force) * (force.abs() - 0.3).clamp_min(0)
  decay = math.exp(-damping * dt / mass)
  return (decay * previous + (1 - decay) * active / damping).clamp(-limit, limit)


class FollowHoldActor(HoldActor):
  def __init__(self, *args, **kwargs):
    super().__init__(*args, **kwargs)
    # New task explicitly permits locomotion fine-tuning of the parent actor.
    for p in self.mlp.parameters():
      p.requires_grad_(True)
    if self.distribution is not None:
      for p in self.distribution.parameters():
        p.requires_grad_(True)


@dataclass(kw_only=True)
class FollowCommandCfg(UniformVelocityCommandCfg):
  mode: str = "crawl"
  force_fraction: float = 0.04
  velocity_limit: float = 0.20
  damping: float = 15.0
  source: str = "oracle"
  estimator_path: str = ""

  def build(self, env):
    return FollowCommand(self, env)


class FollowCommand(UniformVelocityCommand):
  def __init__(self, cfg, env):
    super().__init__(cfg, env)
    self.force_h = torch.zeros(self.num_envs, 3, device=self.device)
    self.nominal_force = torch.zeros_like(self.force_h)
    self.estimated_force_h = torch.zeros_like(self.force_h)
    self.reference = torch.zeros_like(self.force_h)
    self.body = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
    self.last_step = torch.full_like(self.body, -1)
    self.body_choices = (
      ["base_link"]
      if cfg.mode == "crawl"
      else ["base_link", "left_elbow_link", "right_elbow_link"]
    )
    self.ids = [self.robot.body_names.index(n) for n in self.body_choices]
    self.weight = float(env.sim.mj_model.body_mass.sum()) * 9.81
    self.fixed_case = None
    self.estimator = None
    if cfg.source == "estimated":
      from .estimator import OnlineEstimator

      self.estimator = OnlineEstimator(env, cfg.estimator_path)

  def _resample_command(self, env_ids):
    # Initialization of CommandTerm happens before these tensors are used.
    self.force_h[env_ids] = 0
    self.reference[env_ids] = 0
    self.vel_command_b[env_ids] = 0
    self.last_step[env_ids] = -1
    angle = torch.randint(0, 8, (len(env_ids),), device=self.device) * math.pi / 4
    amplitude = (
      self.weight
      * self.cfg.force_fraction
      * (0.4 + 0.6 * torch.rand(len(env_ids), device=self.device))
    )
    amplitude *= torch.rand(len(env_ids), device=self.device) > 0.25
    self.nominal_force[env_ids, 0] = angle.cos() * amplitude
    self.nominal_force[env_ids, 1] = angle.sin() * amplitude
    self.body[env_ids] = torch.randint(
      len(self.ids), (len(env_ids),), device=self.device
    )
    if self.estimator is not None:
      self.estimator.reset(env_ids)

  def _update_command(self, env_ids=None):
    ids = (
      torch.arange(self.num_envs, device=self.device) if env_ids is None else env_ids
    )
    steps = self._env.episode_length_buf[ids]
    fresh = self.last_step[ids] != steps
    ids = ids[fresh]
    if not len(ids):
      return
    self.last_step[ids] = self._env.episode_length_buf[ids]
    t = self._env.episode_length_buf[ids].float() * self._env.step_dt
    scale = ((t - 2.0) / 0.3).clamp(0, 1) * ((5.0 - t) / 0.3).clamp(0, 1)
    target = self.nominal_force[ids].clone()
    if self.fixed_case is not None:
      angle, fraction, body, kind = self.fixed_case
      target[:] = (
        target.new_tensor([math.cos(angle), math.sin(angle), 0])
        * self.weight
        * fraction
      )
      self.body[ids] = body
      if kind == "reverse":
        target[t >= 3.5] *= -1
      elif kind == "pulse":
        scale *= t < 2.5
      elif kind == "rope":
        # Tension-only compliant tether to a moving world anchor.
        pos = self.robot.data.root_link_pos_w[ids]
        origins = self._env.scene.env_origins[ids]
        direction = target.new_tensor([math.cos(angle), math.sin(angle), 0])
        anchor = (
          origins[:, :2] + direction[:2] * (0.4 + (t - 2).clamp_min(0) * 0.08)[:, None]
        )
        delta = anchor - pos[:, :2]
        distance = delta.norm(dim=-1).clamp_min(1e-6)
        tension = (20 * (distance - 0.35)).clamp(0, self.weight * fraction)
        target[:, :2] = delta / distance[:, None] * tension[:, None]
    self.force_h[ids] = (
      heading_rotate(target, self.robot.data.heading_w[ids], inverse=True)
      * scale[:, None]
    )
    if self.cfg.source == "estimated":
      estimated = self.estimator.update(self._env, ids)
      self.estimated_force_h[ids] = estimated[ids]
      used = self.estimated_force_h[ids]
    elif self.cfg.source == "zero":
      used = torch.zeros_like(self.force_h[ids])
    else:
      used = self.force_h[ids]
    ref = admittance(
      self.reference[ids, :2],
      used[:, :2],
      self._env.step_dt,
      damping=self.cfg.damping,
      limit=self.cfg.velocity_limit,
    )
    # Crawl lateral command remains within the parent's supported range.
    if self.cfg.mode == "crawl":
      ref[:, 0].clamp_(-0.12, self.cfg.velocity_limit)
      ref[:, 1].clamp_(-0.06, 0.06)
    self.reference[ids, :2] = ref
    self.vel_command_b[ids] = self.reference[ids]
    self.is_standing_env[ids] = self.reference[ids, :2].norm(dim=-1) < 0.02
    world = heading_rotate(self.force_h[ids], self.robot.data.heading_w[ids])
    forces = torch.zeros(len(ids), self.robot.num_bodies, 3, device=self.device)
    torques = torch.zeros_like(forces)
    for j, link in enumerate(self.ids):
      select = self.body[ids] == j
      forces[select, link] = world[select]
      # Offset point measured from link COM in heading frame.
      offset = world.new_tensor([0, 0, 0.025]).expand(len(ids), -1)
      torques[select, link] = torch.cross(offset[select], world[select], dim=-1)
    self.robot.write_external_wrench_to_sim(forces, torques, env_ids=ids)


def env_cfg(mode, play=False, source="oracle", estimator_path=""):
  cfg = (
    stand_hold_env_cfg(play=play)
    if mode == "biped"
    else posture_refine_env_cfg(play=play)
  )
  old = cfg.commands["twist"]
  values = {
    k: copy.deepcopy(v)
    for k, v in vars(old).items()
    if k in UniformVelocityCommandCfg.__dataclass_fields__
  }
  values.update(
    heading_command=False,
    debug_vis=False,
    rel_standing_envs=0.0,
    rel_heading_envs=0.0,
    rel_world_envs=0.0,
    init_velocity_prob=0.0,
    resampling_time_range=(10.0, 10.0),
  )
  values["ranges"].heading = None
  cfg.commands["twist"] = FollowCommandCfg(
    **values, mode=mode, source=source, estimator_path=estimator_path
  )
  # Isolate applied forces from random velocity pushes and velocity curricula.
  cfg.events = {k: v for k, v in cfg.events.items() if v.mode in ("reset", "startup")}
  cfg.curriculum = {}
  cfg.episode_length_s = 10.0
  cfg.viewer.width, cfg.viewer.height = 1280, 720
  cfg.viewer.azimuth, cfg.viewer.elevation = 45, -15
  cfg.viewer.origin_type = cfg.viewer.OriginType.ASSET_BODY
  cfg.viewer.entity_name, cfg.viewer.body_name = "robot", "base_link"
  if play:
    for group in cfg.observations.values():
      group.enable_corruption = False
  return cfg


def rl_cfg(mode):
  cfg = _base_ppo_cfg(mode)
  cfg.algorithm.symmetry_cfg = None
  cfg.algorithm.learning_rate = 3e-5
  cfg.algorithm.schedule = "fixed"
  cfg.algorithm.entropy_coef = 0.001
  cfg.save_interval = 750
  cfg.max_iterations = 3000
  cfg.wandb_project = "pikachu-uniforce-v038"
  cfg.wandb_tags = ("ability-a", mode, "oracle-force", "e01")
  if mode == "biped":
    cfg.actor.class_name = "pikachu_uniforce.tasks:FollowHoldActor"
  return cfg


for mode, task in TASKS.items():
  register_mjlab_task(
    task_id=task,
    env_cfg=env_cfg(mode),
    play_env_cfg=env_cfg(mode, True),
    rl_cfg=rl_cfg(mode),
    runner_cls=MjlabOnPolicyRunner,
  )


class FollowEnv(ManagerBasedRlEnv):
  def step(self, action):
    self.last_applied_force_h = self.command_manager.get_term("twist").force_h.clone()
    return super().step(action)
