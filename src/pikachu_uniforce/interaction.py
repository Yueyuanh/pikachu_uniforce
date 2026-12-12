"""Single-body mouse tether; no GUI callback is allowed to touch simulation."""

from dataclasses import dataclass
from threading import RLock

import numpy as np
import torch

from .tasks import FollowCommand, FollowCommandCfg, admittance, heading_rotate


@dataclass
class Grab:
  body_id: int
  local_point: np.ndarray
  target_scene: np.ndarray
  client_id: int


class MouseTether:
  def __init__(self):
    self.lock = RLock()
    self.grab = None
    self.stiffness = 40.0
    self.damping = 0.5
    self.max_force = 5.0
    self.last_force = np.zeros(3)
    self.last_point = np.zeros(3)
    self.positions = None
    self.rotations = None
    self.offset = np.zeros(3)

  def sync(self, positions, rotations, offset):
    with self.lock:
      self.positions = np.asarray(positions).copy()
      self.rotations = np.asarray(rotations).copy()
      self.offset = np.asarray(offset).copy()

  def start(self, body_id, point_scene, target_scene, client_id):
    with self.lock:
      if self.positions is None:
        return
      if self.grab is not None and self.grab.client_id != client_id:
        return
      point = np.asarray(point_scene) - self.offset
      local = self.rotations[body_id].T @ (point - self.positions[body_id])
      self.grab = Grab(body_id, local, np.asarray(target_scene).copy(), client_id)

  def move(self, target_scene, client_id):
    with self.lock:
      if self.grab is not None and self.grab.client_id == client_id:
        self.grab.target_scene = np.asarray(target_scene).copy()

  def clear(self, client_id=None):
    with self.lock:
      if client_id is None or self.grab is None or self.grab.client_id == client_id:
        self.grab = None
        self.last_force[:] = 0

  def wrench(self, positions, rotations, com_positions, velocities):
    forces = np.zeros((len(positions), 3), dtype=np.float32)
    torques = np.zeros_like(forces)
    with self.lock:
      grab = self.grab
      if grab is None:
        return forces, torques
      i = grab.body_id
      point = positions[i] + rotations[i] @ grab.local_point
      arm = point - com_positions[i]
      # Entity body_com_vel_w is [linear, angular] at each body COM.
      point_velocity = velocities[i, :3] + np.cross(velocities[i, 3:], arm)
      force = (
        self.stiffness * (grab.target_scene - self.offset - point)
        - self.damping * point_velocity
      )
      norm = np.linalg.norm(force)
      if norm > self.max_force:
        force *= self.max_force / norm
      forces[i] = force
      torques[i] = np.cross(arm, force)
      self.last_force = force.copy()
      self.last_point = point.copy()
      return forces, torques


class InteractiveCommandCfg(FollowCommandCfg):
  def build(self, env):
    return InteractiveCommand(self, env)


class InteractiveCommand(FollowCommand):
  def __init__(self, cfg, env):
    super().__init__(cfg, env)
    self.manual_forces = torch.zeros(
      self.num_envs, self.robot.num_bodies, 3, device=self.device
    )
    self.manual_torques = torch.zeros_like(self.manual_forces)
    self.used_force_h = torch.zeros_like(self.force_h)
    self.default_velocity = torch.zeros_like(self.reference)
    self.force_response = torch.zeros_like(self.reference)

  def _resample_command(self, env_ids):
    super()._resample_command(env_ids)
    self.manual_forces[env_ids] = 0
    self.manual_torques[env_ids] = 0
    self.used_force_h[env_ids] = 0
    self.force_response[env_ids] = 0
    self.reference[env_ids] = self.default_velocity[env_ids]
    self.vel_command_b[env_ids] = self.reference[env_ids]

  def apply_wrench(self, forces=None, torques=None):
    if forces is not None:
      self.manual_forces.copy_(torch.as_tensor(forces, device=self.device).unsqueeze(0))
      self.manual_torques.copy_(
        torch.as_tensor(torques, device=self.device).unsqueeze(0)
      )
    self.force_h.copy_(
      heading_rotate(self.manual_forces.sum(1), self.robot.data.heading_w, inverse=True)
    )
    self.robot.write_external_wrench_to_sim(self.manual_forces, self.manual_torques)

  def _update_command(self, env_ids=None):
    ids = (
      torch.arange(self.num_envs, device=self.device) if env_ids is None else env_ids
    )
    self.apply_wrench()
    if self.estimator is not None:
      self.estimated_force_h[ids] = self.estimator.update(self._env, ids)[ids]
    used = self.estimated_force_h if self.cfg.source == "estimated" else self.force_h
    self.used_force_h[ids] = used[ids]
    ref = admittance(
      self.force_response[ids, :2],
      used[ids, :2],
      self._env.step_dt,
      damping=self.cfg.damping,
      limit=self.cfg.velocity_limit,
    )
    if self.cfg.mode == "crawl":
      ref[:, 0].clamp_(-0.12, self.cfg.velocity_limit)
      ref[:, 1].clamp_(-0.06, 0.06)
    self.force_response[ids, :2] = ref
    self.compose_velocity(ids)

  def compose_velocity(self, ids):
    self.reference[ids] = self.default_velocity[ids] + self.force_response[ids]
    for axis, name in enumerate(("lin_vel_x", "lin_vel_y", "ang_vel_z")):
      low, high = getattr(self.cfg.ranges, name)
      self.reference[ids, axis] = self.reference[ids, axis].clamp(low, high)
    self.vel_command_b[ids] = self.reference[ids]
    self.is_standing_env[ids] = self.reference[ids, :2].norm(dim=-1) < 0.02

  def set_default_velocity(self, value):
    self.default_velocity[:, :2] = torch.as_tensor(value, device=self.device)
    for axis, name in enumerate(("lin_vel_x", "lin_vel_y")):
      self.default_velocity[:, axis].clamp_(*getattr(self.cfg.ranges, name))
    self.compose_velocity(torch.arange(self.num_envs, device=self.device))

  def clear_control(self):
    self.manual_forces.zero_()
    self.manual_torques.zero_()
    self.force_h.zero_()
    self.used_force_h.zero_()
    self.force_response.zero_()
    self.compose_velocity(torch.arange(self.num_envs, device=self.device))
    self.estimated_force_h.zero_()
    if self.estimator is not None:
      self.estimator.reset(torch.arange(self.num_envs, device=self.device))
    self.apply_wrench()
