"""Nominal GMO + contact-feasible force projection + causal residual model.

The CPU physics reference uses only q, v, nominal dynamics, actuator torque and
geometric support estimates. Injected force and true contact forces are labels only.
"""

import numpy as np
import torch
from scipy.optimize import Bounds, LinearConstraint, minimize
from torch import nn


class MomentumProjection:
  def __init__(self, env):
    import mujoco

    self.mj = mujoco
    self.model = env.sim.mj_model
    self.data = [mujoco.MjData(self.model) for _ in range(env.num_envs)]
    self.nv = self.model.nv
    self.p_hat = np.zeros((env.num_envs, self.nv))
    self.r = self.p_hat.copy()
    self.last_m = [None] * env.num_envs
    self.initial = np.ones(env.num_envs, dtype=bool)
    self.support = []
    for i in range(self.model.nsite):
      name = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_SITE, i) or ""
      if name.split("/")[-1] in ("left_foot", "right_foot", "left_hand", "right_hand"):
        self.support.append(i)
    robot = env.scene["robot"]
    self.body_id = int(robot.indexing.body_ids[robot.body_names.index("base_link")])
    self.weight = float(self.model.body_mass.sum()) * 9.81
    self.last_x = [None] * env.num_envs
    self.features = np.zeros((env.num_envs, self.nv + 3))

  def reset(self, ids):
    for i in ids.detach().cpu().tolist():
      self.initial[i] = True
      self.r[i] = 0
      self.last_x[i] = None

  def update(self, env, ids=None):
    d = env.sim.data
    q = d.qpos.detach().cpu().numpy()
    v = d.qvel.detach().cpu().numpy()
    tau = d.qfrc_actuator.detach().cpu().numpy()
    indices = range(env.num_envs) if ids is None else ids.cpu().tolist()
    for i in indices:
      md = self.data[i]
      md.qpos[:] = q[i]
      md.qvel[:] = v[i]
      self.mj.mj_forward(self.model, md)
      M = np.zeros((self.nv, self.nv))
      self.mj.mj_fullM(self.model, md, M)
      momentum = M @ v[i]
      if self.initial[i]:
        self.p_hat[i] = momentum
        self.last_m[i] = M.copy()
        self.initial[i] = False
      dt = env.step_dt
      u = tau[i] + md.qfrc_passive - md.qfrc_bias + (M - self.last_m[i]) @ v[i] / dt
      error = momentum - self.p_hat[i]
      self.p_hat[i] += dt * (u + self.r[i] + 20 * error)
      self.r[i] += dt * 100 * error
      self.last_m[i] = M.copy()
      # Geometric contact heuristic, not simulator contact-force truth.
      active = [s for s in self.support if md.site_xpos[s, 2] < 0.025]
      mats = []
      for s in active:
        jp = np.zeros((3, self.nv))
        jr = np.zeros_like(jp)
        self.mj.mj_jacSite(self.model, md, jp, jr, s)
        mats.append(jp.T)
      jp = np.zeros((3, self.nv))
      jr = np.zeros_like(jp)
      # Known torso attachment; unseen contact sites remain held-out tests.
      point = md.xipos[self.body_id].copy() + np.array([0, 0, 0.025])
      self.mj.mj_jac(self.model, md, jp, jr, point, self.body_id)
      mats.append(jp.T)
      B = np.concatenate(mats, axis=1)
      k = len(active)
      dim = B.shape[1]
      H = B.T @ B + np.eye(dim) * 0.005
      g = -B.T @ self.r[i]
      lo = np.full(dim, -np.inf)
      hi = np.full(dim, np.inf)
      A = []
      for c in range(k):
        lo[c * 3 + 2] = 0
        for axis in [0, 1]:
          for sign in [-1, 1]:
            row = np.zeros(dim)
            row[c * 3 + axis] = sign
            row[c * 3 + 2] = -0.7
            A.append(row)
      initial = np.zeros(dim)
      if k:
        initial[2 : 3 * k : 3] = self.weight / k
      constraints = [LinearConstraint(np.array(A), -np.inf, 0)] if A else []
      if self.last_x[i] is not None and len(self.last_x[i]) == dim:
        initial = self.last_x[i]
      solution = minimize(
        lambda x, H=H, g=g: 0.5 * x @ H @ x + g @ x,
        initial,
        jac=lambda x, H=H, g=g: H @ x + g,
        method="SLSQP",
        bounds=Bounds(lo, hi),
        constraints=constraints,
        options={"maxiter": 25, "ftol": 1e-5},
      )
      if solution.success and np.isfinite(solution.x).all():
        self.last_x[i] = solution.x
        force = solution.x[-3:]
      else:
        force = np.zeros(3)
      yaw = env.scene["robot"].data.heading_w[i].item()
      c, s = np.cos(yaw), np.sin(yaw)
      fh = np.array(
        [c * force[0] + s * force[1], -s * force[0] + c * force[1], force[2]]
      )
      self.features[i] = np.concatenate((fh / self.weight, self.r[i] / self.weight))
    return torch.as_tensor(self.features.copy(), device=env.device, dtype=torch.float32)


def proprioception(env):
  d = env.scene["robot"].data
  return torch.cat(
    (
      d.joint_pos,
      d.joint_vel / 10,
      d.qfrc_actuator / 12.5,
      d.root_link_ang_vel_b / 5,
      d.projected_gravity_b,
      d.root_link_lin_vel_b,
    ),
    -1,
  )


class ResidualTCN(nn.Module):
  def __init__(self, features, channels=64):
    super().__init__()
    self.net = nn.Sequential(
      nn.Conv1d(features, channels, 3),
      nn.ELU(),
      nn.Conv1d(channels, channels, 3),
      nn.ELU(),
      nn.Conv1d(channels, channels, 3),
      nn.ELU(),
    )
    self.head = nn.Linear(channels, 3)

  def forward(self, x):
    return self.head(self.net(x.transpose(1, 2))[..., -1])


class OnlineEstimator:
  def __init__(self, env, path):
    ckpt = torch.load(path, map_location=env.device, weights_only=False)
    self.direct = ckpt.get("kind") == "proprio-tcn-v2"
    self.physics = None if self.direct else MomentumProjection(env)
    self.model = ResidualTCN(ckpt["features"]).to(env.device).eval()
    self.model.load_state_dict(ckpt["state"])
    self.mean = ckpt["mean"].to(env.device)
    self.std = ckpt["std"].to(env.device)
    self.history = torch.zeros(env.num_envs, 20, ckpt["features"], device=env.device)
    self.filtered = torch.zeros(env.num_envs, 3, device=env.device)
    self.weight = float(env.sim.mj_model.body_mass.sum()) * 9.81
    self.count = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)

  def reset(self, ids):
    if self.physics is not None:
      self.physics.reset(ids)
    self.count[ids] = 0
    self.history[ids] = 0
    self.filtered[ids] = 0

  @torch.inference_mode()
  def update(self, env, ids=None):
    ids = torch.arange(env.num_envs, device=env.device) if ids is None else ids
    physical = None if self.direct else self.physics.update(env, ids)
    features = (
      proprioception(env)
      if self.direct
      else torch.cat((proprioception(env), physical), -1)
    )
    self.history[ids] = torch.roll(self.history[ids], -1, 1)
    self.history[ids, -1] = (features[ids] - self.mean) / self.std
    self.count[ids] += 1
    prediction = self.model(self.history[ids])
    if physical is not None:
      prediction = physical[ids, :3] + prediction
    if self.direct:
      prediction[self.count[ids] < 20] = 0
    force = prediction.clamp(-0.15, 0.15) * self.weight
    self.filtered[ids] = 0.6 * self.filtered[ids] + 0.4 * force
    return self.filtered
