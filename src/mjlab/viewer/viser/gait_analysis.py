"""Bounded, simulation-time gait observations independent of tasks and rendering."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import mujoco
import numpy as np

COLORS = ((56, 189, 248), (251, 146, 60), (167, 139, 250), (74, 222, 128))
HISTORY_SECONDS = 30.0


@dataclass(frozen=True)
class Support:
  key: str
  label: str
  body_id: int
  geom_ids: tuple[int, ...]
  site_id: int = -1
  geom_id: int = -1
  front: bool = False
  hand: bool = False
  sole_pos: tuple[float, ...] = (0.0, 0.0, 0.0)
  sole_mat: tuple[float, ...] = (1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0)
  sole_size: tuple[float, float] = (0.04, 0.03)


def _rotation(quat: np.ndarray) -> np.ndarray:
  mat = np.empty(9)
  mujoco.mju_quat2Mat(mat, quat)
  return mat.reshape(3, 3)


def support_surface_point(model, support: Support, down: np.ndarray) -> np.ndarray:
  """Lowest collision-surface point in the body's current local down direction."""
  points = []
  for g in support.geom_ids:
    rot = _rotation(model.geom_quat[g])
    direction = rot.T @ down
    size = model.geom_size[g]
    kind = model.geom_type[g]
    if kind == mujoco.mjtGeom.mjGEOM_MESH:
      mesh = model.mesh(int(model.geom_dataid[g]))
      start, count = int(mesh.vertadr[0]), int(mesh.vertnum[0])
      vertices = model.mesh_vert[start : start + count]
      projection = vertices @ direction
      local = vertices[projection >= projection.max() - 1e-5].mean(axis=0)
    elif kind == mujoco.mjtGeom.mjGEOM_BOX:
      local = size * np.sign(direction)
    elif kind == mujoco.mjtGeom.mjGEOM_ELLIPSOID:
      local = size**2 * direction / np.linalg.norm(size * direction)
    elif kind in (mujoco.mjtGeom.mjGEOM_SPHERE, mujoco.mjtGeom.mjGEOM_CAPSULE):
      local = size[0] * direction
      if kind == mujoco.mjtGeom.mjGEOM_CAPSULE:
        local[2] += size[1] * np.sign(direction[2])
    elif kind == mujoco.mjtGeom.mjGEOM_CYLINDER:
      local = np.zeros(3)
      norm = np.linalg.norm(direction[:2])
      if norm > 1e-10:
        local[:2] = size[0] * direction[:2] / norm
      local[2] = size[1] * np.sign(direction[2])
    else:
      continue
    points.append(model.geom_pos[g] + rot @ local)
  if not points:
    return np.asarray(support.sole_pos)
  points = np.asarray(points)
  projection = points @ down
  return points[projection >= projection.max() - 1e-5].mean(axis=0)


def _sole_geometry(model, rest, body, geoms):
  """Sole bounds in a reference-level frame, excluding ankle/leg geometry."""
  foot_geoms = [g for g in geoms if "foot" in model.geom(g).name.lower()]
  geoms = foot_geoms or list(geoms)
  # Like the foot telemetry grid, infer down from qpos0, including mirrored feet.
  frame = rest.xmat[body].reshape(3, 3).T.copy()
  bounds = []
  for g in geoms:
    center = frame.T @ model.geom_pos[g]
    rot = frame.T @ _rotation(model.geom_quat[g])
    size = model.geom_size[g]
    kind = model.geom_type[g]
    if kind == mujoco.mjtGeom.mjGEOM_SPHERE:
      extent = np.full(3, size[0])
    elif kind == mujoco.mjtGeom.mjGEOM_CAPSULE:
      extent = np.abs(rot[:, 2]) * size[1] + size[0]
    elif kind == mujoco.mjtGeom.mjGEOM_CYLINDER:
      extent = np.linalg.norm(rot[:, :2], axis=1) * size[0]
      extent += np.abs(rot[:, 2]) * size[1]
    elif kind == mujoco.mjtGeom.mjGEOM_BOX:
      extent = np.abs(rot) @ size
    elif kind == mujoco.mjtGeom.mjGEOM_ELLIPSOID:
      extent = np.linalg.norm(rot * size, axis=1)
    elif kind == mujoco.mjtGeom.mjGEOM_MESH:
      mesh = model.mesh(int(model.geom_dataid[g]))
      start, count = int(mesh.vertadr[0]), int(mesh.vertnum[0])
      vertices = model.mesh_vert[start : start + count] @ rot.T + center
      bounds.extend((vertices.min(axis=0), vertices.max(axis=0)))
      continue
    else:
      continue
    bounds.extend((center - extent, center + extent))
  if not bounds:
    raise ValueError(f"无法计算 {model.body(body).name} 的脚底形状")
  low, high = np.min(bounds, axis=0), np.max(bounds, axis=0)
  center = (low + high) / 2
  center[2] = low[2]
  return (
    tuple(frame @ center),
    tuple(frame.reshape(-1)),
    tuple(np.maximum(high[:2] - low[:2], 0.005)),
  )


def discover_supports(model: mujoco.MjModel, robot_body_ids: set[int]) -> list[Support]:
  """Resolve named sole sites, with collision-geom fallback for stock quadrupeds."""
  aliases = {
    "left_hand": ("FL", "左前", True),
    "right_hand": ("FR", "右前", True),
    "left_foot": ("HL", "左脚", False),
    "right_foot": ("HR", "右脚", False),
    "fl": ("FL", "左前", True),
    "fr": ("FR", "右前", True),
    "hl": ("HL", "左后", False),
    "hr": ("HR", "右后", False),
    "rl": ("HL", "左后", False),
    "rr": ("HR", "右后", False),
    "left_ankle": ("HL", "左脚", False),
    "right_ankle": ("HR", "右脚", False),
  }
  found: dict[str, Support] = {}
  rest = mujoco.MjData(model)
  mujoco.mj_forward(model, rest)
  for kind, count in (("site", model.nsite), ("geom", model.ngeom)):
    for index in range(count):
      element = getattr(model, kind)(index)
      body = int(getattr(model, f"{kind}_bodyid")[index])
      if body not in robot_body_ids:
        continue
      name = element.name.rsplit("/", 1)[-1].lower()
      if kind == "geom" and "foot" not in name:
        continue
      alias = next((a for a in aliases if name == a or name.startswith(a + "_")), None)
      if alias is None:
        continue
      key, label, front = aliases[alias]
      if key in found:
        continue
      geoms = tuple(
        g
        for g in range(model.ngeom)
        if int(model.geom_bodyid[g]) == body
        and (model.geom_contype[g] or model.geom_conaffinity[g])
      )
      if not geoms:
        continue
      hand = alias.endswith("_hand")
      if hand:
        sole_pos = tuple(model.site_pos[index])
        sole_mat = tuple(_rotation(model.site_quat[index]).reshape(-1))
        sole_size = (0.04, 0.03)
      else:
        sole_pos, sole_mat, sole_size = _sole_geometry(model, rest, body, geoms)
      found[key] = Support(
        key,
        label,
        body,
        geoms,
        site_id=index if kind == "site" else -1,
        geom_id=index if kind == "geom" else -1,
        front=front,
        hand=hand,
        sole_pos=sole_pos,
        sole_mat=sole_mat,
        sole_size=sole_size,
      )
  return [found[k] for k in ("FL", "FR", "HL", "HR") if k in found]


def ground_contacts(
  geom_pairs: np.ndarray,
  support_geoms: tuple[tuple[int, ...], ...],
  ground_geoms: set[int],
) -> list[bool]:
  """Only collisions with static terrain count; self contacts never count."""
  touching = set()
  for a, b in geom_pairs:
    if int(a) in ground_geoms:
      touching.add(int(b))
    if int(b) in ground_geoms:
      touching.add(int(a))
  return [bool(touching.intersection(ids)) for ids in support_geoms]


class GaitHistory:
  """Measure per-limb cycles between true touchdowns; retain at most 30 s."""

  def __init__(self, count: int, step_dt: float):
    self.step_dt = step_dt
    self.rows: deque = deque(maxlen=min(15_000, int(30 / step_dt) + 2))
    self.traces: list[deque] = [deque(maxlen=self.rows.maxlen) for _ in range(count)]
    # A valid cycle is longer than 0.08s, so 512 holds every touchdown in 30s.
    self.landings: list[deque] = [deque(maxlen=512) for _ in range(count)]
    self.previous: list[bool | None] = [None] * count
    self.air_since: list[float | None] = [None] * count
    self.touchdown: list[float | None] = [None] * count
    self.touchdown_pos: list[np.ndarray | None] = [None] * count
    self.frequency: list[float | None] = [None] * count
    self.stride: list[float | None] = [None] * count
    self.last_time = -1.0

  def append(self, t: float, contacts: list[bool], poses: np.ndarray) -> None:
    if t <= self.last_time:
      return
    self.last_time = t
    self.rows.append([t, *map(int, contacts)])
    while self.rows and self.rows[0][0] < t - 30:
      self.rows.popleft()
    for i, contact in enumerate(contacts):
      pose = poses[i].copy()
      self.traces[i].append((t, pose[:3]))
      while self.traces[i] and self.traces[i][0][0] < t - HISTORY_SECONDS:
        self.traces[i].popleft()
      if not contact and self.previous[i] is not False:
        self.air_since[i] = t
      if contact and self.previous[i] is False:
        air = self.air_since[i]
        if air is not None and t - air >= max(0.035, self.step_dt * 1.5):
          last = self.touchdown[i]
          last_pos = self.touchdown_pos[i]
          if last is not None and last_pos is not None and t - last > 0.08:
            self.frequency[i] = 1 / (t - last)
            self.stride[i] = float(np.linalg.norm(pose[:2] - last_pos[:2]))
          self.touchdown[i] = t
          self.touchdown_pos[i] = pose[:3].copy()
          self.landings[i].append((t, pose))
      touchdown = self.touchdown[i]
      if touchdown is not None:
        # Invalidate old cycles at rest instead of showing the last walking value.
        frequency = self.frequency[i]
        period = 1 / frequency if frequency else 1.5
        if t - touchdown > max(2.0, 2.5 * period):
          self.frequency[i] = None
          self.stride[i] = None
          self.touchdown[i] = None
          self.touchdown_pos[i] = None
      self.previous[i] = contact
      while self.landings[i] and self.landings[i][0][0] < t - HISTORY_SECONDS:
        self.landings[i].popleft()

  def summary(self) -> dict:
    return {"frequency": self.frequency, "stride": self.stride}
