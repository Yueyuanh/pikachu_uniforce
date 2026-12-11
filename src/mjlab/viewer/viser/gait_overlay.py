"""Optional shared Viser gait HUD and world-space end-effector overlays."""

from __future__ import annotations

import html
import json
import time
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np
from viser import _messages

from mjlab.viewer.viser.gait_analysis import (
  COLORS,
  HISTORY_SECONDS,
  GaitHistory,
  discover_supports,
  ground_contacts,
  support_surface_point,
)


@dataclass(frozen=True)
class _DisplaySnapshot:
  history: GaitHistory
  time: float
  identity: tuple[int, str]
  active: tuple[int, ...]


def _footprint_mesh():
  # A thin sole block with clipped toe corners; local +X points toward the toes.
  outline = np.array(
    [[-0.5, -0.5], [0.3, -0.5], [0.5, -0.3], [0.5, 0.3], [0.3, 0.5], [-0.5, 0.5]]
  )
  vertices = np.vstack(
    [np.column_stack((outline, np.full(6, z))) for z in (0.0, 1.0)]
  ).astype(np.float32)
  faces = []
  for i in range(1, 5):
    faces.extend(((0, i + 1, i), (6, i + 6, i + 7)))
  for i in range(6):
    j = (i + 1) % 6
    faces.extend(((i, j, j + 6), (i, j + 6, i + 6)))
  return vertices, np.asarray(faces, dtype=np.uint32)


class ViserGaitOverlay:
  def __init__(self, server, env, scene):
    self.server, self.env, self.scene = server, env.unwrapped, scene
    self.supports = []
    self.history = None
    self.identity = None
    self.epoch = 0
    self.last_episode = -1
    self.last_step = -1
    self.last_publish = 0.0
    self.last_sample_time = 0.0
    self.handles = {}
    self.closed = False
    self.controls = {}
    self.error = ""
    self.hand_contacts = {}
    self.hand_local_points = {}
    self.pose_env = None
    self.duration_control = None
    self.freeze_control = None
    self._frozen: _DisplaySnapshot | None = None

  def setup_gui(self):
    with self.server.gui.add_folder("步态与足端", expand_by_default=False):
      for key, label in (
        ("chart", "显示步态相位图"),
        ("stats", "显示步频与步幅"),
        ("traces", "显示足底轨迹"),
        ("landings", "显示落点"),
        ("attitude", "显示落地足端姿态"),
      ):
        self.controls[key] = self.server.gui.add_checkbox(label, initial_value=False)
      self.mode = self.server.gui.add_dropdown(
        "支撑模式", options=("自动", "双足", "四足"), initial_value="自动"
      )
      self.duration_control = self.server.gui.add_number(
        "轨迹保留时长（秒）",
        initial_value=6.0,
        min=0.5,
        max=HISTORY_SECONDS,
        step=0.5,
        hint="轨迹与落点共用，按仿真时间保留 0.5–30 秒；暂停仿真时不消失。",
      )
      self.freeze_control = self.server.gui.add_checkbox(
        "冻结足端显示",
        initial_value=False,
        hint="冻结轨迹、落点、步态图与统计，仿真继续；取消后回到实时。",
      )
      self.server.gui.add_html(
        '<details class="pikachu-help"><summary>步态与足端说明</summary><p>'
        "图中色块=触地、空白=摆动；横轴为仿真秒。</p><p>"
        "步频=同一脚的完整周期/秒（Hz）；步幅=同一脚两次落点间的水平距离（m）。"
        "站立或数据不足时显示 —。轨迹取脚底中心或手部实际接触点；"
        "手抬起后继续跟踪手上对应的位置。落点仅显示脚，手不画脚印。"
        "落点用水平脚印表示；开启姿态后，脚印保留触地时的倾斜和朝向。"
        "轨迹和落点按上方时长共同保留，冻结后固定在原来的世界位置。"
        "重置、切换环境或支撑模式会清除冻结。图表也可单独暂停。</p></details>"
      )
      self.payload = self.server.gui.add_html('<span id="mjlab-gait-source"></span>')
    script = Path(__file__).with_suffix(".js").read_text()

    def connect(client):
      if not self.closed:
        client._websock_connection.queue_message(
          _messages.RunJavascriptMessage(source=script)
        )

    self._connect = connect
    self.server.on_client_connect(connect)

  @property
  def enabled(self):
    return not self.closed and any(c.value for c in self.controls.values())

  def _discover(self):
    model = self.env.sim.mj_model
    robot = self.env.scene["robot"]
    ids = set(robot.indexing.body_ids.cpu().tolist())
    self.supports = discover_supports(model, ids)
    self.adaptive_posture = any(
      s.site_id >= 0 and model.site(s.site_id).name.endswith("_hand")
      for s in self.supports
    )
    self.ground_geoms = {
      g
      for g in range(model.ngeom)
      if int(model.geom_bodyid[g]) not in ids
      and model.body_weldid[model.geom_bodyid[g]] == 0
    }
    if len(self.supports) not in (2, 4):
      self.supports = []
      raise ValueError("未找到可识别的双足/四足足端；请使用命名的 foot/hand site")

  def _poses(self, env_idx):
    data = self.env.sim.data
    poses = []
    for support in self.supports:
      body_pos = data.xpos[env_idx, support.body_id].cpu().numpy()
      body_mat = data.xmat[env_idx, support.body_id].cpu().numpy().reshape(3, 3)
      local = np.asarray(support.sole_pos)
      if support.hand:
        if support.key in self.hand_contacts:
          local = body_mat.T @ (self.hand_contacts[support.key] - body_pos)
          self.hand_local_points[support.key] = local
        elif support.key in self.hand_local_points:
          local = self.hand_local_points[support.key]
        else:
          local = support_surface_point(
            self.env.sim.mj_model, support, body_mat.T @ np.array([0.0, 0.0, -1.0])
          )
      pos = body_pos + body_mat @ local
      mat = body_mat @ np.asarray(support.sole_mat).reshape(3, 3)
      quat = np.empty(4)
      mujoco.mju_mat2Quat(quat, mat.astype(np.float64).reshape(9))
      poses.append(np.concatenate((pos, quat)))
    return np.array(poses)

  def _mode(self, poses):
    fronts = [i for i, s in enumerate(self.supports) if s.front]
    if self.mode.value != "自动":
      if self.mode.value == "四足" and len(self.supports) != 4:
        raise ValueError("当前模型只有两个可识别足端，请选择自动或双足")
      return self.mode.value
    if not fronts:
      return "双足"
    # Native quadrupeds keep all four feet, including during flight phases.
    if not self.adaptive_posture:
      return "四足"
    front_z = float(np.mean(poses[fronts, 2]))
    rear_z = float(
      np.mean(poses[[i for i, s in enumerate(self.supports) if not s.front], 2])
    )
    # Hysteresis avoids switching rows on every front-foot swing.
    threshold = 0.14 if self.identity and self.identity[1] == "四足" else 0.08
    return "四足" if front_z - rear_z < threshold else "双足"

  def _contacts(self, env_idx):
    data = self.env.sim.data
    n = int(data.nacon[0].item())
    contact = data.contact
    valid = (contact.worldid[:n] == env_idx) & (contact.dist[:n] <= 0)
    valid &= (contact.efc_address[:n] >= 0).any(dim=-1)
    pairs = contact.geom[:n][valid].cpu().numpy()
    self.hand_contacts = {}
    for support in self.supports:
      if not getattr(support, "hand", False):
        continue
      hits = np.array(
        [
          (int(a) in support.geom_ids and int(b) in self.ground_geoms)
          or (int(b) in support.geom_ids and int(a) in self.ground_geoms)
          for a, b in pairs
        ],
        dtype=bool,
      )
      if hits.any():
        positions = contact.pos[:n][valid].cpu().numpy()
        self.hand_contacts[support.key] = positions[hits].mean(axis=0)
    return ground_contacts(
      pairs, tuple(s.geom_ids for s in self.supports), self.ground_geoms
    )

  def sample(self, step: int, env_idx: int):
    """Called after each successful control step under the viewer's sim lock."""
    if not self.enabled:
      if self.history is not None:
        self.reset()
      return
    try:
      if not self.supports:
        self._discover()
      episode = int(self.env.episode_length_buf[env_idx].item())
      if (
        self.pose_env != env_idx or step < self.last_step or episode < self.last_episode
      ):
        self.hand_local_points.clear()
      self.pose_env = env_idx
      contacts = self._contacts(env_idx)
      if episode == 0:
        # Auto-reset poses and the preceding step's collision buffer can differ.
        self.hand_contacts.clear()
        self.hand_local_points.clear()
      poses = self._poses(env_idx)
      if not np.isfinite(poses).all():
        raise ValueError("足端位姿包含无效数值")
      mode = self._mode(poses)
      active = [i for i, s in enumerate(self.supports) if mode == "四足" or not s.front]
      identity = (env_idx, mode)
      if (
        identity != self.identity
        or step < self.last_step
        or episode < self.last_episode
      ):
        self.reset(keep_hand_points=True)
      self.identity = identity
      self.last_episode, self.last_step = episode, step
      self.active = active
      if self.history is None:
        self.history = GaitHistory(len(active), float(self.env.step_dt))
      self.last_sample_time = step * float(self.env.step_dt)
      # Auto-reset poses belong to the new episode, not to the last collision set.
      if episode == 0:
        return
      self.history.append(
        self.last_sample_time, [contacts[i] for i in active], poses[active]
      )
      self.error = ""
    except (AttributeError, KeyError, ValueError, IndexError, RuntimeError) as exc:
      self.error = f"步态数据暂不可用：{exc}"

  def reset(self, *, keep_hand_points=False):
    self._frozen = None
    if self.freeze_control is not None:
      self.freeze_control.value = False
    self.history = None
    self.identity = None
    self.last_episode = -1
    self.last_step = -1
    self.last_sample_time = 0.0
    if not keep_hand_points:
      self.hand_contacts.clear()
      self.hand_local_points.clear()
      self.pose_env = None
    self.epoch += 1
    self._clear_geometry()

  def refresh(self):
    """Send compact HUD snapshots and geometry at 10 Hz, even while sim-paused."""
    now = time.monotonic()
    if now - self.last_publish < 0.1:
      return
    self.last_publish = now
    requested = self.freeze_control is not None and self.freeze_control.value
    if not requested:
      self._frozen = None
    elif self._frozen is None and self.history is not None and self.history.rows:
      assert self.identity is not None
      self._frozen = _DisplaySnapshot(
        deepcopy(self.history), self.last_sample_time, self.identity, tuple(self.active)
      )
    snapshot = self._frozen
    history = snapshot.history if snapshot else self.history
    identity = snapshot.identity if snapshot else self.identity
    active = snapshot.active if snapshot else getattr(self, "active", ())
    chart, stats = (self.controls[k].value for k in ("chart", "stats"))
    packet = {
      "epoch": self.epoch,
      "chart": chart,
      "stats": stats,
      "error": self.error,
      "mode": identity[1] if identity else "等待仿真",
      "frozen": snapshot is not None,
      "limbs": [],
      "rows": [],
      "time": snapshot.time if snapshot else self.last_sample_time,
      "dt": float(self.env.step_dt),
    }
    if history is not None:
      assert identity is not None
      packet.update(history.summary())
      packet["limbs"] = [
        {
          "key": self.supports[i].key,
          "label": (
            self.supports[i].label.replace("脚", "后")
            if identity[1] == "四足"
            else self.supports[i].label
          ),
          "color": COLORS[j],
        }
        for j, i in enumerate(active)
      ]
      if chart:
        packet["rows"] = [[round(row[0], 5), *row[1:]] for row in history.rows]
      try:
        self._render_geometry()
      except (AttributeError, ValueError, RuntimeError) as exc:
        self._clear_geometry()
        packet["error"] = f"足端绘图暂不可用：{exc}"
    else:
      self._clear_geometry()
    encoded = html.escape(
      json.dumps(packet, ensure_ascii=False, allow_nan=False), quote=True
    )
    self.payload.content = f'<span id="mjlab-gait-source" data-packet="{encoded}" style="display:none"></span>'

  def _set_handle(self, key, factory, **kwargs):
    if key not in self.handles:
      self.handles[key] = factory("/fixed_bodies/gait/" + key, **kwargs)
    else:
      for name, value in kwargs.items():
        setattr(self.handles[key], name, value)

  def _render_geometry(self):
    assert self.history is not None
    snapshot = self._frozen
    history = snapshot.history if snapshot else self.history
    active = snapshot.active if snapshot else self.active
    now = snapshot.time if snapshot else self.last_sample_time
    seconds = self.duration_control.value if self.duration_control is not None else 6.0
    cutoff = now - seconds
    keep = set()
    api = self.server.scene
    for i, trace in enumerate(history.traces):
      color = COLORS[i]
      points = np.array([p for t, p in trace if t >= cutoff], dtype=np.float32)
      if self.controls["traces"].value and len(points) > 1:
        key = f"trace_{i}"
        keep.add(key)
        self._set_handle(
          key,
          api.add_line_segments,
          points=np.stack((points[:-1], points[1:]), axis=1),
          colors=np.tile(color, (len(points) - 1, 2, 1)).astype(np.uint8),
          line_width=2.0,
        )
      support = self.supports[active[i]]
      if support.hand:
        continue
      landings = [p for t, p in history.landings[i] if t >= cutoff]
      if not landings:
        continue
      poses = np.array(landings)
      positions = poses[:, :3].astype(np.float32)
      if self.controls["landings"].value or self.controls["attitude"].value:
        key = f"footprint_{i}"
        keep.add(key)
        quats = poses[:, 3:].astype(np.float32)
        if not self.controls["attitude"].value:
          # Landing-only view keeps heading but lays the footprint level.
          w, x, y, z = quats.T
          yaw = np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
          quats = np.zeros_like(quats)
          quats[:, 0], quats[:, 3] = np.cos(yaw / 2), np.sin(yaw / 2)
        vertices, faces = _footprint_mesh()
        self._set_handle(
          key,
          lambda name, vertices=vertices, faces=faces, **kwargs: (
            api.add_batched_meshes_simple(
              name, vertices, faces, opacity=0.6, cast_shadow=False, **kwargs
            )
          ),
          batched_positions=positions,
          batched_wxyzs=quats,
          batched_scales=np.tile(
            (*support.sole_size, 0.002), (len(positions), 1)
          ).astype(np.float32),
          batched_colors=np.tile(color, (len(positions), 1)).astype(np.uint8),
        )
    for key in set(self.handles) - keep:
      self.handles.pop(key).remove()

  def _clear_geometry(self):
    for handle in self.handles.values():
      handle.remove()
    self.handles.clear()

  def close(self):
    self.closed = True
    self.reset()
    self.server._websock_server.queue_message(
      _messages.RunJavascriptMessage(source="window.__mjlabGaitCleanup?.();")
    )
