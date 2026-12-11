"""Browser keyboard input and shared mjswan-style sim2sim controls."""

from __future__ import annotations

import html
import json
import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import cast

from viser import _messages

from mjlab.viewer.viser.skybox import SkyboxControls

KEYS = frozenset(("KeyW", "KeyS", "KeyA", "KeyD", "KeyQ", "KeyE"))
BRIDGE_LABEL = "sim2sim keyboard transport"
UI_ACTIONS = frozenset(
  (
    "pause",
    "step",
    "reset",
    "slower",
    "normal",
    "faster",
    "damping",
    "restart",
    "zero",
    "velocity",
    "hints",
    "safety_watch",
    "fsm_watch",
  )
)


def browser_script() -> str:
  path = Path(__file__)
  assets = {
    "html": path.with_suffix(".html").read_text(),
    "css": path.with_suffix(".css").read_text(),
  }
  return (
    path.with_suffix(".js")
    .read_text()
    .replace("__SIM2SIM_ASSETS__", json.dumps(assets))
  )


@dataclass
class KeyboardState:
  held: set[str] = field(default_factory=set)
  speed: list[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
  owner: int | None = None
  received: float = -math.inf
  active: bool = False

  def clear(self) -> None:
    self.held.clear()
    self.speed[:] = [0.0, 0.0, 0.0]
    self.owner = None
    self.active = False

  def accept(
    self, keys: list[str], client: int, now: float, stop: bool = False
  ) -> bool:
    if self.owner not in (None, client) and now - self.received <= 0.5:
      return False
    if stop:
      self.clear()
      return True
    if keys:
      self.owner = client
      self.active = True
    self.held = set(keys)
    self.received = now
    return True

  def step(self, limits, dt: float, now: float, blocked: bool = False):
    if blocked or (self.active and now - self.received > 0.5):
      self.clear()
      return (0.0, 0.0, 0.0)
    if not self.active:
      return None
    for i, (plus, minus) in enumerate(
      (("KeyW", "KeyS"), ("KeyA", "KeyD"), ("KeyQ", "KeyE"))
    ):
      lo, hi = limits[i]
      sign = int(plus in self.held) - int(minus in self.held)
      target = 0.75 * (hi if sign > 0 else lo if sign < 0 else 0.0)
      rate = 0.75 * max(abs(lo), abs(hi)) / 0.8
      delta = target - self.speed[i]
      self.speed[i] += max(-rate * dt, min(rate * dt, delta))
      self.speed[i] = max(lo, min(hi, self.speed[i]))
    value = tuple(self.speed)
    if not self.held and not any(self.speed):
      self.clear()
    return value


class Sim2SimControls:
  def __init__(self, viewer, safety):
    from mjlab.sim2sim.controllers import env_cfg_for
    from mjlab.tasks.velocity.mdp import UniformVelocityCommandCfg

    self.viewer = viewer
    self.safety = safety
    self.env = viewer.env.unwrapped
    self.twist = self.env.command_manager.get_term("twist")
    self.posture = self.env.command_manager.get_term("posture")
    self.state = KeyboardState()
    self.generation = 0
    model = self.env.sim.mj_model
    robot_bodies = set(self.env.scene["robot"].indexing.body_ids.cpu().tolist())
    self.ground_ids = [
      i
      for i in range(model.ngeom)
      if int(model.geom_bodyid[i]) not in robot_bodies
      and model.body_weldid[model.geom_bodyid[i]] == 0
      and (model.geom_contype[i] or model.geom_conaffinity[i])
    ]
    self.ground_pair_ids = [
      i
      for i in range(model.npair)
      if model.pair_geom1[i] in self.ground_ids
      or model.pair_geom2[i] in self.ground_ids
    ]
    self.ground_friction = (
      float(self.env.sim.model.geom_friction[0, self.ground_ids[0], 0])
      if self.ground_ids
      else 0.0
    )
    self.set_ground_friction(0.8)
    self.profile = safety.policy._specs["biped"].profile
    self.has_orchestrator = hasattr(safety.policy, "fsm_snapshot")
    self.show_fsm = None
    self._fsm_sidebar_html = None
    self._last_fsm_html = ""
    self.limits = {}
    version = safety.policy._specs["biped"].profile
    for mode in ("biped", "crawl"):
      ranges = cast(
        UniformVelocityCommandCfg,
        env_cfg_for(mode, version=version).commands["twist"],
      ).ranges
      self.limits[mode] = [ranges.lin_vel_x, ranges.lin_vel_y, ranges.ang_vel_z]

  def mode(self):
    policy = self.safety.policy
    if hasattr(policy, "active_mode"):
      return policy.active_mode
    if hasattr(policy, "_machine"):
      return policy._machine.active_controller
    return (
      f"transition_{policy.direction}"
      if policy.direction
      else ("crawl" if policy.posture_state < 0.5 else "biped")
    )

  def blocked(self):
    policy = self.safety.policy
    pending = getattr(policy, "_pending_request", None)
    mode = self.mode()
    return (
      self.safety.monitor.latched
      or getattr(getattr(self, "viewer", None), "_is_paused", False)
      or mode.startswith("transition_")
      or mode in ("recovery", "getup")
      or pending is not None
    )

  def create_gui(self, server):
    server.gui.configure_theme(control_layout="floating", control_width="large")
    with server.gui.add_folder("显示面板", expand_by_default=True):
      self.show_hints = server.gui.add_checkbox("显示左上角提示", initial_value=False)
      self.show_safety = server.gui.add_checkbox(
        "左上角监看安全读数与阈值", initial_value=False
      )
      if self.has_orchestrator:
        self.show_fsm = server.gui.add_checkbox(
          "左上角悬浮窗显示状态机", initial_value=True
        )
    if self.has_orchestrator:
      self._create_v038_orchestrator_gui(server)
    self.skybox = SkyboxControls(
      server,
      ground_planes={
        handle.name: (float(origin[0]), float(origin[1]), float(origin[2]))
        for handle, origin, rotation, step in self.viewer._scene._ground_planes
        if (step > 0).all() and abs(rotation[2, 2]) > 0.999
      },
    )
    with server.gui.add_folder("地面", expand_by_default=True):
      friction = server.gui.add_slider(
        "地面摩擦系数 μ",
        min=0.0,
        max=max(2.0, self.ground_friction),
        step=0.01,
        initial_value=self.ground_friction,
        disabled=not self.ground_ids,
      )
      server.gui.add_html(
        '<details class="pikachu-help"><summary>摩擦说明</summary><p>'
        "越小越滑，越大越抓地；调整切向摩擦，重置场景后保留。μ=0 为无切向摩擦。</p></details>"
      )

      @friction.on_update
      def _(event):
        self.viewer.request_action(
          "CUSTOM", {"type": "ground_friction", "value": float(event.target.value)}
        )

    with server.gui.add_folder("键盘与速度", expand_by_default=False):
      server.gui.add_html(
        '<div style="font-size:12px;line-height:1.7;overflow-wrap:anywhere">'
        "<b>W / S</b> 前后　<b>A / D</b> 横移<br>"
        "<b>Q / E</b> 转向　<b>F</b> 双足 / 四足<br>"
        '<span style="opacity:.65">按住移动，松键回零；输入框内不响应。</span></div>'
      )
      enabled = server.gui.add_checkbox("滑条控制", initial_value=False)
      sliders = []
      bounds = self.limits["biped"]
      for i, label in enumerate(("前后 vx", "横移 vy", "转向 wz")):
        lo = min(bounds[i][0], self.limits["crawl"][i][0])
        hi = max(bounds[i][1], self.limits["crawl"][i][1])
        sliders.append(
          server.gui.add_slider(label, min=lo, max=hi, step=0.01, initial_value=0.0)
        )
      zero = server.gui.add_button("速度归零")

      @zero.on_click
      def _(_event):
        self.viewer.request_action(
          "CUSTOM",
          {
            "type": "sim2sim_keys",
            "stop": True,
            "keys": [],
            "client": _event.client_id,
            "received": time.monotonic(),
          },
        )

    self.twist._joystick_enabled = enabled
    self.twist._joystick_sliders = sliders
    self.twist._joystick_get_env_idx = lambda: self.viewer._scene.env_idx
    with server.gui.add_folder("键盘传输", expand_by_default=True):
      server.gui.add_html('<span id="pikachu-keyboard-transport"></span>')
      self.readout = server.gui.add_html("")
      bridge = server.gui.add_text(BRIDGE_LABEL, initial_value="")

      @bridge.on_update
      def _event(event):
        try:
          if len(bridge.value) > 1024:
            return
          packet = json.loads(bridge.value)
          if not isinstance(packet, dict):
            return
          if packet.get("action") in UI_ACTIONS:
            self.viewer.request_action(
              "CUSTOM",
              {
                "type": "sim2sim_ui",
                "action": packet["action"],
                "values": packet.get("values"),
                "received": time.monotonic(),
              },
            )
            return
          keys = packet.get("keys", [])
          if (
            not isinstance(keys, list)
            or len(keys) > 6
            or any(k not in KEYS for k in keys)
          ):
            return
          payload = {
            "type": "sim2sim_keys",
            "keys": keys,
            "stop": bool(packet.get("stop")),
            "posture": packet.get("posture"),
            "client": event.client_id,
            "received": time.monotonic(),
          }
          self.viewer.request_action("CUSTOM", payload)
        except (ValueError, TypeError, AttributeError):
          return

    script = browser_script()

    @server.on_client_connect
    def _install(client):
      client._websock_connection.queue_message(
        _messages.RunJavascriptMessage(source=script)
      )

    @server.on_client_disconnect
    def _disconnect(client):
      self.viewer.request_action(
        "CUSTOM", {"type": "sim2sim_disconnect", "client": client.client_id}
      )

    self.publish()

  def set_ground_friction(self, value):
    if (
      type(value) not in (int, float)
      or not math.isfinite(value)
      or not 0 <= value <= max(2.0, self.ground_friction)
      or not self.ground_ids
    ):
      return
    sim = self.env.sim
    fields = ("geom_friction",)
    if self.ground_pair_ids:
      fields += ("pair_friction",)
    missing = tuple(f for f in fields if f not in sim.expanded_fields)
    sim.expand_model_fields(missing)
    sim.model.geom_friction[:, self.ground_ids, 0] = value
    sim.mj_model.geom_friction[self.ground_ids, 0] = value
    # Ground wins MuJoCo's contact mixing, including when μ is below the feet.
    priority = int(sim.mj_model.geom_priority.max())
    other_ids = [i for i in range(sim.mj_model.ngeom) if i not in self.ground_ids]
    if other_ids:
      priority = int(sim.model.geom_priority[other_ids].max()) + 1
    sim.model.geom_priority[self.ground_ids] = priority
    sim.mj_model.geom_priority[self.ground_ids] = priority
    if self.ground_pair_ids:
      sim.model.pair_friction[:, self.ground_pair_ids, :2] = value
      sim.mj_model.pair_friction[self.ground_pair_ids, :2] = value
    self.ground_friction = float(value)

  def write(self, values):
    self.twist._joystick_enabled.value = True
    for slider, value in zip(self.twist._joystick_sliders, values, strict=True):
      if slider.value != value:
        slider.value = value
    self.twist.vel_command_b[self.viewer._scene.env_idx] = (
      self.twist.vel_command_b.new_tensor(values)
    )

  def reset(self):
    self.state.clear()
    self.write((0.0, 0.0, 0.0))
    self.generation += 1

  def request_posture(self, target):
    cancelling_brake = (
      target == "biped"
      and getattr(self.safety.policy, "_pending_request", None) == "quad"
      and not self.safety.monitor.latched
      and not self.viewer._is_paused
    )
    if self.blocked() and not cancelling_brake:
      return
    if target == "toggle":
      target = "biped" if self.mode() in ("crawl", "motion_crawl") else "quad"
    if target not in ("biped", "quad"):
      return
    self.reset()
    self.posture.request(target)

  def _create_v038_orchestrator_gui(self, server):
    from mjlab.sim2sim.v038_orchestrator import BIPED_SKILLS, CRAWL_SKILLS

    orch = self.safety.policy
    with server.gui.add_folder("状态机 · FSM 可视化", expand_by_default=True):
      self._fsm_sidebar_html = server.gui.add_html("")

    with server.gui.add_folder("智能交互 · 表演与自救", expand_by_default=True):
      auto_idle = server.gui.add_checkbox(
        "闲置自动表演 (3s→动作→5s冷却)",
        initial_value=orch.config.auto_idle_enabled,
      )

      @auto_idle.on_update
      def _(event):
        self.viewer.request_action(
          "CUSTOM",
          {
            "type": "sim2sim_v038",
            "cmd": "auto_idle",
            "enabled": bool(event.target.value),
          },
        )

      auto_rec = server.gui.add_checkbox(
        "急停后自动倒地自救 (Recovery→Getup)",
        initial_value=orch.config.auto_recovery_enabled,
      )

      @auto_rec.on_update
      def _(event):
        self.viewer.request_action(
          "CUSTOM",
          {
            "type": "sim2sim_v038",
            "cmd": "auto_recovery",
            "enabled": bool(event.target.value),
          },
        )

      startup_biped_btn = server.gui.add_button(
        "开机到双足 (Getup → Up)", color="green"
      )

      @startup_biped_btn.on_click
      def _(_event):
        self.viewer.request_action(
          "CUSTOM", {"type": "sim2sim_v038", "cmd": "startup_biped"}
        )

      startup_crawl_btn = server.gui.add_button(
        "开机到四足 (Getup → Crawl)", color="blue"
      )

      @startup_crawl_btn.on_click
      def _(_event):
        self.viewer.request_action(
          "CUSTOM", {"type": "sim2sim_v038", "cmd": "startup_crawl"}
        )

      shutdown_btn = server.gui.add_button("关机 (Getdown 缓慢趴下)", color="red")

      @shutdown_btn.on_click
      def _(_event):
        self.viewer.request_action(
          "CUSTOM", {"type": "sim2sim_v038", "cmd": "shutdown"}
        )

      server.gui.add_html(
        '<hr style="border:none;border-top:1px solid rgba(134,142,150,0.35);margin:4px 0"/>'
      )

      rec_btn = server.gui.add_button("手动 Recovery (倒地→趴卧)", color="orange")

      @rec_btn.on_click
      def _(_event):
        self.viewer.request_action(
          "CUSTOM", {"type": "sim2sim_v038", "cmd": "recovery"}
        )

      getup_btn = server.gui.add_button("手动 Getup (趴卧→四足)", color="yellow")

      @getup_btn.on_click
      def _(_event):
        self.viewer.request_action("CUSTOM", {"type": "sim2sim_v038", "cmd": "getup"})

      with server.gui.add_folder("双足蒸馏动作 (仅双足态可用)", expand_by_default=True):
        biped_opts = [f"{s.index + 1}:{s.label_zh}" for s in BIPED_SKILLS]
        biped_grp = server.gui.add_button_group("", options=biped_opts[:3])
        biped_grp2 = server.gui.add_button_group("", options=biped_opts[3:])

        @biped_grp.on_click
        def _(event):
          idx = int(str(event.target.value).split(":", 1)[0]) - 1
          self.viewer.request_action(
            "CUSTOM",
            {"type": "sim2sim_v038", "cmd": "motion", "group": "biped", "index": idx},
          )

        @biped_grp2.on_click
        def _(event):
          idx = int(str(event.target.value).split(":", 1)[0]) - 1
          self.viewer.request_action(
            "CUSTOM",
            {"type": "sim2sim_v038", "cmd": "motion", "group": "biped", "index": idx},
          )

      with server.gui.add_folder("四足蒸馏动作 (仅四足态可用)", expand_by_default=True):
        crawl_row1 = [
          f"{s.index + 1}:{s.label_zh}" for s in CRAWL_SKILLS[:3] if not s.disabled
        ]
        crawl_row2 = [
          f"{s.index + 1}:{s.label_zh}" for s in CRAWL_SKILLS[3:] if not s.disabled
        ]
        crawl_disabled = [s for s in CRAWL_SKILLS if s.disabled]

        if crawl_row1:
          crawl_grp = server.gui.add_button_group("", options=crawl_row1)

          @crawl_grp.on_click
          def _(event):
            idx = int(str(event.target.value).split(":", 1)[0]) - 1
            self.viewer.request_action(
              "CUSTOM",
              {"type": "sim2sim_v038", "cmd": "motion", "group": "crawl", "index": idx},
            )

        if crawl_row2:
          crawl_grp2 = server.gui.add_button_group("", options=crawl_row2)

          @crawl_grp2.on_click
          def _(event):
            idx = int(str(event.target.value).split(":", 1)[0]) - 1
            self.viewer.request_action(
              "CUSTOM",
              {"type": "sim2sim_v038", "cmd": "motion", "group": "crawl", "index": idx},
            )

        for s in crawl_disabled:
          server.gui.add_button(
            f"{s.index + 1}:{s.label_zh} (已屏蔽)",
            disabled=True,
            hint="该动作变形较严重，已暂时屏蔽",
          )

  def handle(self, payload):
    if payload["type"] == "sim2sim_v038":
      self._handle_v038(payload)
      return
    if payload["type"] == "sim2sim_ui":
      self.handle_ui(payload)
      return
    if payload["type"] == "sim2sim_disconnect":
      if self.state.owner == payload["client"]:
        self.reset()
      return
    if payload["type"] == "sim2sim_posture":
      self.request_posture(payload["posture"])
      return
    if time.monotonic() - payload["received"] > 0.5:
      return
    if self.blocked():
      self.reset()
      return
    accepted = self.state.accept(
      payload["keys"],
      payload["client"],
      payload["received"],
      payload.get("stop", False),
    )
    if accepted and payload.get("stop"):
      self.reset()
    if accepted and payload.get("posture"):
      self.request_posture(payload["posture"])

  def _handle_v038(self, payload):
    if not self.has_orchestrator:
      return
    orch = self.safety.policy
    cmd = payload.get("cmd")
    if cmd == "auto_idle":
      orch.set_auto_idle(bool(payload.get("enabled")))
    elif cmd == "auto_recovery":
      orch.set_auto_recovery(bool(payload.get("enabled")))
    elif cmd == "startup_crawl":
      self.reset()
      orch.request_startup(target="crawl", source="手动")
    elif cmd in ("startup", "startup_biped"):
      self.reset()
      orch.request_startup(target="biped", source="手动")
    elif cmd == "shutdown":
      self.reset()
      orch.request_shutdown(source="手动")
    elif cmd == "recovery":
      self.reset()
      orch.request_recovery(chain_getup=False, source="手动")
    elif cmd == "getup":
      self.reset()
      orch.request_getup(source="手动")
    elif cmd == "motion":
      group = str(payload.get("group", ""))
      index = int(payload.get("index", 0))
      if group in ("biped", "crawl"):
        self.reset()
        orch.request_motion(group, index, source="手动")

  def handle_ui(self, payload):
    if time.monotonic() - payload["received"] > 0.5:
      return
    action = payload["action"]
    if action == "hints" and type(payload.get("values")) is bool:
      self.show_hints.value = payload["values"]
    elif action == "safety_watch" and type(payload.get("values")) is bool:
      self.show_safety.value = payload["values"]
    elif (
      action == "fsm_watch"
      and type(payload.get("values")) is bool
      and self.show_fsm is not None
    ):
      self.show_fsm.value = payload["values"]
    elif action == "damping":
      self.reset()
      self.safety._manual_stop = True
    elif action == "restart":
      self.reset()
      self.viewer.request_action("CUSTOM", {"type": "safety_restart"})
    elif action in ("pause", "reset", "step"):
      self.reset()
      method = {
        "pause": "request_toggle_pause",
        "reset": "request_reset",
        "step": "request_single_step",
      }[action]
      getattr(self.viewer, method)()
    elif action in ("slower", "normal", "faster"):
      method = {
        "slower": "request_speed_down",
        "normal": "request_reset_speed",
        "faster": "request_speed_up",
      }[action]
      getattr(self.viewer, method)()
    elif action == "zero":
      self.reset()
    elif action == "velocity" and not self.blocked():
      values = payload.get("values")
      if (
        not isinstance(values, list)
        or len(values) != 3
        or any(type(v) not in (int, float) or not math.isfinite(v) for v in values)
      ):
        return
      limits = self.limits[
        "crawl" if self.mode() in ("crawl", "motion_crawl") else "biped"
      ]
      self.state.clear()
      self.generation += 1
      self.write(
        tuple(max(lo, min(hi, v)) for v, (lo, hi) in zip(values, limits, strict=True))
      )

  def step(self):
    mode = self.mode()
    values = self.state.step(
      self.limits["crawl" if mode in ("crawl", "motion_crawl") else "biped"],
      self.env.step_dt,
      time.monotonic(),
      self.blocked(),
    )
    if values is not None:
      self.write(values)

  def publish(self):
    values = self.twist.vel_command_b[self.viewer._scene.env_idx].tolist()
    mode = self.mode()
    label = (
      "倒地恢复"
      if mode == "recovery"
      else "趴卧起身"
      if mode == "getup"
      else "双足表演"
      if mode == "motion_biped"
      else "四足表演"
      if mode == "motion_crawl"
      else "切换中"
      if mode.startswith("transition_")
      else "四足"
      if mode == "crawl"
      else "双足"
    )
    if self.safety.monitor.latched:
      label = "阻尼锁存"
    elif getattr(self.safety.policy, "_pending_request", None) == "quad":
      label = "准备趴下 · 正在刹停"
    status = self.viewer.get_status()
    limits = self.limits["crawl" if mode in ("crawl", "motion_crawl") else "biped"]
    fsm_html = ""
    fsm_snap = None
    if self.has_orchestrator:
      from mjlab.sim2sim.v038_orchestrator import render_fsm_svg

      fsm_snap = self.safety.policy.fsm_snapshot()
      fsm_html = render_fsm_svg(fsm_snap)
      if self._fsm_sidebar_html is not None and fsm_html != self._last_fsm_html:
        self._fsm_sidebar_html.content = fsm_html
        self._last_fsm_html = fsm_html
    models = {
      name: str(spec.onnx_path) for name, spec in self.safety.policy._specs.items()
    }
    if hasattr(self.safety.policy, "extended_models"):
      models.update(self.safety.policy.extended_models)
    snapshot = {
      "profile": self.profile,
      "label": label,
      "paused": status.paused,
      "speed": status.speed_label,
      "steps": status.step_count,
      "fps": round(status.smoothed_fps),
      "limits": limits,
      "latched": self.safety.monitor.latched,
      "safety_enabled": self.safety.enabled,
      "hints": self.show_hints.value,
      "watch_safety": self.show_safety.value,
      "watch_fsm": bool(self.show_fsm.value) if self.show_fsm is not None else False,
      "fsm_html": fsm_html,
      "fsm": fsm_snap,
      "safety": self.safety.monitor_snapshot(),
      "reason": self.safety.monitor.reason,
      "error": status.last_error.strip().splitlines()[-1]
      if status.last_error
      else None,
      "models": models,
    }
    self.readout.content = (
      f'<div id="pikachu-keyboard-status" data-blocked="{int(self.blocked())}" data-generation="{self.generation}" '
      f'data-stamp="{time.monotonic():.6f}" data-state="{html.escape(json.dumps(snapshot), quote=True)}" '
      f'data-mode="{html.escape(mode)}" data-vx="{values[0]:.3f}" data-vy="{values[1]:.3f}" data-wz="{values[2]:.3f}" '
      'style="font-size:12px;line-height:1.7;font-variant-numeric:tabular-nums">'
      f"<b>{label}</b> · 目标速度<br>vx {values[0]:+.2f} · vy {values[1]:+.2f} m/s<br>"
      f"wz {values[2]:+.2f} rad/s</div>"
    )
