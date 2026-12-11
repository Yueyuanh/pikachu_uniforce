"""mjlab play viewer based on Viser with simulation controls.

Adapted from an MJX visualizer by Chung Min Kim: https://github.com/chungmin99/
"""

from __future__ import annotations

import math
import random
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from enum import Enum, auto
from pathlib import Path
from threading import Event, Lock
from typing import Any, Optional

import torch
import viser
from typing_extensions import override

from mjlab.sensor.raycast_sensor import RayCastSensor
from mjlab.sim.sim import Simulation
from mjlab.utils.lab_api.math import link_xy_vector_to_world_horizontal
from mjlab.viewer.base import (
  BaseViewer,
  EnvProtocol,
  PolicyProtocol,
  VerbosityLevel,
  ViewerAction,
)
from mjlab.viewer.viser.foot_overlays import ViserFootOverlays
from mjlab.viewer.viser.gait_overlay import ViserGaitOverlay
from mjlab.viewer.viser.overlays import (
  ViserCameraOverlays,
  ViserCoMOverlays,
  ViserContactOverlays,
  ViserDebugOverlays,
  ViserTermOverlays,
)
from mjlab.viewer.viser.recording import ControlStepRecording, RecordingOptions
from mjlab.viewer.viser.scene import MjlabViserScene
from mjlab.viewer.viser.sim2sim_controls import Sim2SimControls


@dataclass
class CheckpointManager:
  """Holds checkpoint discovery and loading callbacks for the viewer."""

  current_name: str
  fetch_available: Callable[[], list[tuple[str, str]]]
  load_checkpoint: Callable[[str], PolicyProtocol]
  run_name: str | None = None
  run_url: str | None = None
  run_status: str | None = None


@dataclass(frozen=True)
class PushLevel:
  """Human-interaction force preset exposed by the Viser push UI."""

  name: str
  behavior: str
  force_range_n: tuple[float, float]

  @property
  def default_force_n(self) -> float:
    return sum(self.force_range_n) / 2.0


@dataclass
class PushControls:
  """GUI handles for the consolidated controlled-push panel."""

  level: Any
  level_info: Any
  link: Any
  direction: Any
  force: Any
  yaw_torque: Any
  custom_duration: Any
  status: Any
  duration_s: float = 0.1
  use_custom_duration: bool = False
  direction_name: str = "+X"


@dataclass(frozen=True)
class ActivePush:
  """A rectangular world-frame wrench pulse quantized to control steps."""

  level: str
  env_id: int
  body_id: int
  body_name: str
  force_w: tuple[float, float, float]
  torque_w: tuple[float, float, float]
  duration_s: float
  total_steps: int


@dataclass
class ProjectileControls:
  """GUI handles for random aerial projectile disturbances."""

  enabled: Any
  speed: Any
  interval_min: Any
  interval_max: Any
  seed: Any
  status: Any


@dataclass(frozen=True)
class ActiveProjectile:
  """One physical sphere launched toward a robot collision body."""

  env_id: int
  body_name: str
  spawn_w: tuple[float, float, float]
  impact_w: tuple[float, float, float]
  speed_m_s: float
  expires_at_step: int


PUSH_LEVELS = (
  PushLevel("L1", "轻触、轻拍", (2.0, 5.0)),
  PushLevel("L2", "轻推、触碰肩膀", (5.0, 15.0)),
  PushLevel("L3", "明显推搡、拉扯", (15.0, 30.0)),
  PushLevel("L4", "较强推挤、突然碰撞", (30.0, 50.0)),
)
PUSH_LEVELS_BY_NAME = {level.name: level for level in PUSH_LEVELS}


def link_wrench_from_direction(
  direction: str, force_n: float, yaw_torque_nm: float
) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
  """Map the UI's single direction to the robot link-frame wrench.

  The displayed X/Y convention follows the Viser scene axes, which are swapped
  relative to the link-frame vector consumed by the simulator.
  """
  force_by_direction = {
    "+X": (0.0, force_n, 0.0),
    "-X": (0.0, -force_n, 0.0),
    "+Y": (force_n, 0.0, 0.0),
    "-Y": (-force_n, 0.0, 0.0),
  }
  torque_by_direction = {
    "+wZ": (0.0, 0.0, yaw_torque_nm),
    "-wZ": (0.0, 0.0, -yaw_torque_nm),
  }
  return force_by_direction.get(direction, (0.0, 0.0, 0.0)), torque_by_direction.get(
    direction, (0.0, 0.0, 0.0)
  )


def selected_env_link_wrench(
  force_link: tuple[float, float, float],
  torque_w: tuple[float, float, float],
  body_quat_w: torch.Tensor,
  env_id: int,
) -> tuple[torch.Tensor, torch.Tensor]:
  """Build one ``(1, 1, 3)`` wrench for a selected environment.

  ``body_quat_w`` may contain any number of environments. Keeping the selected
  environment dimension explicit prevents the old multi-env ``view(1,1,3)``
  failure and avoids perturbing hidden environments.
  """
  force = body_quat_w.new_tensor(force_link).view(1, 3)
  quat = body_quat_w[env_id : env_id + 1]
  force = link_xy_vector_to_world_horizontal(force, quat).view(1, 1, 3)
  torque = body_quat_w.new_tensor(torque_w).view(1, 1, 3)
  return force, torque


def sample_aerial_projectile_direction(
  rng: random.Random,
  elevation_deg: tuple[float, float] = (10.0, 65.0),
) -> tuple[float, float, float]:
  """Sample a unit direction from an aerial point toward the robot."""
  azimuth = rng.uniform(0.0, 2.0 * math.pi)
  elevation = math.radians(rng.uniform(*elevation_deg))
  horizontal = math.cos(elevation)
  return (
    horizontal * math.cos(azimuth),
    horizontal * math.sin(azimuth),
    -math.sin(elevation),
  )


def ballistic_velocity(
  spawn_w: tuple[float, float, float],
  target_w: tuple[float, float, float],
  speed_m_s: float,
  gravity_z: float = -9.81,
) -> tuple[tuple[float, float, float], float]:
  """Return the low-arc launch velocity and flight time for a fixed speed."""
  displacement = tuple(
    target - spawn for spawn, target in zip(spawn_w, target_w, strict=True)
  )
  gravity = (0.0, 0.0, gravity_z)
  distance_sq = sum(value * value for value in displacement)
  gravity_sq = gravity_z * gravity_z
  d_dot_g = displacement[2] * gravity_z
  b = -(speed_m_s * speed_m_s + d_dot_g)
  discriminant = b * b - gravity_sq * distance_sq
  if discriminant < 0.0:
    distance = math.sqrt(distance_sq)
    flight_time = distance / max(speed_m_s, 1e-6)
    velocity = (
      displacement[0] / max(flight_time, 1e-6),
      displacement[1] / max(flight_time, 1e-6),
      displacement[2] / max(flight_time, 1e-6),
    )
    return velocity, flight_time
  time_sq = (-b - math.sqrt(discriminant)) / (0.5 * gravity_sq)
  flight_time = math.sqrt(max(time_sq, 1e-9))
  velocity = (
    displacement[0] / flight_time - 0.5 * gravity[0] * flight_time,
    displacement[1] / flight_time - 0.5 * gravity[1] * flight_time,
    displacement[2] / flight_time - 0.5 * gravity[2] * flight_time,
  )
  return velocity, flight_time


def format_time_ago(seconds: int) -> str:
  """Format a duration in seconds as a human-readable time-ago string."""
  for div, unit in ((86400, "d"), (3600, "h"), (60, "m")):
    if seconds >= div:
      return f"{seconds // div}{unit} ago"
  return f"{seconds}s ago"


class UpdateReason(Enum):
  ACTION = auto()
  ENV_SWITCH = auto()
  SCENE_REQUEST = auto()


class ViserPlayViewer(BaseViewer):
  """Interactive Viser-based viewer with playback controls."""

  def __init__(
    self,
    env: EnvProtocol,
    policy: PolicyProtocol,
    frame_rate: float = 60.0,
    verbosity: VerbosityLevel = VerbosityLevel.SILENT,
    viser_server: viser.ViserServer | None = None,
    checkpoint_manager: CheckpointManager | None = None,
    metrics_output_dir: Path | None = None,
    metrics_source_name: Callable[[], str] | None = None,
    com_visualizer: bool = False,
    freeze_joints_default: bool = False,
  ) -> None:
    super().__init__(env, policy, frame_rate, verbosity)
    self._ckpt_mgr = checkpoint_manager
    self._metrics_output_dir = metrics_output_dir
    self._metrics_source_name = metrics_source_name
    self._recording: ControlStepRecording | None = None
    self._recording_cancel = Event()
    self._recording_previous_paused = False
    self._recording_last_progress = 0.0
    self._com_visualizer = com_visualizer
    # "Freeze Joints" 复选框的初始状态。dummy agent（zero/frozen/random）下默认
    # 开启=直接把全关节锁死到 default，便于 R4 的静稳定测试；trained 下默认关闭
    # 以免锁死训练好的策略动作。
    self._freeze_joints_default = freeze_joints_default
    self._term_overlays: ViserTermOverlays | None = None
    self._camera_overlays: ViserCameraOverlays | None = None
    self._debug_overlays: ViserDebugOverlays | None = None
    self._contact_overlays: ViserContactOverlays | None = None
    self._com_overlays: ViserCoMOverlays | None = None
    self._foot_overlays: ViserFootOverlays | None = None
    self._gait_overlay: ViserGaitOverlay | None = None
    self._sim_lock = Lock()
    self._camera_update_last_ms: float = 0.0
    self._debug_queue_last_ms: float = 0.0
    self._scene_submit_enqueue_last_ms: float = 0.0
    self._scene_update_last_ms: float = 0.0
    self._timing_last_log_time: float = 0.0
    self._external_server = viser_server is not None
    self._server = viser_server or viser.ViserServer(label="mjlab")

    # Human-interaction push UI state. A click creates a finite rectangular
    # world-frame wrench pulse; the latest click replaces any active pulse.
    self._push_controls: PushControls | None = None
    self._active_push: ActivePush | None = None
    self._active_push_steps_left = 0
    self._last_push_force_w: torch.Tensor | None = None
    self._last_push_torque_w: torch.Tensor | None = None
    self._projectile_controls: ProjectileControls | None = None
    self._projectile_rng = random.Random(42)
    self._projectile_interval_steps_left = 0
    self._active_projectile: ActiveProjectile | None = None
    self._written_wrench_targets: set[tuple[int, int]] = set()
    # Freeze-joints GUI state: weld all actuated joints to the default posture
    # (absolute rigidity, only the free-floating base moves). Used to separate
    # "soft PD yielding under gravity" from "default posture not statically stable".
    self._freeze_checkbox = None
    self._freeze_joint_ids: torch.Tensor | None = None
    self._sim2sim_controls: Sim2SimControls | None = None

  @override
  def setup(self) -> None:
    """Setup the viewer resources."""
    sim = self.env.unwrapped.sim
    assert isinstance(sim, Simulation)

    self._threadpool = ThreadPoolExecutor(max_workers=1)
    self._counter = 0
    self._pending_update_reasons: set[UpdateReason] = set()

    # Create MjlabViserScene for all 3D visualization (with debug visualization enabled).
    self._scene = MjlabViserScene(
      server=self._server,
      mj_model=sim.mj_model,
      num_envs=self.env.num_envs,
      sim_model=sim.model,
      expanded_fields=sim.expanded_fields,
    )

    self._scene.env_idx = self.cfg.env_idx
    self._scene.debug_visualization_enabled = (
      True  # Enable debug visualization by default
    )

    safety = getattr(self.env.unwrapped, "_sim2sim_safety", None)
    if safety is not None:
      self._sim2sim_controls = Sim2SimControls(self, safety)

    # Create tab group.
    tabs = self._server.gui.add_tab_group()

    # Main tab with simulation controls and display settings.
    with tabs.add_tab("Controls", icon=viser.Icon.SETTINGS):
      with self._server.gui.add_folder("Info", expand_by_default=True):
        self._status_html = self._server.gui.add_html("")
      # Simulation controls.
      with self._server.gui.add_folder("Simulation"):
        # Play/Pause button.
        self._pause_button = self._server.gui.add_button(
          "Play" if self._is_paused else "Pause",
          icon=viser.Icon.PLAYER_PLAY if self._is_paused else viser.Icon.PLAYER_PAUSE,
        )

        @self._pause_button.on_click
        def _(_) -> None:
          self.request_toggle_pause()

        # Single-step button.
        self._step_button = self._server.gui.add_button(
          "Step",
          icon=viser.Icon.PLAYER_TRACK_NEXT,
        )

        @self._step_button.on_click
        def _(_) -> None:
          self.request_single_step()

        # Reset button.
        reset_button = self._server.gui.add_button("Reset Environment")

        @reset_button.on_click
        def _(_) -> None:
          self.request_reset()

        # Speed controls.
        speed_buttons = self._server.gui.add_button_group(
          "Speed",
          options=["Slower", "1x", "Faster"],
        )

        @speed_buttons.on_click
        def _(event) -> None:
          if event.target.value == "Slower":
            self.request_speed_down()
          elif event.target.value == "1x":
            self.request_reset_speed()
          else:
            self.request_speed_up()

      # Let command terms create their own GUI controls.
      env = self.env.unwrapped
      if env.command_manager.active_terms:
        if safety is not None:
          for name in ("posture",):
            env.command_manager.get_term(name).create_gui(
              name,
              self._server,
              lambda: self._scene.env_idx,
              on_change=self._scene.request_update,
              request_action=self.request_action,
            )
          assert self._sim2sim_controls is not None
          self._sim2sim_controls.create_gui(self._server)
          safety.create_gui(self._server, self.request_action)
        with self._server.gui.add_folder("Commands", expand_by_default=safety is None):
          if safety is not None:
            for name in ("motion_down", "motion_up"):
              env.command_manager.get_term(name).create_gui(
                name,
                self._server,
                lambda: self._scene.env_idx,
                on_change=self._scene.request_update,
                request_action=self.request_action,
              )
          else:
            env.command_manager.create_gui(
              self._server,
              lambda: self._scene.env_idx,
              on_change=self._scene.request_update,
              request_action=self.request_action,
            )

      # Keep interaction tools immediately below Twist/command controls.
      # Freeze-joints welds actuated joints to their default posture, allowing
      # the same pulse UI to test rigid static stability.
      with self._server.gui.add_folder("Freeze Joints", expand_by_default=False):
        self._freeze_checkbox = self._server.gui.add_checkbox(
          "Freeze to default (absolute rigidity)",
          initial_value=self._freeze_joints_default,
        )

      self._create_push_gui()

      # Add standard visualization options from MjlabViserScene.
      def _debug_viz_extra() -> None:
        env.command_manager.create_debug_vis_gui(
          self._server, on_change=self._scene.request_update
        )
        self._create_sensor_debug_vis_gui()
        self._create_reward_debug_vis_gui()

      with self._server.gui.add_folder("Scene", expand_by_default=safety is None):
        self._scene.create_scene_gui(
          camera_distance=self.cfg.distance,
          camera_azimuth=self.cfg.azimuth,
          camera_elevation=-self.cfg.elevation,
          debug_viz_extra_gui=_debug_viz_extra,
        )

      self._camera_overlays = ViserCameraOverlays(self._server, self.env, sim.mj_model)
      if self._camera_overlays.has_cameras:
        with self._server.gui.add_folder("Camera Feeds"):
          self._camera_overlays.setup_controls()

    self._prev_env_idx = self._scene.env_idx

    self._com_overlays = ViserCoMOverlays(
      self._server, self.env, self._scene, enabled=self._com_visualizer
    )
    # 足底遥测的 3D 叠加层（taxel 热力图 / CoP+支撑多边形 / 力箭头 / 摩擦锥 /
    # 穿透）。任务没注册足底 metric 时 queue() 会静默跳过，控件留着也无害。
    self._foot_overlays = ViserFootOverlays(self._server, self.env, self._scene)
    self._gait_overlay = ViserGaitOverlay(self._server, self.env, self._scene)
    # Visualization tab (overlay controls: contacts, forces, inertia, etc.).
    with tabs.add_tab("Visualization", icon=viser.Icon.EYE):
      self._scene.create_overlay_gui()
      self._com_overlays.setup_gui()
      self._foot_overlays.setup_gui()
      self._gait_overlay.setup_gui()

    self._term_overlays = ViserTermOverlays(
      self._server,
      self.env,
      self._scene,
      self.frame_time,
      reward_bar_max_terms=self.cfg.reward_bar_max_terms,
      metrics_output_dir=self._metrics_output_dir,
      metrics_source_name=self._metrics_source_name,
    )
    self._term_overlays.setup_tabs(tabs)
    if (
      self._term_overlays.metrics_plotter is not None
      and self._term_overlays.metrics_plotter._recorder is not None
    ):
      self._term_overlays.metrics_plotter.configure_control_step_recording(
        lambda options: self._actions.append(
          (ViewerAction.CUSTOM, {"type": "metrics_record", "options": options})
        ),
        self._recording_cancel.set,
      )
    self._debug_overlays = ViserDebugOverlays(self.env, self._scene)
    self._contact_overlays = ViserContactOverlays(self._scene)

    # Groups tab (geom/site/joint/tendon/actuator visibility).
    with tabs.add_tab("Groups", icon=viser.Icon.LAYERS_INTERSECT):
      self._scene.create_groups_gui()

    # Checkpoints tab (optional, when checkpoint_manager is provided).
    if self._ckpt_mgr is not None:
      is_wandb = self._ckpt_mgr.run_url is not None
      with tabs.add_tab("Checkpoints", icon=viser.Icon.DATABASE):
        if is_wandb:
          url = self._ckpt_mgr.run_url
          self._server.gui.add_html(
            '<div style="font-size:0.85em;line-height:1.25;'
            'padding:0 1em 0.5em 1em;">'
            "<strong>Source:</strong> W&B<br/>"
            f"<strong>Run:</strong>"
            f" {self._ckpt_mgr.run_name}<br/>"
            f"<strong>Status:</strong>"
            f" {self._ckpt_mgr.run_status}<br/>"
            f'<a href="{url}" target="_blank"'
            f' style="color:#3b82f6;">'
            f"Open in W&B</a>"
            "</div>"
          )
        else:
          self._server.gui.add_html(
            '<div style="font-size:0.85em;line-height:1.25;'
            'padding:0 1em 0.5em 1em;">'
            "<strong>Source:</strong> Local"
            "</div>"
          )

        self._ckpt_dropdown = self._server.gui.add_dropdown(
          "Checkpoint",
          options=[self._ckpt_mgr.current_name],
          initial_value=self._ckpt_mgr.current_name,
        )
        self._ckpt_user_event = Event()
        self._ckpt_user_event.set()

        @self._ckpt_dropdown.on_update
        def _(_) -> None:
          if self._ckpt_user_event.is_set():
            self._actions.append((ViewerAction.FETCH_CHECKPOINT, "selected"))

        ckpt_buttons = self._server.gui.add_button_group(
          "",
          options=["Sync", "Use Latest"],
        )

        @ckpt_buttons.on_click
        def _(event) -> None:
          if event.target.value == "Sync":
            self._actions.append((ViewerAction.FETCH_CHECKPOINT, "refresh"))
          else:
            self._actions.append((ViewerAction.FETCH_CHECKPOINT, "latest"))

      # Populate the dropdown on startup.
      self._actions.append((ViewerAction.FETCH_CHECKPOINT, "refresh"))

  def _create_push_gui(self) -> None:
    """Create controlled-push and independent random-projectile controls."""
    env = self.env.unwrapped
    robot = env.scene["robot"]
    body_names = list(robot.body_names)
    if not body_names:
      return
    default_body = "base_link" if "base_link" in body_names else body_names[0]
    direction_names = ("+X", "-X", "+Y", "-Y", "+wZ", "-wZ")
    with self._server.gui.add_folder(
      "Disturbances",
      expand_by_default=getattr(self.env.unwrapped, "_sim2sim_safety", None) is None,
    ):
      self._server.gui.add_html(
        "<small>±X/±Y 按 Viser 画面轴显示（已转换到 link 的对应水平轴），"
        "投影后保持设定力值；±wZ 固定绕世界 Z 轴。</small>"
      )
      with self._server.gui.add_folder("Controlled push", expand_by_default=True):
        initial_level = PUSH_LEVELS[0]
        level = self._server.gui.add_dropdown(
          "Level",
          options=[item.name for item in PUSH_LEVELS],
          initial_value=initial_level.name,
        )
        level_info = self._server.gui.add_html("")
        link = self._server.gui.add_dropdown(
          "Link", options=body_names, initial_value=default_body
        )
        direction = self._server.gui.add_button_group(
          "Direction", options=direction_names
        )
        force = self._server.gui.add_slider(
          "Force magnitude (N)",
          min=PUSH_LEVELS[0].force_range_n[0],
          max=PUSH_LEVELS[-1].force_range_n[1],
          step=0.5,
          initial_value=initial_level.default_force_n,
        )
        yaw_torque = self._server.gui.add_slider(
          "Yaw torque magnitude (N·m)",
          min=0.0,
          max=0.25 * PUSH_LEVELS[-1].force_range_n[1],
          step=0.25,
          initial_value=0.25 * initial_level.default_force_n,
        )
        duration_buttons = self._server.gui.add_button_group(
          "Duration", options=["0.1 s", "0.2 s", "0.3 s", "Custom"]
        )
        custom_duration = self._server.gui.add_number(
          "Custom duration (s)",
          initial_value=0.1,
          min=0.02,
          max=10.0,
          step=0.02,
        )
        push_button = self._server.gui.add_button("PUSH", icon=viser.Icon.ARROW_RIGHT)
        status = self._server.gui.add_html("<small>Ready · default 0.1 s</small>")
        controls = PushControls(
          level=level,
          level_info=level_info,
          link=link,
          direction=direction,
          force=force,
          yaw_torque=yaw_torque,
          custom_duration=custom_duration,
          status=status,
        )
        self._push_controls = controls

        def _show_level(selected: PushLevel) -> None:
          lo, hi = selected.force_range_n
          controls.force.min = lo
          controls.force.max = hi
          controls.yaw_torque.max = 0.25 * hi
          controls.level_info.content = (
            f"<small>{selected.name} · {selected.behavior} · "
            f"允许 {lo:g}–{hi:g} N</small>"
          )

        _show_level(initial_level)

        @direction.on_click
        def _select_direction(event) -> None:
          controls.direction_name = str(event.target.value)

        @level.on_update
        def _select_level(_) -> None:
          selected = PUSH_LEVELS_BY_NAME[str(controls.level.value)]
          _show_level(selected)
          controls.force.value = selected.default_force_n
          controls.yaw_torque.value = 0.25 * selected.default_force_n

        @duration_buttons.on_click
        def _select_duration(event) -> None:
          text = str(event.target.value)
          controls.use_custom_duration = text == "Custom"
          controls.duration_s = (
            float(controls.custom_duration.value)
            if controls.use_custom_duration
            else float(text.removesuffix(" s"))
          )
          controls.status.content = (
            f"<small>Duration selected: {controls.duration_s:g} s</small>"
          )

        @push_button.on_click
        def _push(_) -> None:
          selected_level = PUSH_LEVELS_BY_NAME[str(controls.level.value)]
          lo, hi = selected_level.force_range_n
          force_n = min(max(float(controls.force.value), lo), hi)
          controls.force.value = force_n
          duration_s = max(
            0.02,
            float(controls.custom_duration.value)
            if controls.use_custom_duration
            else float(controls.duration_s),
          )
          force_w, torque_w = link_wrench_from_direction(
            controls.direction_name,
            force_n,
            float(controls.yaw_torque.value),
          )
          body_name = str(controls.link.value)
          body_id = robot.body_names.index(body_name)
          total_steps = max(1, round(duration_s / float(env.step_dt)))
          self._active_push = ActivePush(
            level=selected_level.name,
            env_id=int(self._scene.env_idx),
            body_id=body_id,
            body_name=body_name,
            force_w=force_w,
            torque_w=torque_w,
            duration_s=duration_s,
            total_steps=total_steps,
          )
          self._active_push_steps_left = total_steps
          controls.status.content = (
            f"<small><strong>Active {selected_level.name}</strong> · "
            f"env {self._scene.env_idx} · {body_name} · F={force_w} N · "
            f"τ={torque_w} N·m · {duration_s:g} s</small>"
          )
          self._scene.request_update()

      self._create_projectile_gui(body_names)

  def _create_projectile_gui(self, body_names: list[str]) -> None:
    """Create random aerial projectile controls inside Disturbances."""
    try:
      self.env.unwrapped.scene["viewer_projectile"]
    except KeyError:
      return
    with self._server.gui.add_folder(
      "Random aerial projectiles", expand_by_default=False
    ):
      self._server.gui.add_html(
        "<small>独立于 Controlled push。真实球形刚体从随机空中方位射向"
        "随机可碰撞 link；飞行、接触、反弹均由 MuJoCo 求解。</small>"
      )
      enabled = self._server.gui.add_checkbox("Enabled", initial_value=False)
      speed = self._server.gui.add_slider(
        "Initial speed (m/s)", min=3.0, max=30.0, step=0.5, initial_value=8.0
      )
      interval_min = self._server.gui.add_number(
        "Minimum interval (s)",
        initial_value=1.0,
        min=0.1,
        max=30.0,
        step=0.1,
      )
      interval_max = self._server.gui.add_number(
        "Maximum interval (s)",
        initial_value=3.0,
        min=0.1,
        max=30.0,
        step=0.1,
      )
      seed = self._server.gui.add_number(
        "Seed", initial_value=42, min=0, max=2**31 - 1, step=1
      )
      status = self._server.gui.add_html("<small>Disabled</small>")
      controls = ProjectileControls(
        enabled=enabled,
        speed=speed,
        interval_min=interval_min,
        interval_max=interval_max,
        seed=seed,
        status=status,
      )
      self._projectile_controls = controls

      @enabled.on_update
      def _toggle_projectiles(_) -> None:
        if bool(controls.enabled.value):
          self._projectile_rng.seed(int(controls.seed.value))
          self._projectile_interval_steps_left = self._step_count + 1
          controls.status.content = (
            f"<small>Armed · {len(body_names)} target links · "
            f"seed {int(controls.seed.value)}</small>"
          )
        else:
          self._park_projectile()
          self._active_projectile = None
          self._projectile_interval_steps_left = 0
          controls.status.content = "<small>Disabled</small>"

  @override
  def _handle_custom_action(
    self,
    action: ViewerAction,
    payload: Optional[Any],
  ) -> bool:
    if (
      isinstance(payload, dict)
      and payload.get("type")
      in (
        "sim2sim_keys",
        "sim2sim_posture",
        "sim2sim_disconnect",
        "sim2sim_ui",
        "sim2sim_v038",
      )
      and self._sim2sim_controls is not None
    ):
      self._sim2sim_controls.handle(payload)
      return True
    if isinstance(payload, dict) and payload.get("type") == "metrics_record":
      self._start_metrics_recording(payload["options"])
      return True
    if isinstance(payload, dict) and payload.get("type") == "safety_restart":
      safety = getattr(self.env.unwrapped, "_sim2sim_safety", None)
      if safety is not None:
        self.reset_environment()
        safety.restart_simulation()
      return True
    if isinstance(payload, dict) and payload.get("type") == "safety_enabled":
      safety = getattr(self.env.unwrapped, "_sim2sim_safety", None)
      if safety is not None and type(payload.get("enabled")) is bool:
        safety.set_enabled(payload["enabled"])
      return True
    if isinstance(payload, dict) and payload.get("type") == "safety_stop":
      safety = getattr(self.env.unwrapped, "_sim2sim_safety", None)
      if safety is not None:
        if self._sim2sim_controls is not None:
          self._sim2sim_controls.reset()
        safety._manual_stop = True
      return True
    if isinstance(payload, dict) and payload.get("type") == "ground_friction":
      if self._sim2sim_controls is not None:
        self._sim2sim_controls.set_ground_friction(payload.get("value"))
      return True
    if isinstance(payload, dict) and payload.get("type") == "gui_reset":
      self._handle_gui_reset(payload.get("all_envs", False))
      return True
    if action != ViewerAction.FETCH_CHECKPOINT:
      return False
    if self._ckpt_mgr is None:
      return True

    if payload in ("refresh", "latest"):
      entries = self._ckpt_mgr.fetch_available()
      labels = [f"{n}  ({t})" if t else n for n, t in entries]
      self._ckpt_user_event.clear()
      self._ckpt_dropdown.options = labels
      cur = next(
        (lbl for lbl in labels if lbl.startswith(self._ckpt_mgr.current_name)),
        self._ckpt_mgr.current_name,
      )
      self._ckpt_dropdown.value = cur
      self._ckpt_user_event.set()
      if payload == "refresh" or not entries:
        return True
      # "latest" -- select the last entry.
      name = entries[-1][0]
    else:
      # "selected" -- extract name from dropdown label.
      name = self._ckpt_dropdown.value.split("  (")[0]

    if name != self._ckpt_mgr.current_name:
      if self._term_overlays:
        self._term_overlays.on_source_change()
      print(f"[INFO]: Loading {name}...")
      self.policy = self._ckpt_mgr.load_checkpoint(name)
      self._ckpt_mgr.current_name = name
      self._ckpt_updating = True
      cur = next(
        (lbl for lbl in self._ckpt_dropdown.options if lbl.startswith(name)),
        name,
      )
      self._ckpt_dropdown.value = cur
      self._ckpt_user_event.set()
      self.reset_environment()
      print(f"[INFO]: Loaded {name}")
    return True

  def _handle_gui_reset(self, all_envs: bool) -> None:
    """Reset environment(s) and apply GUI-selected command state."""
    if self._recording is not None:
      self._finish_metrics_recording("viewer_reset")
    env = self.env.unwrapped
    if all_envs:
      env_ids = torch.arange(env.num_envs, dtype=torch.int64, device=env.device)
    else:
      env_ids = torch.tensor(
        [self._scene.env_idx], dtype=torch.int64, device=env.device
      )

    with self._sim_lock:
      env.reset(env_ids=env_ids)
      if env.command_manager.apply_gui_reset(env_ids):
        env.scene.write_data_to_sim()
        env.sim.forward()
        env.sim.sense()
      self._scene.reset_tracking_height()

    if self._gait_overlay is not None:
      self._gait_overlay.reset()
    self._pending_update_reasons.add(UpdateReason.ACTION)
    self._sync_ui_state()

  def _start_metrics_recording(self, options: RecordingOptions) -> None:
    plotter = self._term_overlays.metrics_plotter if self._term_overlays else None
    if plotter is None or plotter._recorder is None:
      return
    if self._recording is not None:
      return
    if plotter._loaded_csv is not None or plotter._recorder.active:
      plotter.recording_finished("请先返回实时模式并停止已有录制")
      return
    self._recording_previous_paused = self._is_paused
    self._recording_cancel.clear()
    try:
      session = ControlStepRecording(
        self.env.unwrapped, plotter._recorder, options, self._scene.env_idx
      )
      session.set_timing_context(
        mode="silent" if options.silent else "interactive",
        target_realtime_start=self.target_realtime,
        actual_realtime_start=self.actual_realtime,
        capped_start=self._was_capped,
      )
      path = session.start()
    except Exception as exc:
      plotter.recording_finished(
        f"录制初始化失败：{exc}。"
        + (
          "视频需可用的离屏渲染；无桌面时请用 MUJOCO_GL=egl 启动。"
          if options.video
          else ""
        )
      )
      return
    self._recording = session
    self._recording_last_progress = 0.0
    plotter.recording_started(options.silent)
    plotter._set_data_status(f"录制全部指标 → `{path.name}`")
    self.resume()
    self._sync_ui_state()
    if not options.silent:
      return
    # Run on the existing simulation thread. GUI callbacks may only set the
    # cancellation Event; queued resets/checkpoint switches wait until finished.
    self._threadpool.submit(lambda: None).result()
    self._server.scene.set_global_visibility(False)
    try:
      while self._recording is not None:
        if self._recording_cancel.is_set() or getattr(self, "_interrupted", False):
          self._finish_metrics_recording("cancelled")
          break
        self.sync_viewer_to_env()
        if not self._execute_step():
          break
    except Exception as exc:
      self._finish_metrics_recording(f"error: {exc}")
    finally:
      if self._recording is not None:
        self._finish_metrics_recording("interrupted")
      self._server.scene.set_global_visibility(True)
      self._scene.needs_update = True
      self._pending_update_reasons.add(UpdateReason.SCENE_REQUEST)
      self._last_tick_time = time.perf_counter()

  def _finish_metrics_recording(self, reason: str) -> None:
    session = self._recording
    if session is None:
      return
    self._recording = None
    # Canonical videos advance at 1.0x simulation time. Interactive play can
    # miss its deadline (rendering, policy, telemetry) and run below 1.0x, which
    # makes the recording look *faster* by comparison. Persist both numbers so
    # the difference is auditable instead of a matter of impression.
    session.set_timing_context(
      target_realtime=self.target_realtime,
      actual_realtime=self.actual_realtime,
      capped=self._was_capped,
    )
    error = None
    try:
      session.finish(reason)
    except Exception as exc:
      error = str(exc)
    self._sim_budget = 0.0
    if self._recording_previous_paused or reason.startswith("error") or error:
      self.pause()
    else:
      self.resume()
    plotter = self._term_overlays.metrics_plotter if self._term_overlays else None
    if plotter is not None:
      if session.options.silent:
        plotter.clear_histories()
      rt_note = ""
      if self.actual_realtime < 0.95:
        rt_note = (
          f"；交互实际 {self.actual_realtime:.2f}× 实时，"
          "录像仍按 1.0× 仿真时间编码，观感会更快"
        )
      plotter.recording_finished(
        f"录制结束（{reason}）：{session.samples} 帧 / "
        f"{session.samples * session.step_dt:.2f} 仿真秒；"
        f"`{session.path}`" + rt_note + (f"；保存异常：{error}" if error else "")
      )
    self._sync_ui_state()

  @override
  def _execute_step(self) -> bool:
    session = self._recording
    if session is not None and self._recording_cancel.is_set():
      self._finish_metrics_recording("cancelled")
      return False
    try:
      with self._sim_lock:
        if self._sim2sim_controls is not None:
          self._sim2sim_controls.step()
        if session is not None:
          if self._scene.env_idx != session.env_idx:
            self._finish_metrics_recording("environment_changed")
            return False
          session.prepare_command()
        success = super()._execute_step()
        if not success:
          if session is not None:
            self._finish_metrics_recording("error: simulation_step_failed")
          return False
        if self._gait_overlay is not None:
          self._gait_overlay.sample(self._step_count, self._scene.env_idx)
        plotter = self._term_overlays.metrics_plotter if self._term_overlays else None
        if plotter is not None:
          plotter.publish_control_step(
            self.env.unwrapped, self._step_count, self._scene.env_idx
          )
        if session is not None:
          reason = session.append(self._step_count)
          now = time.perf_counter()
          if now - self._recording_last_progress >= 0.2 or reason is not None:
            plotter = (
              self._term_overlays.metrics_plotter if self._term_overlays else None
            )
            if plotter is not None:
              plotter.recording_progress(
                session.samples,
                session.target_samples,
                session.step_dt,
                realtime=self.actual_realtime,
              )
            self._recording_last_progress = now
          if reason is not None:
            self._finish_metrics_recording(reason)
        return True
    except Exception as exc:
      self._finish_metrics_recording(f"error: {exc}")
      self._last_error = str(exc)
      self.pause()
      return False

  @override
  def _process_actions(self) -> None:
    """Process queued actions and sync UI state."""
    had_actions = bool(self._actions)
    super()._process_actions()
    if self._recording is not None and self._recording_cancel.is_set():
      self._finish_metrics_recording("cancelled")
    if had_actions:
      self._pending_update_reasons.add(UpdateReason.ACTION)
      self._sync_ui_state()

  def _sync_ui_state(self) -> None:
    """Sync UI elements to current state after action processing."""
    self._pause_button.label = "Play" if self._is_paused else "Pause"
    self._pause_button.icon = (
      viser.Icon.PLAYER_PLAY if self._is_paused else viser.Icon.PLAYER_PAUSE
    )
    self._update_status_display()
    self.env.unwrapped.command_manager.on_viewer_pause(self._is_paused)

  def _update_env_dependent_plots(self) -> None:
    """Refresh reward/metric plots and histories for the selected environment."""
    if self._scene.env_idx != self._prev_env_idx:
      self._prev_env_idx = self._scene.env_idx
      self._pending_update_reasons.add(UpdateReason.ENV_SWITCH)
      if self._term_overlays:
        self._term_overlays.on_env_switch()
      if self._debug_overlays:
        self._debug_overlays.on_env_switch()
      if self._contact_overlays:
        self._contact_overlays.on_env_switch()
      if self._com_overlays:
        self._com_overlays.on_env_switch()
      if self._foot_overlays:
        self._foot_overlays.on_env_switch()
      if self._gait_overlay is not None:
        self._gait_overlay.reset()

    if self._term_overlays:
      self._term_overlays.update(self._is_paused, step_idx=self._step_count)

  def _update_camera_feeds(self, sim: Simulation, has_pending_updates: bool) -> None:
    """Push camera sensor frames to GUI when needed."""
    t0 = time.perf_counter()
    if self._camera_overlays and self._should_update_cameras(
      self._is_paused, has_pending_updates
    ):
      self._camera_overlays.update(
        sim.data, self._scene.env_idx, self._scene._scene_offset
      )
    self._camera_update_last_ms = (time.perf_counter() - t0) * 1000.0

  def _create_sensor_debug_vis_gui(self) -> None:
    """Add per-sensor debug visualization checkboxes."""
    env = self.env.unwrapped
    vis_sensors = [
      s
      for s in env.scene.sensors.values()
      if isinstance(s, RayCastSensor) and s.cfg.debug_vis
    ]
    if not vis_sensors:
      return
    for sensor in vis_sensors:
      cb = self._server.gui.add_checkbox(
        sensor.cfg.name,
        initial_value=sensor._debug_vis_enabled,
      )

      def _on_update(_ev, _s=sensor, _cb=cb) -> None:
        _s._debug_vis_enabled = _cb.value
        self._scene.needs_update = True

      cb.on_update(_on_update)

  def _create_reward_debug_vis_gui(self) -> None:
    """Add per-reward debug visualization checkboxes."""
    env = self.env.unwrapped
    for name, func in env.reward_manager.get_visualizable_terms():
      cb = self._server.gui.add_checkbox(
        name,
        initial_value=func._debug_vis_enabled,
      )

      def _on_update(_ev, _f=func, _cb=cb) -> None:
        _f._debug_vis_enabled = _cb.value
        self._scene.request_update()

      cb.on_update(_on_update)

  def _queue_debug_visualizers(self) -> None:
    """Queue environment-specific debug draw calls into the scene.

    Acquires ``_sim_lock`` so the clear+requeue is atomic with respect
    to the background thread that reads the queues in ``scene.update``.
    """
    t0 = time.perf_counter()
    if self._debug_overlays:
      with self._sim_lock:
        self._debug_overlays.queue()
    if self._com_overlays:
      with self._sim_lock:
        self._com_overlays.queue()
    if self._foot_overlays:
      with self._sim_lock:
        self._foot_overlays.queue()
    self._queue_push_visualization()
    self._debug_queue_last_ms = (time.perf_counter() - t0) * 1000.0

  def _queue_push_visualization(self) -> None:
    """Draw the active world-frame force and yaw-torque axes at the target link."""
    pulse = self._active_push
    if pulse is None:
      return
    robot = self.env.unwrapped.scene["robot"]
    point = robot.data.body_com_pos_w[pulse.env_id, pulse.body_id]
    force = self._last_push_force_w
    if force is None:
      return
    force = force.to(device=point.device, dtype=point.dtype)
    force_norm = torch.linalg.vector_norm(force)
    self._scene.add_sphere(point, radius=0.018, color=(1.0, 0.85, 0.1, 1.0))
    if float(force_norm) > 1e-6:
      force_end = point + force / force_norm * (0.04 + 0.005 * force_norm)
      self._scene.add_arrow(point, force_end, color=(1.0, 0.12, 0.12, 1.0), width=0.018)
    torque = self._last_push_torque_w
    if torque is not None and float(torch.linalg.vector_norm(torque)) > 1e-6:
      torque = torque.to(device=point.device, dtype=point.dtype)
      torque_norm = torch.linalg.vector_norm(torque)
      torque_end = point + torque / torque_norm * (0.06 + 0.01 * torque_norm)
      self._scene.add_arrow(
        point, torque_end, color=(0.15, 0.55, 1.0, 1.0), width=0.014
      )

  def _submit_scene_update_if_needed(
    self, sim: Simulation, has_pending_updates: bool
  ) -> None:
    """Submit a scene sync job when the update policy allows it."""
    t_enqueue_start = time.perf_counter()
    if self._scene.needs_update:
      self._pending_update_reasons.add(UpdateReason.SCENE_REQUEST)

    if not self._should_submit_scene_update(
      self._counter, self._is_paused, has_pending_updates
    ):
      self._scene_submit_enqueue_last_ms = 0.0
      return

    def update_scene() -> None:
      with self._sim_lock:
        t0 = time.perf_counter()
        with self._server.atomic():
          self._scene.update(sim.data)
          self._server.flush()
        self._scene_update_last_ms = (time.perf_counter() - t0) * 1000.0

    self._threadpool.submit(update_scene)
    self._scene_submit_enqueue_last_ms = (
      time.perf_counter() - t_enqueue_start
    ) * 1000.0
    self._pending_update_reasons.clear()
    self._scene.needs_update = False

  def _maybe_log_debug_timings(self) -> None:
    """Log lightweight Viser pipeline timing in debug mode."""
    if self.verbosity < VerbosityLevel.DEBUG:
      return
    now = time.time()
    if now - self._timing_last_log_time < 1.0:
      return
    self._timing_last_log_time = now
    self.log(
      (
        "[DEBUG] Viser timings: "
        f"camera={self._camera_update_last_ms:.2f}ms, "
        f"debug={self._debug_queue_last_ms:.2f}ms, "
        f"submit_enqueue={self._scene_submit_enqueue_last_ms:.2f}ms, "
        f"scene_update={self._scene_update_last_ms:.2f}ms"
      ),
      VerbosityLevel.DEBUG,
    )

  def _sample_projectile_interval_steps(self) -> int:
    controls = self._projectile_controls
    if controls is None:
      return 0
    low = float(controls.interval_min.value)
    high = float(controls.interval_max.value)
    low, high = min(low, high), max(low, high)
    seconds = self._projectile_rng.uniform(low, high)
    return max(1, round(seconds / float(self.env.unwrapped.step_dt)))

  def _start_random_projectile(self) -> None:
    controls = self._projectile_controls
    if controls is None:
      return
    env = self.env.unwrapped
    robot = env.scene["robot"]
    projectile_entity = env.scene["viewer_projectile"]
    env_id = int(self._scene.env_idx)
    model = env.sim.mj_model
    body_lookup = {
      int(compiled_id): body_id
      for body_id, compiled_id in enumerate(robot.indexing.body_ids.tolist())
    }
    candidates = [
      (geom_id, body_lookup[int(model.geom_bodyid[geom_id])])
      for geom_id in robot.indexing.geom_ids.tolist()
      if (model.geom_contype[geom_id] or model.geom_conaffinity[geom_id])
      and int(model.geom_bodyid[geom_id]) in body_lookup
    ]
    if not candidates:
      controls.status.content = (
        "<small style='color:#dc2626'>No collision link.</small>"
      )
      controls.enabled.value = False
      return
    geom_id, body_id = self._projectile_rng.choice(candidates)
    body_name = robot.body_names[body_id]
    center = env.sim.data.geom_xpos[env_id, geom_id]
    offset = (
      self._projectile_rng.uniform(-0.01, 0.01),
      self._projectile_rng.uniform(-0.01, 0.01),
      self._projectile_rng.uniform(-0.01, 0.01),
    )
    direction = sample_aerial_projectile_direction(self._projectile_rng)
    speed = max(3.0, float(controls.speed.value))
    impact = (
      float(center[0]) + offset[0],
      float(center[1]) + offset[1],
      float(center[2]) + offset[2],
    )
    distance = self._projectile_rng.uniform(0.7, 1.2)
    spawn = (
      impact[0] - direction[0] * distance,
      impact[1] - direction[1] * distance,
      impact[2] - direction[2] * distance,
    )
    velocity, flight_time = ballistic_velocity(spawn, impact, speed)
    state = torch.tensor(
      [*spawn, 1.0, 0.0, 0.0, 0.0, *velocity, 0.0, 0.0, 0.0],
      dtype=torch.float,
      device=env.device,
    ).view(1, 13)
    env_ids = torch.tensor([env_id], dtype=torch.long, device=env.device)
    projectile_entity.write_root_state_to_sim(state, env_ids=env_ids)
    expires_at_step = self._step_count + max(
      1, round((flight_time + 1.0) / float(env.step_dt))
    )
    projectile = ActiveProjectile(
      env_id=env_id,
      body_name=body_name,
      spawn_w=spawn,
      impact_w=impact,
      speed_m_s=speed,
      expires_at_step=expires_at_step,
    )
    self._active_projectile = projectile
    self._projectile_interval_steps_left = (
      self._step_count + self._sample_projectile_interval_steps()
    )
    controls.status.content = (
      f"<small><strong>Inbound</strong> · env {env_id} · {body_name} · "
      f"v={speed:g} m/s · physical collision</small>"
    )
    self._scene.request_update()

  def _park_projectile(self, env_id: int | None = None) -> None:
    """Move the dynamic sphere outside the scene and zero its velocity."""
    env = self.env.unwrapped
    try:
      projectile_entity = env.scene["viewer_projectile"]
    except KeyError:
      return
    ids = (
      torch.arange(env.num_envs, dtype=torch.long, device=env.device)
      if env_id is None
      else torch.tensor([env_id], dtype=torch.long, device=env.device)
    )
    state = torch.tensor(
      [1000.0, 1000.0, 10.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
      dtype=torch.float,
      device=env.device,
    ).repeat(len(ids), 1)
    projectile_entity.write_root_state_to_sim(state, env_ids=ids)

  @staticmethod
  def _accumulate_wrench(
    wrenches: dict[tuple[int, int], tuple[torch.Tensor, torch.Tensor]],
    target: tuple[int, int],
    force: torch.Tensor,
    torque: torch.Tensor,
  ) -> None:
    force = force.reshape(3)
    torque = torque.reshape(3)
    if target in wrenches:
      old_force, old_torque = wrenches[target]
      wrenches[target] = (old_force + force, old_torque + torque)
    else:
      wrenches[target] = (force, torque)

  @staticmethod
  def _should_update_cameras(paused: bool, has_pending_updates: bool) -> bool:
    """Camera feeds update continuously while running and on-demand while paused."""
    return (not paused) or has_pending_updates

  @staticmethod
  def _should_submit_scene_update(
    counter: int, paused: bool, has_pending_updates: bool
  ) -> bool:
    """Scene submits at 30Hz (every other 60Hz tick) with pause-aware gating."""
    if counter % 2 != 0:
      return False
    if paused and not has_pending_updates:
      return False
    return True

  @override
  def sync_env_to_viewer(self) -> None:
    """Synchronize environment state to viewer."""
    if self._recording is not None and self._recording.options.silent:
      return
    sim = self.env.unwrapped.sim
    assert isinstance(sim, Simulation)
    self._scene.paused = self._is_paused
    self._counter += 1
    if self._counter % 10 == 0:
      self._update_status_display()
    self._update_env_dependent_plots()
    if self._gait_overlay is not None:
      self._gait_overlay.refresh()
    has_pending_updates = bool(self._pending_update_reasons) or self._scene.needs_update
    self._update_camera_feeds(sim, has_pending_updates)
    # Queue debug visualizers only when a scene update will actually be
    # submitted.  Clearing the queues on skipped ticks creates a race
    # with the background thread that causes debug overlays to blink.
    will_submit = self._should_submit_scene_update(
      self._counter, self._is_paused, has_pending_updates
    )
    if will_submit:
      self._queue_debug_visualizers()
    self._submit_scene_update_if_needed(sim, has_pending_updates)
    self._maybe_log_debug_timings()

  @override
  def sync_viewer_to_env(self) -> None:
    """Synchronize viewer state to environment (e.g., perturbations)."""
    # Freeze-joints: override every actuated joint's qpos back to the default
    # posture and zero its velocity each physics pre-step. This welds the links
    # into a single rigid body (only the free-floating base moves), isolating
    # "soft PD yielding under gravity" from "default posture not statically
    # stable" as the cause of a slow tip-over.
    safety = getattr(self.env.unwrapped, "_sim2sim_safety", None)
    if (
      self._freeze_checkbox is not None
      and self._freeze_checkbox.value
      and not (safety is not None and safety.monitor.latched)
    ):
      env = self.env.unwrapped
      robot = env.scene["robot"]
      if self._freeze_joint_ids is None:
        ids, _ = robot.find_joints_by_actuator_names((".*",))
        self._freeze_joint_ids = torch.as_tensor(
          ids, dtype=torch.long, device=env.device
        )
      joint_ids = self._freeze_joint_ids
      default_pos = robot.data.default_joint_pos[:, joint_ids]
      robot.write_joint_position_to_sim(default_pos, joint_ids=joint_ids)
      robot.write_joint_velocity_to_sim(
        torch.zeros_like(default_pos), joint_ids=joint_ids
      )

    # Clear only targets written by the viewer on the previous control step.
    # Controlled pushes use xfrc_applied. Physical projectiles are separate
    # dynamic bodies and therefore never write or overwrite these wrenches.
    env = self.env.unwrapped
    robot = env.scene["robot"]
    device = env.device
    zero = torch.zeros(1, 1, 3, device=device)
    for env_id, body_id in self._written_wrench_targets:
      env_ids = torch.tensor([env_id], dtype=torch.long, device=device)
      robot.write_external_wrench_to_sim(
        zero, zero, env_ids=env_ids, body_ids=[body_id]
      )
    self._written_wrench_targets.clear()
    self._last_push_force_w = None
    self._last_push_torque_w = None

    wrenches: dict[tuple[int, int], tuple[torch.Tensor, torch.Tensor]] = {}

    pulse = self._active_push
    if pulse is not None and self._active_push_steps_left <= 0:
      self._active_push = None
      pulse = None
    if pulse is not None:
      force, torque = selected_env_link_wrench(
        pulse.force_w,
        pulse.torque_w,
        robot.data.body_com_quat_w[:, pulse.body_id],
        pulse.env_id,
      )
      self._accumulate_wrench(wrenches, (pulse.env_id, pulse.body_id), force, torque)
      self._last_push_force_w = force[0, 0].detach().clone()
      self._last_push_torque_w = torque[0, 0].detach().clone()
      self._active_push_steps_left -= 1
      if self._active_push_steps_left == 0:
        if self._push_controls is not None:
          self._push_controls.status.content = "<small>Complete</small>"
        self._scene.request_update()

    projectile_controls = self._projectile_controls
    projectiles_enabled = bool(
      projectile_controls is not None and projectile_controls.enabled.value
    )
    if projectiles_enabled and self._active_projectile is None:
      if self._step_count >= self._projectile_interval_steps_left:
        self._start_random_projectile()

    projectile = self._active_projectile
    if projectile is not None:
      self._scene.request_update()
      projectile_entity = env.scene["viewer_projectile"]
      position = projectile_entity.data.root_link_pos_w[projectile.env_id]
      expired = self._step_count >= projectile.expires_at_step
      escaped = (
        float(
          torch.linalg.vector_norm(
            position - robot.data.root_link_pos_w[projectile.env_id]
          )
        )
        > 5.0
      )
      if expired or escaped:
        self._park_projectile(projectile.env_id)
        self._active_projectile = None
        if projectile_controls is not None:
          projectile_controls.status.content = "<small>Ready for next shot</small>"

    for (env_id, body_id), (force, torque) in wrenches.items():
      env_ids = torch.tensor([env_id], dtype=torch.long, device=device)
      robot.write_external_wrench_to_sim(
        force.view(1, 1, 3),
        torque.view(1, 1, 3),
        env_ids=env_ids,
        body_ids=[body_id],
      )
    self._written_wrench_targets = set(wrenches)

  @override
  def reset_environment(self) -> None:
    """Extend BaseViewer.reset_environment to clear reward and metrics histories."""
    if self._recording is not None:
      self._finish_metrics_recording("viewer_reset")
    with self._sim_lock:
      if self._sim2sim_controls is not None:
        self._sim2sim_controls.reset()
      super().reset_environment()
      self._scene.reset_tracking_height()
    if self._gait_overlay is not None:
      self._gait_overlay.reset()
    self._active_push = None
    self._active_push_steps_left = 0
    self._last_push_force_w = None
    self._last_push_torque_w = None
    self._park_projectile()
    self._active_projectile = None
    self._written_wrench_targets.clear()
    if self._push_controls is not None:
      self._push_controls.status.content = "<small>Ready</small>"
    if self._projectile_controls is not None:
      self._projectile_interval_steps_left = self._step_count + 1
      self._projectile_controls.status.content = (
        "<small>Armed</small>"
        if self._projectile_controls.enabled.value
        else "<small>Disabled</small>"
      )
    if self._term_overlays:
      self._term_overlays.clear_histories()

  @override
  def close(self) -> None:
    """Close the viewer and cleanup resources."""
    if self._recording is not None:
      self._finish_metrics_recording("viewer_closed")
    if self._term_overlays:
      self._term_overlays.cleanup()
    if self._camera_overlays:
      self._camera_overlays.cleanup()
    if self._gait_overlay is not None:
      self._gait_overlay.close()
    self._threadpool.shutdown(wait=True)
    if not self._external_server:
      self._server.stop()

  @override
  def is_running(self) -> bool:
    """Check if viewer is running."""
    return True  # Viser runs until process is killed.

  def _update_status_display(self) -> None:
    """Update the HTML status display."""
    safety = getattr(self.env.unwrapped, "_sim2sim_safety", None)
    if safety is not None:
      safety.update_gui()
    if self._sim2sim_controls is not None:
      self._sim2sim_controls.publish()
    status = self.get_status()
    actual_rt = status.actual_realtime
    rt_display = f"{actual_rt:.2f}x" if actual_rt > 0 else "—"
    capped = ' <span style="color:#e74c3c;">[CAPPED]</span>' if status.capped else ""
    error_line = ""
    if status.last_error:
      # Show last line of traceback to avoid flooding the panel.
      first_line = status.last_error.strip().splitlines()[-1]
      error_line = (
        f'<br/><span style="color:#e74c3c;"><strong>Error:</strong> {first_line}</span>'
      )
    self._status_html.content = f"""
      <div class="pikachu-viewer-info" style="font-size:12px;line-height:1.6;padding:0 10px 8px">
        <div style="display:flex;justify-content:space-between"><span>Status</span><b>{"Paused" if status.paused else "Running"}{capped}</b></div>
        <div style="display:flex;justify-content:space-between"><span>Steps / Speed</span><b>{status.step_count} / {status.speed_label}</b></div>
        <div style="display:flex;justify-content:space-between"><span>Realtime · target / actual</span><b>{status.target_realtime:.2f}x / {rt_display}</b></div>
        <div style="display:flex;justify-content:space-between"><span>FPS</span><b>{status.smoothed_fps:.0f}</b></div>
        {error_line}
      </div>"""
