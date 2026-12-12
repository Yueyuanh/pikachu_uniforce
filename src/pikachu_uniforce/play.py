"""Viser playback with direct surface dragging and explicit force-source comparison."""

import argparse
import csv
import json
import signal
import time
from datetime import datetime
from pathlib import Path
from queue import Empty, SimpleQueue
from uuid import uuid4

import numpy as np
import torch
import viser
from tensordict import TensorDict

from mjlab.viewer.viser.scene import MjlabViserScene

from .common import ROOT, git, make_runner, write_json
from .estimator import OnlineEstimator
from .interaction import InteractiveCommandCfg, MouseTether
from .play_records import (
  load_pretrain_velocity_ranges,
  resolve_checkpoint,
  resolve_run,
  write_play_instructions,
)
from .tasks import FollowEnv, env_cfg, heading_rotate

SOURCES = {"仿真真实力": "oracle", "估计器的力": "estimated"}


class PlayApp:
  def __init__(self, args):
    self.args = args
    self.run_dir = resolve_run(args.mode, args.run_dir)
    self.checkpoint = resolve_checkpoint(self.run_dir, args.checkpoint)
    self.estimator_path = self.run_dir / "checkpoints/force_estimator.pt"
    if args.source == "estimated" and not self.estimator_path.exists():
      raise FileNotFoundError(
        "this run has no force_estimator.pt; start with --source oracle"
      )
    self.queue = SimpleQueue()
    self.tether = MouseTether()
    self.stopping = False
    self.sim_time = 0.0
    self.telemetry_time = 0.0
    self.scene_time = 0.0
    self.source = args.source
    self.velocity_ranges = load_pretrain_velocity_ranges(args.mode)
    cfg = env_cfg(args.mode, play=True)
    for name, limits in self.velocity_ranges.items():
      setattr(cfg.commands["twist"].ranges, name, limits)
    cfg.scene.num_envs = 1
    cfg.seed = 42
    cfg.auto_reset = False
    cfg.episode_length_s = 3600
    cfg.commands["twist"] = InteractiveCommandCfg(**vars(cfg.commands["twist"]))
    cfg.commands["twist"].resampling_time_range = (1e9, 1e9)
    torch.set_num_threads(4)
    self.env = FollowEnv(cfg, device="cuda:0")
    self.runner = make_runner(self.env, args.mode, checkpoint=self.checkpoint)
    self.policy = self.runner.get_inference_policy(device="cuda:0")
    self.cmd = self.env.command_manager.get_term("twist")
    if self.estimator_path.exists():
      self.cmd.estimator = OnlineEstimator(self.env, str(self.estimator_path))
    self.cmd.cfg.source = self.source
    self.obs = self.runner.env.get_observations()
    self.robot = self.env.scene["robot"]
    self.global_ids = self.robot.indexing.body_ids.cpu().numpy().astype(int)
    self.global_to_local = {i: j for j, i in enumerate(self.global_ids)}
    self.session_id = (
      datetime.now().astimezone().strftime("%Y%m%d_%H%M%S") + "_" + uuid4().hex[:6]
    )
    self.session_dir = self.run_dir / "evaluation/play" / self.session_id
    self.session_dir.mkdir(parents=True)
    self.events_file = (self.session_dir / "events.jsonl").open("a", buffering=1)
    self.csv_file = (self.run_dir / "metrics" / f"play_{self.session_id}.csv").open(
      "w", buffering=1
    )
    self.csv = csv.writer(self.csv_file)
    self.csv.writerow(
      [
        "sim_time_s",
        "source",
        "body",
        "true_fx_N",
        "true_fy_N",
        "true_fz_N",
        "estimated_fx_N",
        "estimated_fy_N",
        "estimated_fz_N",
        "used_fx_N",
        "used_fy_N",
        "used_fz_N",
        "default_vx",
        "default_vy",
        "force_response_vx",
        "force_response_vy",
        "target_vx",
        "target_vy",
        "target_wz",
        "measured_vx",
        "measured_vy",
        "measured_wz",
        "true_force_norm_N",
        "estimated_force_norm_N",
        "used_force_norm_N",
        "default_speed_mps",
        "force_response_speed_mps",
        "target_speed_mps",
        "measured_speed_mps",
        "fell",
      ]
    )
    self.server = viser.ViserServer(
      host="127.0.0.1", port=args.port, label=f"Pikachu UniForce · {args.mode}"
    )
    self.scene = MjlabViserScene(
      self.server,
      self.env.sim.mj_model,
      1,
      sim_model=self.env.sim.model,
      expanded_fields=self.env.sim.expanded_fields,
    )
    selection_path = self.run_dir / "metrics/selection.json"
    selection = (
      json.loads(selection_path.read_text()) if selection_path.exists() else {}
    )
    self.eligibility = selection.get("eligible", False)
    self.build_gui()
    self.scene.update(self.env.sim.data)
    self.sync_tether()
    self.bind_meshes()
    self.server.on_client_disconnect(
      lambda client: self.queue.put(("disconnect", client.client_id))
    )
    self.event(
      "session_started",
      checkpoint=str(self.checkpoint.relative_to(self.run_dir)),
      source=self.source,
    )
    write_json(
      self.session_dir / "session.json",
      dict(
        mode=args.mode,
        run=str(self.run_dir.relative_to(ROOT)),
        checkpoint=str(self.checkpoint.relative_to(self.run_dir)),
        estimator=str(self.estimator_path.relative_to(self.run_dir))
        if self.estimator_path.exists()
        else None,
        initial_source=args.source,
        velocity_ranges=self.velocity_ranges,
        velocity_range_source=f"inputs/{args.mode}/config/env.yaml:commands.twist.ranges",
        port=args.port,
        control_dt=self.env.step_dt,
        force_units="N; heading XYZ, Euclidean norm",
        speed_units="m/s; horizontal norm sqrt(vx^2+vy^2); wz rad/s",
        metadata="interactive diagnostics; learned estimator assumes torso attachment",
        base_commit="b3ff0bafd7f62fa67604301aa2ec443b198ff0cb",
        code_commit=git("rev-parse", "HEAD"),
        code_dirty=bool(git("status", "--porcelain")),
        spec_read=[
          "agent-defaults.md",
          "force-follow.md",
          "training-task.md",
          "viewer-appearance.md",
          "git-management.md",
          "experiment-logging.md",
          "governance.md",
        ],
      ),
    )
    write_play_instructions(self.run_dir)
    signal.signal(signal.SIGTERM, lambda *_: setattr(self, "stopping", True))
    signal.signal(signal.SIGINT, lambda *_: setattr(self, "stopping", True))

  def event(self, name, **data):
    self.events_file.write(
      json.dumps(
        dict(
          event=name,
          time=datetime.now().astimezone().isoformat(),
          sim_time_s=self.sim_time,
          **data,
        ),
        ensure_ascii=False,
      )
      + "\n"
    )

  def build_gui(self):
    gui = self.server.gui
    labels = tuple(SOURCES) if self.estimator_path.exists() else ("仿真真实力",)
    self.source_select = gui.add_dropdown(
      "力输入来源",
      labels,
      initial_value=next(k for k, v in SOURCES.items() if v == self.source),
    )
    self.source_select.on_update(
      lambda _: self.queue.put(("source", SOURCES[self.source_select.value]))
    )
    with gui.add_folder("默认行走速度"):
      vx_min, vx_max = self.velocity_ranges["lin_vel_x"]
      vy_min, vy_max = self.velocity_ranges["lin_vel_y"]
      self.default_vx = gui.add_slider(
        "前进 vx (m/s)",
        min=vx_min,
        max=vx_max,
        step=0.01,
        initial_value=0.0,
      )
      self.default_vy = gui.add_slider(
        "左移 vy (m/s)",
        min=vy_min,
        max=vy_max,
        step=0.01,
        initial_value=0.0,
      )
      for slider in (self.default_vx, self.default_vy):
        slider.on_update(
          lambda _: self.queue.put(
            ("default_velocity", (self.default_vx.value, self.default_vy.value))
          )
        )
      gui.add_button("默认速度归零").on_click(
        lambda _: self.queue.put(("default_velocity", (0.0, 0.0)))
      )
      gui.add_markdown(
        f"父模型范围：vx [{vx_min:g}, {vx_max:g}]、vy [{vy_min:g}, {vy_max:g}] m/s。来源：`inputs/{self.args.mode}/config/env.yaml`。\n\n"
        "例如 vx=0.10，再向后拖动测试阻挡。目标速度=默认速度+外力响应，并按姿态限幅。"
      )
    with gui.add_folder("模型与播放", expand_by_default=False):
      self.identity = gui.add_markdown(
        f"**{self.args.mode}** · {self.run_dir.name}\n\n`{self.checkpoint.name}`\n\n该 run 选定模型验收：`{self.eligibility}`"
      )
      choices = [
        p.name for p in sorted((self.run_dir / "checkpoints").glob("model_*.pt"))
      ]
      self.model_select = gui.add_dropdown(
        "模型 checkpoint", choices, initial_value=self.checkpoint.name
      )
      self.model_select.on_update(
        lambda _: self.queue.put(("checkpoint", self.model_select.value))
      )
      self.reset_on_source = gui.add_checkbox(
        "切换力源时重置机器人", initial_value=True
      )
      self.paused = gui.add_checkbox("暂停", initial_value=self.args.paused)
      self.paused.on_update(lambda _: self.queue.put(("pause", self.paused.value)))
      self.reset_button = gui.add_button("重置机器人")
      self.reset_button.on_click(lambda _: self.queue.put(("reset", None)))
      self.auto_reset = gui.add_checkbox("跌倒后自动重置", initial_value=False)
      gui.add_markdown(
        "在机器人表面按住**鼠标左键拖动**施力，松开停止。空白处拖动旋转相机。\n\n两种力均先转成速度指令，再进入行走网络。"
      )
    with gui.add_folder("实时读数"):
      self.readout = gui.add_markdown("等待仿真状态…")
    with gui.add_folder("分量与方向", expand_by_default=False):
      self.vector_readout = gui.add_markdown("等待仿真状态…")
    with gui.add_folder("鼠标施力", expand_by_default=False):
      self.enabled = gui.add_checkbox("启用拖动力", initial_value=True)
      self.enabled.on_update(lambda _: self.queue.put(("clear", None)))
      self.k = gui.add_slider("弹簧刚度 N/m", min=5, max=150, step=5, initial_value=40)
      self.d = gui.add_slider("阻尼 N·s/m", min=0, max=3, step=0.1, initial_value=0.5)
      self.limit = gui.add_slider(
        "最大力 N", min=0.5, max=15, step=0.5, initial_value=5
      )
      gui.add_button("松开全部外力").on_click(lambda _: self.queue.put(("clear", None)))
      gui.add_markdown(
        "估计器使用躯干挂点模型。拖动手臂、头部可检查泛化表现，当前仍属未通过验收的诊断模型。"
      )
    with gui.add_folder("场景", expand_by_default=False):
      self.scene.create_scene_gui(
        camera_distance=1.3,
        camera_azimuth=45,
        camera_elevation=20,
        show_debug_viz_control=False,
      )
    self.scene.debug_visualization_enabled = True

  def bind_meshes(self):
    count = 0
    for group in self.scene._mesh_groups:
      body_ids = np.asarray(group.body_ids).reshape(-1)
      if not any(int(i) in self.global_to_local for i in body_ids):
        continue
      self.bind_handle(group.handle, body_ids)
      count += 1
    if not count:
      raise RuntimeError("no robot mesh handles support surface dragging")
    self.event("drag_meshes_bound", count=count)

  def bind_handle(self, handle, body_ids):
    @handle.on_drag_start("left")
    async def start(event):
      if self.paused.value or not self.enabled.value:
        return
      i = event.instance_index if event.instance_index is not None else 0
      body = int(body_ids[i % len(body_ids)])
      if body not in self.global_to_local:
        return
      self.tether.start(body, event.start_position, event.end_position, event.client_id)
      self.queue.put(
        (
          "drag_start",
          dict(
            body=self.robot.body_names[self.global_to_local[body]],
            client=event.client_id,
          ),
        )
      )

    @handle.on_drag_update("left")
    async def update(event):
      self.tether.move(event.end_position, event.client_id)

    @handle.on_drag_end("left")
    async def end(event):
      self.tether.clear(event.client_id)
      self.queue.put(("drag_end", dict(client=event.client_id)))

  def sync_tether(self):
    data = self.env.sim.data
    self.tether.sync(
      data.xpos[0].cpu().numpy(), data.xmat[0].cpu().numpy(), self.scene._scene_offset
    )

  def clear(self):
    self.tether.clear()
    self.cmd.clear_control()

  def reset(self):
    self.clear()
    self.env.reset(seed=42)
    self.cmd.clear_control()
    self.obs = self.runner.env.get_observations()
    self.scene.reset_tracking_height()
    self.scene.update(self.env.sim.data)
    self.sync_tether()
    self.event("reset")

  def process_requests(self):
    while True:
      try:
        name, value = self.queue.get_nowait()
      except Empty:
        return
      if name == "source":
        self.clear()
        self.source = value
        self.cmd.cfg.source = value
        if self.reset_on_source.value:
          self.reset()
        self.event("source_changed", source=value)
      elif name == "default_velocity":
        self.cmd.set_default_velocity(value)
        self.default_vx.value, self.default_vy.value = value
        self.obs = self.runner.env.get_observations()
        self.event("default_velocity_changed", vx=value[0], vy=value[1])
      elif name == "checkpoint":
        self.checkpoint = resolve_checkpoint(self.run_dir, value)
        self.runner.load(
          str(self.checkpoint),
          load_cfg={
            "actor": True,
            "critic": True,
            "optimizer": False,
            "iteration": False,
          },
          map_location="cuda:0",
        )
        self.reset()
        self.identity.content = f"**{self.args.mode}** · {self.run_dir.name}\n\n`{self.checkpoint.name}`\n\n该 run 选定模型验收：`{self.eligibility}`"
        self.event("checkpoint_changed", checkpoint=value)
      elif name == "reset":
        self.reset()
      elif name in ("clear", "pause"):
        self.clear()
        self.event(name, value=value)
      elif name == "disconnect":
        with self.tether.lock:
          owned = self.tether.grab is None or self.tether.grab.client_id == value
        if owned:
          self.clear()
        self.event("client_disconnected", client=value)
      else:
        self.event(name, **value)

  def step(self):
    data = self.env.sim.data
    self.tether.stiffness = self.k.value
    self.tether.damping = self.d.value
    self.tether.max_force = self.limit.value
    v = np.zeros((self.env.sim.mj_model.nbody, 6))
    v[self.global_ids] = self.robot.data.body_com_vel_w[0].cpu().numpy()
    forces, torques = self.tether.wrench(
      data.xpos[0].cpu().numpy(),
      data.xmat[0].cpu().numpy(),
      data.xipos[0].cpu().numpy(),
      v,
    )
    self.cmd.apply_wrench(forces[self.global_ids], torques[self.global_ids])
    obs, _, terminated, truncated, _ = self.env.step(self.policy(self.obs))
    self.obs = TensorDict(obs, batch_size=[1])
    self.sim_time += self.env.step_dt
    measured = self.measured_velocity()
    with self.tether.lock:
      body = (
        self.robot.body_names[self.global_to_local[self.tether.grab.body_id]]
        if self.tether.grab
        else ""
      )
    self.csv.writerow(
      [
        self.sim_time,
        self.source,
        body,
        *self.cmd.force_h[0].cpu().tolist(),
        *self.cmd.estimated_force_h[0].cpu().tolist(),
        *self.cmd.used_force_h[0].cpu().tolist(),
        *self.cmd.default_velocity[0, :2].cpu().tolist(),
        *self.cmd.force_response[0, :2].cpu().tolist(),
        *self.cmd.command[0].cpu().tolist(),
        *measured,
        self.cmd.force_h[0].norm().item(),
        self.cmd.estimated_force_h[0].norm().item(),
        self.cmd.used_force_h[0].norm().item(),
        self.cmd.default_velocity[0, :2].norm().item(),
        self.cmd.force_response[0, :2].norm().item(),
        self.cmd.command[0, :2].norm().item(),
        float(np.linalg.norm(measured[:2])),
        bool(terminated[0]),
      ]
    )
    if bool(terminated.any() or truncated.any()):
      self.event("terminated", fell=bool(terminated[0]))
      if self.auto_reset.value:
        self.reset()
      else:
        self.paused.value = True
        self.clear()
    return measured

  def measured_velocity(self):
    measured = (
      heading_rotate(
        self.robot.data.root_link_lin_vel_w, self.robot.data.heading_w, inverse=True
      )[0]
      .cpu()
      .tolist()
    )
    measured[2] = self.robot.data.root_link_ang_vel_b[0, 2].item()
    return measured

  def refresh(self, actual_rt):
    now = time.monotonic()
    if now - self.scene_time < 1 / 30:
      return
    self.scene_time = now
    self.scene.clear()
    self.scene.add_arrow(
      self.tether.last_point,
      self.tether.last_point + self.tether.last_force * 0.025,
      color=(1.0, 0.45, 0.05, 1.0),
      width=0.008,
    )
    self.scene.update(self.env.sim.data)
    self.sync_tether()
    now = time.monotonic()
    if now - self.telemetry_time < 0.2:
      return
    self.telemetry_time = now

    def fmt(x):
      return ", ".join(f"{v:+.2f}" for v in x)

    measured = self.measured_velocity()
    truth = self.cmd.force_h[0].cpu().tolist()
    estimate = self.cmd.estimated_force_h[0].cpu().tolist()
    used = self.cmd.used_force_h[0].cpu().tolist()
    target = self.cmd.command[0].cpu().tolist()
    default = self.cmd.default_velocity[0].cpu().tolist()
    response = self.cmd.force_response[0].cpu().tolist()
    with self.tether.lock:
      body = (
        self.robot.body_names[self.global_to_local[self.tether.grab.body_id]]
        if self.tether.grab
        else "未拖动"
      )
    self.readout.content = (
      f"部位：**{body}** · 输入：**{self.source}**\n\n"
      "| 读数 | 大小 |\n| --- | ---: |\n"
      f"| 施加力 | **{np.linalg.norm(truth):.2f} N** |\n"
      f"| 估计力 | **{np.linalg.norm(estimate):.2f} N** |\n"
      f"| 采用力 | {np.linalg.norm(used):.2f} N |\n"
      f"| 默认速度 | {np.linalg.norm(default[:2]):.3f} m/s |\n"
      f"| 外力速度变化 | {np.linalg.norm(response[:2]):.3f} m/s |\n"
      f"| 求解目标速度 | **{np.linalg.norm(target[:2]):.3f} m/s** |\n"
      f"| 实际移动速度 | **{np.linalg.norm(measured[:2]):.3f} m/s** |\n\n"
      f"水平速度大小；Actual RT：**{actual_rt:.2f}×**"
    )
    self.vector_readout.content = (
      f"默认 vx/vy：`{fmt(default[:2])}`\n\n外力响应 vx/vy：`{fmt(response[:2])}`\n\n"
      f"真实力 XYZ [N]：`{fmt(truth)}`\n\n估计力 XYZ [N]：`{fmt(estimate)}`\n\n"
      f"采用力 XYZ [N]：`{fmt(used)}`\n\n目标 vx/vy/wz：`{fmt(target)}`\n\n"
      f"实测 vx/vy/wz：`{fmt(measured)}`\n\nheading 坐标系；vx/vy 单位 m/s，wz 单位 rad/s。"
    )
    write_json(
      self.session_dir / "live.json",
      dict(
        sim_time_s=self.sim_time,
        source=self.source,
        body=body,
        true_force=truth,
        estimated_force=estimate,
        used_force=used,
        default_velocity=default,
        force_response_velocity=response,
        default_speed_mps=float(np.linalg.norm(default[:2])),
        force_response_speed_mps=float(np.linalg.norm(response[:2])),
        target_velocity=target,
        measured_velocity=measured,
        true_force_norm_N=float(np.linalg.norm(truth)),
        estimated_force_norm_N=float(np.linalg.norm(estimate)),
        used_force_norm_N=float(np.linalg.norm(used)),
        target_speed_mps=float(np.linalg.norm(target[:2])),
        measured_speed_mps=float(np.linalg.norm(measured[:2])),
        actual_rt=actual_rt,
      ),
    )

  def run(self):
    print(f"PLAY http://127.0.0.1:{self.args.port} · {self.checkpoint}", flush=True)
    clock = time.monotonic()
    budget = 0.0
    rt_start = clock
    rt_sim = self.sim_time
    actual_rt = 0.0
    try:
      while not self.stopping:
        self.process_requests()
        now = time.monotonic()
        elapsed = min(now - clock, 0.1)
        clock = now
        if self.paused.value or not self.server.get_clients():
          budget = 0.0
        else:
          budget = min(budget + elapsed, 0.08)
          if budget >= self.env.step_dt:
            self.step()
            budget -= self.env.step_dt
        if now - rt_start >= 1:
          actual_rt = (self.sim_time - rt_sim) / (now - rt_start)
          rt_start, rt_sim = now, self.sim_time
        self.refresh(actual_rt)
        time.sleep(0.002)
    finally:
      self.clear()
      self.event("session_stopped")
      self.events_file.close()
      self.csv_file.close()
      self.server.stop()
      self.env.close()


@torch.inference_mode()
def main():
  p = argparse.ArgumentParser(description=__doc__)
  p.add_argument("--mode", choices=["biped", "crawl"], required=True)
  p.add_argument("--run-dir", type=Path)
  p.add_argument(
    "--checkpoint",
    help="exact filename in this run checkpoints/; default selection.json",
  )
  p.add_argument("--source", choices=["oracle", "estimated"], default="oracle")
  p.add_argument("--port", type=int, help="default: crawl 8080, biped 8081")
  p.add_argument("--paused", action="store_true")
  args = p.parse_args()
  if args.port is None:
    args.port = 8080 if args.mode == "crawl" else 8081
  PlayApp(args).run()


if __name__ == "__main__":
  main()
