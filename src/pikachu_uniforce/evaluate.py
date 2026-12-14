"""Independent deterministic force response: retain every failure and raw sample."""

import argparse
import csv
import html
import json
import math
import subprocess
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from .common import ROOT, make_env, make_runner, write_json
from .tasks import admittance, heading_rotate
from .video_hud import ForceHUD

CASES = [
  ("no_force", 0, 0, 0, "push"),
  ("forward", 0, 0.04, 0, "push"),
  ("backward", math.pi, 0.04, 0, "push"),
  ("left", math.pi / 2, 0.04, 0, "push"),
  ("right", -math.pi / 2, 0.04, 0, "push"),
  ("diagonal", math.pi / 4, 0.04, 0, "push"),
  ("rope", 0, 0.04, 0, "rope"),
  ("reverse", 0, 0.04, 0, "reverse"),
  ("pulse", 0, 0.04, 0, "pulse"),
]


@torch.inference_mode()
def rollout(env, policy, mode, case, out, label, video=False):
  name, angle, fraction, body, kind = case
  cmd = env.command_manager.get_term("twist")
  cmd.fixed_case = (angle, fraction, body, kind)
  obs, _ = env.reset(seed=42)
  from tensordict import TensorDict

  obs = TensorDict(obs, batch_size=[env.num_envs])
  rows = []
  oracle_reference = torch.zeros(1, 2, device=env.device)
  start = env.scene["robot"].data.root_link_pos_w[0].detach().cpu().numpy().copy()
  writer = None
  stem = label + "__" + name
  if video:
    import mediapy

    writer = mediapy.VideoWriter(
      str(out / "evaluation/video" / f"fixed__{stem}.mp4"),
      (720, 1280),
      fps=50,
      codec="h264",
      qp=22,
    )
    writer.__enter__()
  hud = ForceHUD(env, mode, cmd.cfg.source) if video else None
  frame_samples = []
  try:
    for step in range(500):
      force = cmd.force_h[0].detach().cpu().numpy().copy()
      force_world = (
        heading_rotate(cmd.force_h, env.scene["robot"].data.heading_w)[0]
        .cpu()
        .numpy()
        .copy()
      )
      body_local = cmd.ids[int(cmd.body[0])]
      oracle_reference = admittance(
        oracle_reference,
        cmd.force_h[:, :2],
        env.step_dt,
        damping=cmd.cfg.damping,
        limit=cmd.cfg.velocity_limit,
      )
      if mode == "crawl":
        oracle_reference[:, 0].clamp_(-0.12, cmd.cfg.velocity_limit)
        oracle_reference[:, 1].clamp_(-0.06, 0.06)
      desired = [*oracle_reference[0].cpu().tolist(), 0.0]
      actual_command = cmd.command[0].cpu().tolist()
      estimated = cmd.estimated_force_h[0].cpu().tolist()
      with torch.inference_mode():
        action = policy(obs)
        ob, _, terminated, truncated, _ = env.step(action)
      obs = TensorDict(ob, batch_size=[env.num_envs])
      d = env.scene["robot"].data
      velocity = (
        heading_rotate(d.root_link_lin_vel_w, d.heading_w, True)[0]
        .detach()
        .cpu()
        .numpy()
      )
      pos = d.root_link_pos_w[0].detach().cpu().numpy() - start
      torque = d.qfrc_actuator[0].abs().detach().cpu().numpy()
      speed = d.joint_vel[0].abs().detach().cpu().numpy()
      rows.append(
        [
          step * 0.02,
          *force,
          *desired,
          *velocity,
          *pos,
          float(terminated[0]),
          float(torque.max()),
          float(speed.max()),
          *actual_command,
          *estimated,
          *torque,
          *speed,
        ]
      )
      if writer:
        sample = dict(
          video_frame=step,
          sim_step=step + 1,
          force_interval_s=[step * env.step_dt, (step + 1) * env.step_dt],
          state_time_s=(step + 1) * env.step_dt,
          body=env.scene["robot"].body_names[body_local],
          source=cmd.cfg.source,
          force_h_N=force.tolist(),
          force_world_N=force_world.tolist(),
          estimated_force_h_N=estimated,
          input_velocity=actual_command,
          truth_target_velocity=desired,
          measured_velocity=[
            *velocity[:2].tolist(),
            d.root_link_ang_vel_b[0, 2].item(),
          ],
        )
        hud.force_world, hud.body_local = force_world, body_local
        frame = hud.frame(env.render(), sample)
        writer.add_image(frame)
        if step in (25, 150, 350):
          from PIL import Image

          Image.fromarray(frame).save(
            out / "report/figures" / f"HUD_{stem}_{step:03d}.png"
          )
        frame_samples.append(sample)
      if bool(terminated.any()):
        break
      if bool(truncated.any()) and step < 499:
        break
  finally:
    if writer:
      writer.__exit__(None, None, None)
    if hud:
      env.update_visualizers = hud.original_visualizers
  arr = np.asarray(rows)
  (out / "metrics").mkdir(exist_ok=True, parents=True)
  with (out / "metrics" / f"{stem}.csv").open("w") as f:
    cw = csv.writer(f)
    cw.writerow(
      [
        "time_s",
        "fx_N",
        "fy_N",
        "fz_N",
        "cmd_vx",
        "cmd_vy",
        "cmd_wz",
        "vx",
        "vy",
        "vz",
        "dx",
        "dy",
        "dz",
        "fell",
        "peak_joint_torque_Nm",
        "peak_joint_speed_rad_s",
        "input_cmd_vx",
        "input_cmd_vy",
        "input_cmd_wz",
        "estimated_fx_N",
        "estimated_fy_N",
        "estimated_fz_N",
        *[f"torque_{i}_Nm" for i in range(23)],
        *[f"speed_{i}_rad_s" for i in range(23)],
      ]
    )
    cw.writerows(rows)
  forced = (arr[:, 0] >= 2.5) & (arr[:, 0] < 4.5)
  stopped = arr[:, 0] >= 6
  rmse = (
    float(np.sqrt(np.mean((arr[forced, 7:9] - arr[forced, 4:6]) ** 2)))
    if forced.any()
    else None
  )
  fell = bool(arr[:, 13].any())
  settle = arr[(arr[:, 0] >= 5)]
  stop_time = None
  stop_distance = None
  for i in range(max(len(settle) - 25, 0)):
    if np.all(np.linalg.norm(settle[i : i + 25, 7:9], axis=1) < 0.03):
      stop_time = float(settle[i, 0] - 5)
      stop_distance = float(np.linalg.norm(settle[i, 10:12] - settle[0, 10:12]))
      break
  no_force_drift = float(np.linalg.norm(arr[-1, 10:12])) if fraction == 0 else None
  result = dict(
    case=name,
    label=label,
    steps=len(rows),
    fell=fell,
    rmse_mps=rmse,
    post_release_mean_speed=float(np.linalg.norm(arr[stopped, 7:9], axis=1).mean())
    if stopped.any()
    else None,
    stop_time_s=stop_time,
    stop_distance_m=stop_distance,
    no_force_drift_m=no_force_drift,
    displacement_xy_m=arr[-1, 10:12].tolist(),
    force_fraction=fraction,
    peak_joint_torque_Nm=float(arr[:, 14].max()),
    peak_joint_speed_rad_s=float(arr[:, 15].max()),
    source=cmd.cfg.source,
    protocol="force-follow-v1",
    sample_hz=50,
    duration_s=len(rows) / 50,
    success=not fell
    and len(rows) == 500
    and rmse is not None
    and rmse <= 0.05
    and stop_time is not None
    and stop_time <= 1.0
    and stop_distance is not None
    and stop_distance <= 0.10
    and (no_force_drift is None or no_force_drift <= 0.05),
  )
  write_json(out / "metrics" / f"{stem}.summary.json", result)
  fig, axes = plt.subplots(3, 1, figsize=(9, 8), sharex=True)
  axes[0].plot(arr[:, 0], arr[:, 1], label="Fx (N)")
  axes[0].plot(arr[:, 0], arr[:, 2], label="Fy (N)")
  for j, ax in enumerate(axes[1:]):
    ax.plot(arr[:, 0], arr[:, 4 + j], "--", color="gray", label="target (m/s)")
    ax.plot(arr[:, 0], arr[:, 7 + j], color="tab:blue", label="measured (m/s)")
  for ax in axes:
    ax.legend()
    ax.grid(alpha=0.2)
  axes[-1].set_xlabel("Time (s)")
  fig.suptitle(f"R response / {mode} / {stem} / force-follow-v1")
  fig.tight_layout()
  (out / "report/figures").mkdir(parents=True, exist_ok=True)
  fig.savefig(out / "report/figures" / f"R1_{stem}.png")
  plt.close(fig)
  if video:
    path = out / "evaluation/video" / f"fixed__{stem}.mp4"
    info = json.loads(
      subprocess.check_output(
        [
          "ffprobe",
          "-v",
          "error",
          "-select_streams",
          "v:0",
          "-show_entries",
          "stream=codec_name,width,height,r_frame_rate,nb_frames:format=duration",
          "-of",
          "json",
          str(path),
        ],
        text=True,
      )
    )
    s = info["streams"][0]
    assert (
      s["codec_name"] == "h264"
      and s["width"] == 1280
      and s["height"] == 720
      and s["r_frame_rate"] == "50/1"
    )
    assert abs(float(info["format"]["duration"]) - len(rows) / 50) < 0.03
    write_json(
      out / "metrics" / f"{stem}.recording.json",
      dict(
        physics_dt_s=env.physics_dt,
        decimation=env.cfg.decimation,
        control_dt_s=env.step_dt,
        video_frames=len(rows),
        fps=50,
        annotation_version="force-hud-v2",
        arrow=dict(m_per_N=0.08, max_length_m=0.45, color="orange"),
        frame_samples=frame_samples,
        camera=dict(azimuth=45, elevation=-15, tracking="base_link"),
        frame_mapping=[
          dict(video_frame=i, sim_step=i, sim_time_s=i / 50, video_time_s=i / 50)
          for i in range(len(rows))
        ],
      ),
    )
  return result


def main():
  p = argparse.ArgumentParser()
  p.add_argument("--mode", choices=["biped", "crawl"], required=True)
  p.add_argument("--run-dir", type=Path, required=True)
  p.add_argument("--checkpoint", type=Path)
  p.add_argument("--label", default="parent")
  p.add_argument("--video", action="store_true")
  p.add_argument("--quick", action="store_true")
  p.add_argument("--cases", nargs="+", help="explicit subset of existing frozen cases")
  p.add_argument("--source", choices=["oracle", "estimated", "zero"], default="oracle")
  p.add_argument("--estimator", default="")
  args = p.parse_args()
  out = args.run_dir
  for sub in ["metrics", "report/figures", "evaluation/video"]:
    (out / sub).mkdir(parents=True, exist_ok=True)
  env = make_env(
    args.mode, render=args.video, source=args.source, estimator_path=args.estimator
  )
  env.cfg.auto_reset = False
  runner = make_runner(env, args.mode, checkpoint=args.checkpoint)
  policy = runner.get_inference_policy(device="cuda:0")
  cases = CASES[:4] if args.quick else list(CASES)
  if args.mode == "biped" and not args.quick:
    cases += [("left_hand", 0, 0.025, 1, "push"), ("right_hand", 0, 0.025, 2, "push")]
  if args.cases:
    wanted = set(args.cases)
    available = {c[0] for c in cases}
    if not wanted <= available:
      raise ValueError(f"unknown cases: {wanted - available}")
    cases = [c for c in cases if c[0] in wanted]
  results = []
  for case in cases:
    results.append(rollout(env, policy, args.mode, case, out, args.label, args.video))
  env.close()
  valid = [
    r["rmse_mps"]
    for r in results
    if r["rmse_mps"] is not None and r["case"] != "no_force"
  ]
  summary = dict(
    label=args.label,
    source=args.source,
    checkpoint=str(args.checkpoint or ROOT / "inputs" / args.mode / "parent.pt"),
    cases=results,
    fall_count=sum(r["fell"] for r in results),
    mean_rmse_mps=float(np.mean(valid)) if valid else None,
    passed=all(r["success"] for r in results),
    protocol="force-follow-v1",
  )
  write_json(out / "metrics" / f"{args.label}_suite.json", summary)
  cards = "".join(
    f"<h2>{html.escape(r['case'])}</h2><p>fell={r['fell']}, RMSE={r['rmse_mps']}</p>"
    f'<img width="800" src="report/figures/R1_{args.label}__{r["case"]}.png">'
    + (
      f'<video controls width="800" src="evaluation/video/fixed__{args.label}__{r["case"]}.mp4"></video>'
      if args.video
      else ""
    )
    for r in results
  )
  from .report_catalog import write_page

  write_page(
    out,
    f"{args.label}_evaluation.html",
    '<!doctype html><meta charset="utf-8"><title>Pikachu force follow</title>'
    "<style>body{font:16px system-ui;max-width:1000px;margin:40px auto;background:#f6f7fb}img,video{display:block;max-width:100%;margin:16px 0}</style>"
    f"<h1>{args.mode}: {html.escape(args.label)}</h1><p>Protocol force-follow-v1; source={args.source}; passed={summary['passed']}</p>"
    + cards,
  )
  print(json.dumps(summary))


if __name__ == "__main__":
  main()
