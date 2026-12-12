"""Focused GPU check of force application, source switching, reset and telemetry."""

import argparse
import json
from argparse import Namespace

import numpy as np
import torch

from pikachu_uniforce.play import PlayApp
from pikachu_uniforce.tasks import heading_rotate


@torch.inference_mode()
def check(mode):
  app = PlayApp(
    Namespace(
      mode=mode, run_dir=None, checkpoint=None, source="oracle", port=0, paused=False
    )
  )
  try:
    # Verify commands above the former 0.2 ceiling reach the policy environment.
    app.queue.put(("default_velocity", (0.40, 0.0)))
    app.process_requests()
    app.step()
    assert abs(app.cmd.command[0, 0].item() - 0.40) < 1e-6
    for sign in (1, -1):
      expected = torch.tensor(
        [
          app.velocity_ranges[name][0 if sign < 0 else 1]
          for name in ("lin_vel_x", "lin_vel_y")
        ],
        device="cuda:0",
      )
      app.cmd.set_default_velocity(expected.tolist())
      app.cmd.force_response[0, :2] = sign * 0.2
      app.cmd.compose_velocity(torch.tensor([0], device="cuda:0"))
      assert torch.allclose(app.cmd.command[0, :2], expected)
    app.queue.put(("default_velocity", (0.0, 0.0)))
    app.process_requests()
    app.reset()
    i = int(app.global_ids[0])
    point = app.env.sim.data.xipos[0, i].cpu().numpy() + app.scene._scene_offset
    app.tether.start(i, point, point + np.array([0.06, 0, 0]), 777)
    for _ in range(20):
      app.step()
    assert app.cmd.manual_forces.norm().item() > 0
    assert torch.count_nonzero(app.cmd.manual_forces.norm(dim=-1)).item() == 1
    assert torch.allclose(app.cmd.used_force_h, app.cmd.force_h)
    assert app.cmd.command[0, :2].norm().item() > 0
    app.refresh(1.0)
    live = json.loads((app.session_dir / "live.json").read_text())
    assert live["true_force_norm_N"] > 0
    assert live["target_speed_mps"] > 0
    app.clear()
    app.queue.put(("default_velocity", (0.10, 0.0)))
    app.process_requests()
    assert torch.allclose(
      app.cmd.command[0, :2], torch.tensor([0.10, 0.0], device="cuda:0")
    )
    point = app.env.sim.data.xipos[0, i].cpu().numpy() + app.scene._scene_offset
    backward = (
      heading_rotate(
        torch.tensor([[-1.0, 0, 0]], device="cuda:0"), app.robot.data.heading_w
      )[0]
      .cpu()
      .numpy()
    )
    app.tether.start(i, point, point + backward * 0.06, 777)
    for _ in range(15):
      app.step()
    assert app.cmd.force_response[0, 0].item() < -0.01
    assert app.cmd.command[0, 0].item() < 0.09
    app.clear()
    assert abs(app.cmd.command[0, 0].item() - 0.10) < 1e-6
    app.queue.put(("source", "estimated"))
    app.process_requests()
    assert not app.cmd.manual_forces.any()
    assert abs(app.cmd.command[0, 0].item() - 0.10) < 1e-6
    for _ in range(10):
      app.step()
    assert torch.allclose(app.cmd.used_force_h, app.cmd.estimated_force_h)
    assert torch.isfinite(app.obs["actor"]).all()
    app.clear()
    assert not app.cmd.manual_forces.any()
    assert not app.cmd.manual_torques.any()
    assert abs(app.cmd.command[0, 0].item() - 0.10) < 1e-6
    app.queue.put(("default_velocity", (0.0, 0.0)))
    app.process_requests()
    assert not app.cmd.command.any()
    app.refresh(1.0)
    print("PASS", mode, app.session_dir)
  finally:
    app.clear()
    app.event("session_stopped", reason="GPU integration check")
    app.events_file.close()
    app.csv_file.close()
    app.server.stop()
    app.env.close()


if __name__ == "__main__":
  p = argparse.ArgumentParser()
  p.add_argument("--mode", required=True, choices=["crawl", "biped"])
  check(p.parse_args().mode)
