"""Synchronized point-force geometry and numeric evaluation overlay."""

import numpy as np
from PIL import Image, ImageDraw, ImageFont

FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf"


class ForceHUD:
  def __init__(self, env, mode, source):
    self.env, self.mode, self.source = env, mode, source
    self.force_world = np.zeros(3)
    self.body_local = 0
    self.original_visualizers = env.update_visualizers
    env.update_visualizers = self.draw_force
    self.font = ImageFont.truetype(FONT, 15)

  def draw_force(self, visualizer):
    self.original_visualizers(visualizer)
    robot = self.env.scene["robot"]
    body = int(robot.indexing.body_ids[self.body_local])
    point = self.env.sim.data.xipos[0, body].cpu().numpy() + np.array([0, 0, 0.025])
    delta = self.force_world * 0.08
    length = np.linalg.norm(delta)
    if length > 0.45:
      delta *= 0.45 / length
    if length > 1e-6:
      visualizer.add_arrow(point - delta, point, (1, 0.45, 0.05, 1), width=0.008)

  def frame(self, image, sample):
    image = Image.fromarray(image)
    panel = Image.new("RGBA", image.size)
    draw = ImageDraw.Draw(panel)
    draw.rounded_rectangle((16, 16, 394, 220), radius=8, fill=(10, 18, 30, 222))
    force = np.asarray(sample["force_h_N"])
    estimate = np.asarray(sample["estimated_force_h_N"])
    command = np.asarray(sample["input_velocity"])
    target = np.asarray(sample["truth_target_velocity"])
    measured = np.asarray(sample["measured_velocity"])
    lines = [
      f"{self.mode} / {self.source}  t={sample['force_interval_s'][0]:5.2f}s",
      f"link: {sample['body']}",
      f"F applied: {np.linalg.norm(force):5.2f} N (orange)",
      f"Fx/Fy/Fz: {force[0]:+5.2f} {force[1]:+5.2f} {force[2]:+5.2f}",
      f"F estimate: {np.linalg.norm(estimate):5.2f} N"
      if self.source == "estimated"
      else "F estimate: n/a (oracle input)",
      f"v command: {np.linalg.norm(command[:2]):5.3f} m/s",
      f"vx/vy: {command[0]:+6.3f} {command[1]:+6.3f} m/s",
      f"wz: {command[2]:+6.3f} rad/s",
      f"v truth: {np.linalg.norm(target[:2]):5.3f} m/s",
      f"v actual: {np.linalg.norm(measured[:2]):5.3f} m/s",
    ]
    draw.multiline_text(
      (26, 24), "\n".join(lines), font=self.font, fill="white", spacing=3
    )
    return np.asarray(
      Image.alpha_composite(image.convert("RGBA"), panel).convert("RGB")
    )
