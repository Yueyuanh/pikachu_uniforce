"""Actor force curriculum with an independent true-force reward command."""

import copy
import csv
from dataclasses import dataclass
from pathlib import Path

import torch

from mjlab.managers import EventTermCfg, RewardTermCfg
from mjlab.tasks.velocity.config.pikachu_v038._baseline.crawl.mdp import GAIT_PERIOD_S
from mjlab.tasks.velocity.config.pikachu_v038.stand_hold import (
  BIPED_STAND_HEIGHT,
  HoldState,
)

from .estimator import OnlineEstimator
from .tasks import FollowCommand, FollowCommandCfg, admittance, env_cfg, heading_rotate


@dataclass(kw_only=True)
class AdaptCommandCfg(FollowCommandCfg):
  student_path: str = ""
  trace_path: str = ""
  warmup_steps: int = 3600
  transition_steps: int = 21600

  def build(self, env):
    return AdaptCommand(self, env)


class AdaptCommand(FollowCommand):
  def __init__(self, cfg, env):
    super().__init__(cfg, env)
    self.student = OnlineEstimator(env, cfg.student_path)
    self.actor_reference = torch.zeros_like(self.reference)
    self.alpha = 0.0
    self.metrics["estimated_mix"] = torch.zeros(self.num_envs, device=self.device)
    self.metrics["force_error_N"] = torch.zeros(self.num_envs, device=self.device)

  @property
  def command(self):
    # Every reward and critic command remains the independently generated truth.
    return self.reference

  def _resample_command(self, ids):
    super()._resample_command(ids)
    self.actor_reference[ids] = 0
    self.student.reset(ids)

  def _update_command(self, env_ids=None):
    ids = (
      torch.arange(self.num_envs, device=self.device) if env_ids is None else env_ids
    )
    fresh = self.last_step[ids] != self._env.episode_length_buf[ids]
    ids = ids[fresh]
    if not len(ids):
      return
    super()._update_command(ids)
    self.estimated_force_h[ids] = self.student.update(self._env, ids)[ids]
    self.alpha = min(
      1.0,
      max(
        0.0,
        (self._env.common_step_counter - self.cfg.warmup_steps)
        / self.cfg.transition_steps,
      ),
    )
    used = (1 - self.alpha) * self.force_h[ids] + self.alpha * self.estimated_force_h[
      ids
    ]
    response = admittance(
      self.actor_reference[ids, :2],
      used[:, :2],
      self._env.step_dt,
      damping=self.cfg.damping,
      limit=self.cfg.velocity_limit,
    )
    if self.cfg.mode == "crawl":
      response[:, 0].clamp_(-0.12, self.cfg.velocity_limit)
      response[:, 1].clamp_(-0.06, 0.06)
    self.actor_reference[ids, :2] = response
    self.vel_command_b[ids] = self.actor_reference[ids]
    self.metrics["estimated_mix"][:] = self.alpha
    self.metrics["force_error_N"][ids] = (
      self.estimated_force_h[ids] - self.force_h[ids]
    ).norm(dim=-1)
    step = self._env.common_step_counter
    if self.cfg.trace_path and step % 50 == 0 and 0 in ids:
      path = Path(self.cfg.trace_path)
      first = not path.exists()
      with path.open("a") as output:
        writer = csv.writer(output)
        if first:
          writer.writerow(
            [
              "control_step",
              "episode_time_s",
              "alpha",
              "fx_N",
              "fy_N",
              "fz_N",
              "estimated_fx_N",
              "estimated_fy_N",
              "estimated_fz_N",
              "truth_vx",
              "truth_vy",
              "truth_wz",
              "input_vx",
              "input_vy",
              "input_wz",
            ]
          )
        writer.writerow(
          [
            step,
            self._env.episode_length_buf[0].item() * self._env.step_dt,
            self.alpha,
            *self.force_h[0].cpu().tolist(),
            *self.estimated_force_h[0].cpu().tolist(),
            *self.reference[0].cpu().tolist(),
            *self.actor_reference[0].cpu().tolist(),
          ]
        )


def actor_command(env, command_name="twist"):
  return env.command_manager.get_term(command_name).actor_reference


def reset_actor_hold(env, env_ids):
  if hasattr(env, "_uniforce_actor_hold"):
    env._uniforce_actor_hold.reset(env_ids)


def actor_hold_observation(env):
  if not hasattr(env, "_uniforce_actor_hold"):
    env._uniforce_actor_hold = HoldState(env.num_envs, env.device)
  d = env.scene["robot"].data
  state = env._uniforce_actor_hold.update(
    d.root_link_pos_w,
    d.heading_w,
    env.scene.env_origins,
    actor_command(env),
    env.common_step_counter,
    env.step_dt,
    BIPED_STAND_HEIGHT,
  )
  pos = d.root_link_pos_w - state.anchor
  c, s = state.yaw.cos(), state.yaw.sin()
  local = torch.stack(
    (c * pos[:, 0] + s * pos[:, 1], -s * pos[:, 0] + c * pos[:, 1], pos[:, 2]), -1
  )
  local = local / local.new_tensor((0.01, 0.01, 0.005))
  angle = d.heading_w - state.yaw
  result = torch.cat(
    (local, angle.sin()[:, None], angle.cos()[:, None], state.valid.float()[:, None]),
    -1,
  )
  return torch.where(state.valid[:, None], result, torch.zeros_like(result))


def actor_phase_observation(env):
  phase = env.episode_length_buf * env.step_dt / GAIT_PERIOD_S
  command = actor_command(env)
  moving = command[:, :2].norm(dim=-1) + command[:, 2].abs() > 0.04
  return (
    torch.stack((torch.sin(2 * torch.pi * phase), torch.cos(2 * torch.pi * phase)), -1)
    * moving[:, None]
  )


def true_velocity_tracking(env, sigma=0.06):
  robot = env.scene["robot"]
  actual = heading_rotate(robot.data.root_link_lin_vel_w, robot.data.heading_w, True)[
    :, :2
  ]
  truth = env.command_manager.get_command("twist")[:, :2]
  # Keep a useful reward difference while starting or reversing at 0.2 m/s.
  # The exponential kernel is nearly flat there with sigma=0.06. This bounded
  # kernel retains the same truth target and gives partial progress credit.
  return 1 / (1 + (actual - truth).square().sum(-1) / sigma**2)


def no_force_stillness(env):
  cmd = env.command_manager.get_term("twist")
  quiet = cmd.reference[:, :2].norm(dim=-1) < 0.01
  speed = env.scene["robot"].data.root_link_lin_vel_w[:, :2].norm(dim=-1)
  return quiet * (speed / 0.05).square().clamp_max(25)


def adaptation_env_cfg(mode, student_path, total_steps, recipe, trace_path=""):
  if not (
    0 <= recipe["teacher_fraction"] < 1
    and 0 < recipe["transition_fraction"]
    and recipe["teacher_fraction"] + recipe["transition_fraction"] <= 0.9
  ):
    raise ValueError("curriculum must retain at least 10% fully estimated control")
  cfg = env_cfg(mode)
  # Parent actor/critic groups share some term objects (including command).
  # Isolate actor edits so the critic retains the true-force command even at
  # alpha=1, when the actor is entirely controlled by the estimated force.
  cfg.observations["actor"] = copy.deepcopy(cfg.observations["actor"])
  cfg.commands["twist"] = AdaptCommandCfg(
    **vars(cfg.commands["twist"]),
    student_path=str(student_path),
    trace_path=str(trace_path),
    warmup_steps=int(total_steps * recipe["teacher_fraction"]),
    transition_steps=max(1, int(total_steps * recipe["transition_fraction"])),
  )
  replaced = 0
  for term in cfg.observations["actor"].terms.values():
    if (
      term.params.get("command_name") == "twist"
      and term.func.__name__ == "generated_commands"
    ):
      term.func = actor_command
      replaced += 1
  if replaced != 1:
    raise RuntimeError(f"expected exactly one actor twist observation, got {replaced}")
  if mode == "biped":
    cfg.observations["actor"].terms["stand_hold"].func = actor_hold_observation
    cfg.events["actor_hold_reset"] = EventTermCfg(func=reset_actor_hold, mode="reset")
  else:
    cfg.observations["actor"].terms["crawl_phase"].func = actor_phase_observation
  cfg.rewards["follow_true_velocity"] = RewardTermCfg(
    func=true_velocity_tracking,
    weight=recipe["tracking_weight"],
    params={"sigma": recipe["tracking_sigma"]},
  )
  cfg.rewards["no_force_stillness"] = RewardTermCfg(
    func=no_force_stillness, weight=-recipe["stillness_weight"]
  )
  return cfg
