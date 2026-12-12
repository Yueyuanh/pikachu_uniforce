import json
import math
from types import SimpleNamespace

import pytest
import torch

from pikachu_uniforce.adaptation import (
  AdaptCommand,
  actor_command,
  adaptation_env_cfg,
  true_velocity_tracking,
)
from pikachu_uniforce.common import ROOT
from pikachu_uniforce.estimator import OnlineEstimator, ResidualTCN
from pikachu_uniforce.tasks import env_cfg, heading_rotate


def tracking_env(velocity, truth, yaw=None):
  if yaw is None:
    yaw = torch.zeros(len(velocity))
  command = SimpleNamespace(reference=truth, actor_reference=-truth)
  manager = SimpleNamespace(
    get_command=lambda name: AdaptCommand.command.fget(command),
    get_term=lambda name: command,
  )
  data = SimpleNamespace(
    root_link_lin_vel_w=heading_rotate(velocity, yaw), heading_w=yaw
  )
  return SimpleNamespace(
    scene={"robot": SimpleNamespace(data=data)}, command_manager=manager
  )


@pytest.mark.parametrize("target", [(-0.12, 0.06), (0.20, 0.0), (0.20, 0.06)])
def test_tracking_rewards_progress_towards_truth(target):
  truth = torch.tensor([[*target, 0.0]])
  velocity = torch.zeros_like(truth, requires_grad=True)
  env = tracking_env(velocity, truth)
  reward = true_velocity_tracking(env)
  gradient = torch.autograd.grad(reward.sum(), velocity)[0]
  assert (gradient[:, :2] * truth[:, :2]).sum() > 0
  scores = [
    true_velocity_tracking(tracking_env(truth * fraction, truth)).item()
    for fraction in (0, 0.25, 0.5, 0.75, 1)
  ]
  assert all(a < b for a, b in zip(scores, scores[1:], strict=False))
  assert scores[-1] == 1
  # The opposite actor input cannot redefine the training target.
  assert torch.equal(actor_command(env), -truth)
  assert true_velocity_tracking(tracking_env(-truth, truth)) < reward


def test_tracking_reward_heading_invariance_and_zero_force_stop():
  truth = torch.tensor([[0.2, 0.06, 0.0], [0.0, 0.0, 0.0]])
  velocity = torch.tensor([[0.11, -0.01, 0.0], [0.05, 0.0, 0.0]])
  expected = true_velocity_tracking(tracking_env(velocity, truth))
  rotated = tracking_env(velocity, truth, torch.tensor([math.pi / 2, -0.7]))
  assert torch.allclose(true_velocity_tracking(rotated), expected)
  assert true_velocity_tracking(tracking_env(torch.zeros_like(truth), truth))[1] == 1
  assert 0 < expected[1] < 1


@pytest.mark.parametrize("target", [(0.2, 0), (-0.2, 0), (0, 0.2), (0.2, 0.2)])
def test_tracking_rewards_small_startup_and_reversal_progress(target):
  truth = torch.tensor([[*target, 0.0]])
  # A 5% improvement must be visible to PPO even far from the target. Cover
  # initial standing and reversal from motion opposite to the true command.
  for fraction in (0.0, -1.0):
    initial = true_velocity_tracking(tracking_env(truth * fraction, truth))
    progress = true_velocity_tracking(tracking_env(truth * (fraction + 0.05), truth))
    assert (progress - initial).item() > (0.003 if fraction == 0 else 0.0005)
    assert 0 < initial.item() < progress.item() < 1


@pytest.mark.parametrize("mode", ["crawl", "biped"])
def test_adaptation_installs_truth_reward_and_retains_estimated_tail(mode):
  recipe = json.loads((ROOT / "configs/adaptation.json").read_text())
  cfg = adaptation_env_cfg(mode, "student.pt", 1000, recipe)
  base = env_cfg(mode)
  assert cfg.rewards["follow_true_velocity"].func is true_velocity_tracking
  assert cfg.rewards["follow_true_velocity"].weight == recipe["tracking_weight"]
  for name, reward in base.rewards.items():
    assert cfg.rewards[name] == reward
  command = cfg.commands["twist"]
  assert command.source == "oracle"
  assert command.warmup_steps + command.transition_steps <= 900
  assert (
    cfg.observations["actor"].terms.keys() == base.observations["actor"].terms.keys()
  )
  assert cfg.observations["critic"] == base.observations["critic"]
  # Exercise the configured observation functions on deliberately conflicting
  # actor/truth commands, as encountered in estimated-force closed-loop control.
  truth = torch.tensor([[0.12, -0.04, 0.0]])
  env = tracking_env(torch.zeros_like(truth), truth)
  actor_term = cfg.observations["actor"].terms["command"]
  critic_term = cfg.observations["critic"].terms["command"]
  assert actor_term is not critic_term
  assert torch.equal(actor_term.func(env, **actor_term.params), -truth)
  assert torch.equal(critic_term.func(env, **critic_term.params), truth)


def test_student_reset_requires_twenty_new_states_without_truth_inputs(tmp_path):
  data = SimpleNamespace(
    joint_pos=torch.zeros(2, 2),
    joint_vel=torch.zeros(2, 2),
    qfrc_actuator=torch.zeros(2, 2),
    root_link_ang_vel_b=torch.zeros(2, 3),
    projected_gravity_b=torch.zeros(2, 3),
    root_link_lin_vel_b=torch.zeros(2, 3),
  )
  env = SimpleNamespace(
    device="cpu",
    num_envs=2,
    scene={"robot": SimpleNamespace(data=data)},
    sim=SimpleNamespace(mj_model=SimpleNamespace(body_mass=torch.tensor([2.0]))),
  )
  model = ResidualTCN(15)
  with torch.no_grad():
    for parameter in model.parameters():
      parameter.zero_()
    model.head.bias[0] = 0.04
  path = tmp_path / "student.pt"
  torch.save(
    dict(
      kind="proprio-tcn-v2",
      features=15,
      state=model.state_dict(),
      mean=torch.zeros(15),
      std=torch.ones(15),
    ),
    path,
  )
  student = OnlineEstimator(env, path)
  for _ in range(19):
    assert torch.count_nonzero(student.update(env)) == 0
  assert (student.update(env)[:, 0] > 0).all()
  other_history = student.history[1].clone()
  other_force = student.filtered[1].clone()
  student.reset(torch.tensor([0]))
  assert torch.count_nonzero(student.history[0]) == 0
  assert torch.count_nonzero(student.filtered[0]) == 0
  for _ in range(19):
    assert torch.count_nonzero(student.update(env, torch.tensor([0]))[0]) == 0
  assert torch.equal(student.history[1], other_history)
  assert torch.equal(student.filtered[1], other_force)
  assert student.update(env, torch.tensor([0]))[0, 0] > 0
