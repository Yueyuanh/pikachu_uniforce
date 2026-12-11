import math

import torch

from pikachu_uniforce.tasks import admittance, env_cfg, heading_rotate


def test_admittance_decay_and_limit():
  x = torch.zeros(2, 2)
  f = torch.tensor([[10.0, -10.0], [0.0, 0.0]])
  for _ in range(200):
    x = admittance(x, f, 0.02)
  assert torch.allclose(x[0], torch.tensor([0.2, -0.2]), atol=1e-4)
  start = x.clone()
  for _ in range(100):
    x = admittance(x, torch.zeros_like(f), 0.02)
  assert x.abs().max() < 0.001
  assert start.abs().max() <= 0.2


def test_heading_force_sign():
  f = torch.tensor([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
  yaw = torch.tensor([math.pi / 2, math.pi / 2])
  world = heading_rotate(f, yaw)
  assert torch.allclose(
    world, torch.tensor([[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]]), atol=1e-6
  )
  assert torch.allclose(heading_rotate(world, yaw, True), f, atol=1e-6)


def test_parent_contracts_and_isolated_events():
  for mode in ["biped", "crawl"]:
    cfg = env_cfg(mode)
    assert cfg.episode_length_s == 10
    assert not cfg.curriculum
    assert all(e.mode in ("reset", "startup") for e in cfg.events.values())
    assert cfg.commands["twist"].source == "oracle"
    assert ("stand_hold" in cfg.observations["actor"].terms) == (mode == "biped")
